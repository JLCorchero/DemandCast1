"""Exporta el resumen del backtesting a un JSON pequeño y versionado (tarea 5.5).

Uso: uv run python -m demandcast.evaluation.exportar_resumen

Lee `metrics.parquet`, `predictions.parquet`, `quantile_predictions.parquet` y la base en SOLO
LECTURA, **reutilizando** las funciones de los informes existentes (no reimplementa coste,
posproceso ni bootstrap): métricas por ventana de `informe_baselines`, coste C3 de `informe_coste`
y pedido + bootstrap de `informe_bootstrap`. Escribe `docs/resultados/resumen_backtesting.json`
(UTF-8, indent 2, claves en inglés, floats sin redondear y sin NaN), que sí se versiona; la demo
Streamlit lo lee y no toca la base ni los parquet ni los `.md`.
"""

import json
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.bootstrap import error_matrices, percentile_interval, verdict
from demandcast.evaluation.coste import daily_cost
from demandcast.evaluation.informe_baselines import (
    GLOBAL_SCOPE,
    load_per_window,
    register_metrics,
)
from demandcast.evaluation.informe_bootstrap import (
    DIRECT_MODEL,
    ORDER_MODEL,
    SAVING,
    WAPE,
    PairResult,
    load_rows,
    run_bootstrap,
)
from demandcast.evaluation.informe_comun import (
    BACKTESTING_RUNNER,
    METRICS_PATH,
    MODEL_NAMES,
    PREDICTIONS_PATH,
    QUANTILE_PATH,
    QUANTILE_RUNNER,
    RESULTS_DIR,
    command,
    evaluation_connection,
    run_report_main,
)
from demandcast.evaluation.informe_coste import load_evaluated, per_window_costs
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH

DEFAULT_SUMMARY_PATH = RESULTS_DIR / "resumen_backtesting.json"
REPORT_COMMAND = command("exportar_resumen")
# El resumen necesita los parquet del backtesting (métricas + predicciones) y los cuantiles.
RUNNER_COMMAND = f"{BACKTESTING_RUNNER} y {QUANTILE_RUNNER}"

METRIC_NAMES = ("wape", "mae", "rmse")
# Columnas reales necesarias para el coste (id y date van dentro por contrato de informe_coste).
COST_ACTUAL_COLUMNS = ("id", "date", "sales", "cat_id", "sell_price")


def _window_dict(values: pd.Series, windows: Sequence[str], mean: float) -> dict[str, float]:
    """`{ventana: valor, "mean": media}` con las ventanas en orden y valores Python nativos."""
    result = {window: float(values[window]) for window in windows}
    result["mean"] = float(mean)
    return result


def _bootstrap_rows(results: Sequence[PairResult]) -> list[dict]:
    """Filas del esquema por series (una por pareja y métrica), como la tabla de `bootstrap.md`."""
    rows = []
    for result in results:
        for metric in result.pair.metrics:
            point = result.point_series.wape if metric == WAPE else result.point_series.saving
            samples = result.series.wape if metric == WAPE else result.series.saving
            low, high = percentile_interval(samples)
            rows.append(
                {
                    "first": result.pair.first,
                    "second": result.pair.second,
                    "metric": "wape" if metric == WAPE else "eur",
                    "point": float(point[0]),
                    "ci_low": low,
                    "ci_high": high,
                    "verdict": verdict(low, high, higher_is_better=metric == SAVING),
                }
            )
    return rows


def build_summary(
    generated_on: date,
    windows: Sequence[str],
    metrics: pd.DataFrame,
    costs: pd.DataFrame,
    order_costs: pd.DataFrame,
    direct_costs: pd.DataFrame,
    bootstrap: Sequence[dict],
) -> dict:
    """Compone el diccionario del JSON desde resultados ya calculados (función pura).

    - `metrics`: `[model, backtest_window, wape, mae, rmse]` (scope global, por ventana).
    - `costs`: `[model, backtest_window, cost, stockout_cost, overstock_cost]` (por ventana, C3).
    - `order_costs` / `direct_costs`: `[backtest_window, cost]` del pedido τ_c y del directo,
      sobre las **mismas** filas comparadas (`load_rows`), para el ahorro.
    - `bootstrap`: filas ya extraídas con `_bootstrap_rows`.
    """
    windows = list(windows)
    metric_means = metrics.groupby("model")[list(METRIC_NAMES)].mean()
    ordered = list(metric_means.sort_values(["wape", "model"]).index)

    models = []
    for model in ordered:
        row = metrics[metrics["model"] == model].set_index("backtest_window")
        cost = costs[costs["model"] == model]
        mean = metric_means.loc[model]
        models.append(
            {
                "model": model,
                "wape": _window_dict(row["wape"], windows, float(mean["wape"])),
                "mae": _window_dict(row["mae"], windows, float(mean["mae"])),
                "rmse": _window_dict(row["rmse"], windows, float(mean["rmse"])),
                "cost_eur": _window_dict(
                    cost.set_index("backtest_window")["cost"],
                    windows,
                    float(cost["cost"].mean()),
                ),
                "stockout_eur_mean": float(cost["stockout_cost"].mean()),
                "overstock_eur_mean": float(cost["overstock_cost"].mean()),
            }
        )

    order_by_window = order_costs.set_index("backtest_window")["cost"]
    direct_by_window = direct_costs.set_index("backtest_window")["cost"]
    order_mean = float(order_by_window.mean())
    direct_mean = float(direct_by_window.mean())
    saving = direct_mean - order_mean
    order_policy = {
        "model": ORDER_MODEL,
        "cost_eur": _window_dict(order_by_window, windows, order_mean),
        "saving_vs_direct_eur_mean": saving,
        "saving_vs_direct_pct": saving / direct_mean * 100.0,
    }

    return {
        "generated_on": generated_on.isoformat(),
        "windows": windows,
        "models": models,
        "order_policy": order_policy,
        "bootstrap": list(bootstrap),
    }


def write_json(path: Path, summary: dict) -> None:
    """Escribe el JSON (UTF-8, indent 2, sin NaN); un único punto de escritura."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)
    path.write_text(text, encoding="utf-8", newline="\n")


def _export(
    metrics_path: Path,
    predictions_path: Path,
    quantile_path: Path,
    db_path: Path,
    output_path: Path,
    generated_on: date | None = None,
) -> dict[str, float]:
    """Genera el resumen desde los archivos existentes y devuelve los tiempos (s) por paso."""
    seconds: dict[str, float] = {}

    started = time.perf_counter()
    with duckdb.connect() as con:
        register_metrics(con, metrics_path, MODEL_NAMES)
        metrics = load_per_window(con, GLOBAL_SCOPE)
    seconds["métricas"] = time.perf_counter() - started

    started = time.perf_counter()
    with evaluation_connection(predictions_path, db_path, COST_ACTUAL_COLUMNS) as con:
        evaluated = load_evaluated(con)
    costs = per_window_costs(daily_cost(evaluated))
    seconds["coste"] = time.perf_counter() - started

    started = time.perf_counter()
    rows, origins = load_rows(quantile_path, predictions_path, db_path)
    order_costs = per_window_costs(daily_cost(rows[rows["model"] == ORDER_MODEL]))[
        ["backtest_window", "cost"]
    ]
    direct_costs = per_window_costs(daily_cost(rows[rows["model"] == DIRECT_MODEL]))[
        ["backtest_window", "cost"]
    ]
    matrices = error_matrices(rows, origins)
    bootstrap = _bootstrap_rows(run_bootstrap(matrices))
    seconds["bootstrap"] = time.perf_counter() - started

    windows = sorted(metrics["backtest_window"].unique())
    summary = build_summary(
        generated_on or date.today(),
        windows,
        metrics,
        costs,
        order_costs,
        direct_costs,
        bootstrap,
    )
    write_json(output_path, summary)
    return seconds


def main(
    metrics_path: Path = METRICS_PATH,
    predictions_path: Path = PREDICTIONS_PATH,
    quantile_path: Path = QUANTILE_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_SUMMARY_PATH,
) -> int:
    """Genera el JSON; código de salida 1 si faltan los resultados (como los informes)."""

    def write() -> str:
        seconds = _export(metrics_path, predictions_path, quantile_path, db_path, output_path)
        return ", ".join(f"{name} {value:.0f} s" for name, value in seconds.items())

    return run_report_main(
        [metrics_path, predictions_path, quantile_path],
        RUNNER_COMMAND,
        output_path,
        write,
    )


if __name__ == "__main__":
    raise SystemExit(main())
