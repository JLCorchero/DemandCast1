"""Exporta el resumen del backtesting a un JSON pequeño y versionado (tarea 5.5).

Uso: uv run python -m demandcast.evaluation.exportar_resumen

Lee `metrics.parquet`, `predictions.parquet`, `quantile_predictions.parquet` y la base en SOLO
LECTURA, **reutilizando** las funciones de los informes existentes (no reimplementa coste,
posproceso ni bootstrap): métricas por ventana de `informe_baselines`, coste C3 de `informe_coste`
y pedido + bootstrap de `informe_bootstrap`. Escribe `docs/resultados/resumen_backtesting.json`
(UTF-8, indent 2, claves en inglés, floats sin redondear y sin NaN), que sí se versiona; la API lo
sirve en `GET /summary` y lo usa el dashboard, sin tocar la base ni los parquet ni los `.md`.
"""

import json
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation import coste
from demandcast.evaluation.bootstrap import error_matrices, percentile_interval, verdict
from demandcast.evaluation.coste import daily_cost
from demandcast.evaluation.informe_baselines import (
    GLOBAL_SCOPE,
    load_per_window,
    register_metrics,
)
from demandcast.evaluation.informe_bootstrap import (
    DIRECT_MODEL,
    LAG_MODEL,
    ORDER_MODEL,
    SAVING,
    WAPE,
    PairResult,
    build_rows,
    run_bootstrap,
)
from demandcast.evaluation.informe_comun import (
    BACKTESTING_RUNNER,
    METRICS_PATH,
    MODEL_NAMES,
    PREDICTIONS_PATH,
    QUANTILE_MODEL,
    QUANTILE_PATH,
    QUANTILE_RUNNER,
    REFERENCE_MODEL,
    RESULTS_DIR,
    attach_forecasts,
    evaluation_connection,
    run_report_main,
)
from demandcast.evaluation.informe_coste import load_evaluated, per_window_costs
from demandcast.evaluation.informe_intervalos import load_inputs
from demandcast.evaluation.intervalos import all_quantiles, build_evaluation, order_quantiles
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH

DEFAULT_SUMMARY_PATH = RESULTS_DIR / "resumen_backtesting.json"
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


# --- Barrido de políticas de pedido (6.2d) ---------------------------------------------------

MEAN_POLICY = "mean"
MIN_ORDER_LEVEL = 0.5  # los cuantiles < 0,5 son de intervalo, no de pedido
POLICY_VALUE_COLUMNS = ("shortage_value_eur", "excess_value_eur")


def policy_name(level: float | None) -> str:
    """`mean` para la media continua; `q<nivel>` (3 decimales como mucho) para un cuantil."""
    return MEAN_POLICY if level is None else f"q{round(level, 3)}"


def sweep_levels() -> list[float]:
    """Niveles de pedido útiles entrenados: los de `all_quantiles` desde 0,5, de menor a mayor."""
    return [q for q in all_quantiles() if q >= MIN_ORDER_LEVEL]


def policy_values(rows: pd.DataFrame, policy: str, level: float | None) -> pd.DataFrame:
    """Faltante y sobrante valorados al precio, por categoría y ventana (función pura).

    `rows`: `[backtest_window, cat_id, sales, forecast, sell_price]`, una fila por serie y día.
    `shortage_value_eur = Σ max(y − pedido, 0) × sell_price` y `excess_value_eur =
    Σ max(pedido − y, 0) × sell_price`; no dependen de los supuestos de coste, solo el peso de cada
    suma (C3: coste = margen × faltante + tasa × sobrante). Error si falta venta, previsión o
    precio.
    """
    for column in ("sales", "forecast", "sell_price"):
        if rows[column].isna().any():
            raise ValueError(
                f"Hay filas sin {column} en la política {policy}: no se puede valorar (D6)."
            )
    difference = rows["sales"] - rows["forecast"]
    frame = rows[["backtest_window", "cat_id"]].assign(
        shortage_value_eur=difference.clip(lower=0) * rows["sell_price"],
        excess_value_eur=(-difference).clip(lower=0) * rows["sell_price"],
    )
    grouped = frame.groupby(["cat_id", "backtest_window"], sort=True)
    result = grouped[list(POLICY_VALUE_COLUMNS)].sum()
    result["n_rows"] = grouped.size()
    result = result.reset_index()
    result.insert(0, "level", level)
    result.insert(0, "policy", policy)
    return result


def policy_sweep_rows(
    raw_quantiles: pd.DataFrame,
    actuals: pd.DataFrame,
    origins: dict[str, pd.Timestamp],
    direct_forecasts: pd.DataFrame,
    levels: Sequence[float],
    rounding_rule: str,
    base: pd.DataFrame,
) -> pd.DataFrame:
    """Filas del barrido: política `mean` (directo continuo) y un cuantil por nivel.

    - `base`: filas evaluadas de la evaluación principal (mismas filas que el coste del pedido
      τ_c, D6); `[backtest_window, id, date, cat_id, sales, sell_price]`.
    - `direct_forecasts`: `[backtest_window, id, date, forecast]` del directo, sin redondear.
    - Cada nivel: `build_evaluation` del modelo de cuantiles con ese nivel en todas las
      categorías y la regla de redondeo ya elegida, pedido `order_cal` (CQR + redondeo).
    """
    mean_rows = attach_forecasts(base, direct_forecasts, MEAN_POLICY)
    frames = [policy_values(mean_rows, MEAN_POLICY, None)]
    categories = sorted(base["cat_id"].unique())
    for level in levels:
        evaluation = build_evaluation(
            raw_quantiles,
            actuals,
            origins,
            tau_by_category=dict.fromkeys(categories, level),
            rounding_rule=rounding_rule,
        )
        merged = base[["backtest_window", "id", "date"]].merge(
            evaluation.rows[["backtest_window", "id", "date", "order_cal"]],
            on=["backtest_window", "id", "date"],
            how="left",
            validate="m:1",
        )
        if merged["order_cal"].isna().any():
            raise ValueError(f"Filas evaluadas sin pedido en el nivel {level} (D6).")
        frames.append(
            policy_values(
                base.assign(forecast=merged["order_cal"].to_numpy()), policy_name(level), level
            )
        )
    return pd.concat(frames, ignore_index=True)


def build_policy_sweep(rows: pd.DataFrame, levels: Sequence[float], rounding_rule: str) -> dict:
    """Bloque `order_policy_sweep` del JSON con los supuestos base de `coste.py` (función pura)."""
    taus = order_quantiles()
    assumptions = {
        category: {
            "stockout_margin": float(coste.STOCKOUT_MARGIN[category]),
            "overstock_rate": float(coste.OVERSTOCK_RATE[category]),
            "tau": float(taus[category]),
        }
        for category in coste.STOCKOUT_MARGIN
    }
    records = [
        {
            "policy": row.policy,
            "level": None if pd.isna(row.level) else float(row.level),
            "cat_id": row.cat_id,
            "backtest_window": row.backtest_window,
            "shortage_value_eur": float(row.shortage_value_eur),
            "excess_value_eur": float(row.excess_value_eur),
            "n_rows": int(row.n_rows),
        }
        for row in rows.itertuples(index=False)
    ]
    return {
        "levels": [float(level) for level in levels],
        "rounding_rule": rounding_rule,
        "assumptions": assumptions,
        "rows": records,
    }


def build_summary(
    generated_on: date,
    windows: Sequence[str],
    metrics: pd.DataFrame,
    costs: pd.DataFrame,
    order_costs: pd.DataFrame,
    direct_costs: pd.DataFrame,
    bootstrap: Sequence[dict],
    policy_sweep: dict,
) -> dict:
    """Compone el diccionario del JSON desde resultados ya calculados (función pura).

    - `metrics`: `[model, backtest_window, wape, mae, rmse]` (scope global, por ventana).
    - `costs`: `[model, backtest_window, cost, stockout_cost, overstock_cost]` (por ventana, C3).
    - `order_costs` / `direct_costs`: `[backtest_window, cost, stockout_cost, overstock_cost]` del
      pedido τ_c y del directo, sobre las **mismas** filas comparadas (`build_rows`), para el
      ahorro y el desglose rotura/sobrestock del pedido.
    - `bootstrap`: filas ya extraídas con `_bootstrap_rows`.
    - `policy_sweep`: bloque ya construido con `build_policy_sweep` (se copia tal cual).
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
        "stockout_eur_mean": float(order_costs["stockout_cost"].mean()),
        "overstock_eur_mean": float(order_costs["overstock_cost"].mean()),
    }

    return {
        "generated_on": generated_on.isoformat(),
        "windows": windows,
        "models": models,
        "order_policy": order_policy,
        "bootstrap": list(bootstrap),
        "order_policy_sweep": policy_sweep,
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
    # Una sola lectura: la usan el pedido, el bootstrap y el barrido.
    raw, actuals, forecasts, origins, _ = load_inputs(
        quantile_path, predictions_path, db_path, (DIRECT_MODEL, LAG_MODEL, REFERENCE_MODEL)
    )
    rows = build_rows(raw, actuals, forecasts, origins)
    cost_columns = ["backtest_window", "cost", "stockout_cost", "overstock_cost"]
    order_costs = per_window_costs(daily_cost(rows[rows["model"] == ORDER_MODEL]))[cost_columns]
    direct_costs = per_window_costs(daily_cost(rows[rows["model"] == DIRECT_MODEL]))[cost_columns]
    matrices = error_matrices(rows, origins)
    bootstrap = _bootstrap_rows(run_bootstrap(matrices))
    seconds["bootstrap"] = time.perf_counter() - started

    started = time.perf_counter()
    direct_forecasts = forecasts[forecasts["model"] == DIRECT_MODEL]
    raw_quantiles = raw[raw["model"] == QUANTILE_MODEL].drop(columns="model")
    main_evaluation = build_evaluation(raw_quantiles, actuals, origins)
    base = main_evaluation.rows[["backtest_window", "id", "date", "cat_id", "sales", "sell_price"]]
    levels = sweep_levels()
    sweep_rows = policy_sweep_rows(
        raw_quantiles,
        actuals,
        origins,
        direct_forecasts[["backtest_window", "id", "date", "forecast"]],
        levels,
        main_evaluation.rounding_rule,
        base,
    )
    policy_sweep = build_policy_sweep(sweep_rows, levels, main_evaluation.rounding_rule)
    seconds["barrido"] = time.perf_counter() - started

    windows = sorted(metrics["backtest_window"].unique())
    summary = build_summary(
        date.today(),
        windows,
        metrics,
        costs,
        order_costs,
        direct_costs,
        bootstrap,
        policy_sweep,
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
