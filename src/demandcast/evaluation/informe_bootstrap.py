"""Informe Markdown del bootstrap pareado de la diferencia entre modelos (tarea 4.4).

Uso: uv run python -m demandcast.evaluation.informe_bootstrap

Lee `predictions.parquet`, `quantile_predictions.parquet` y `sales_daily` (SOLO LECTURA). El pedido
cuantílico calibrado es EXACTAMENTE el de `intervalos.md`: sale de `build_evaluation` (ajuste
`ZERO_TOLERANCE`, CQR continuo y regla de redondeo elegida con W0). Escribe
docs/resultados/bootstrap.md, que sí se versiona.
"""

import logging
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.bootstrap import (
    CONFIDENCE,
    N_RESAMPLES,
    SEED,
    Differences,
    ErrorMatrices,
    error_matrices,
    percentile_interval,
    point_estimate,
    series_bootstrap,
    verdict,
    weekly_block_bootstrap,
    win_share,
)
from demandcast.evaluation.informe_baselines import markdown_table
from demandcast.evaluation.informe_coste import format_euros, format_number, format_percent
from demandcast.evaluation.informe_intervalos import (
    DEFAULT_PREDICTIONS_PATH,
    DEFAULT_QUANTILE_PATH,
    MODEL,
    ORDER_NAMES,
    load_inputs,
)
from demandcast.evaluation.intervalos import build_evaluation
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "resultados" / "bootstrap.md"
REPORT_COMMAND = "uv run python -m demandcast.evaluation.informe_bootstrap"
RUNNER_COMMAND = "uv run python -m demandcast.evaluation.ejecutar_cuantiles"
MEAN_MODEL = "moving_average_28"
DIRECT_MODEL = "lightgbm_direct"
LAG_MODEL = "lightgbm_lag28"
ORDER_MODEL = ORDER_NAMES["quantile_cal"]
WAPE = "wape"
SAVING = "saving"


@dataclass(frozen=True)
class Pair:
    """Una pareja (primero − segundo) y las métricas que se le calculan."""

    first: str
    second: str
    metrics: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"`{self.first}` − `{self.second}`"


PAIRS = (
    Pair(DIRECT_MODEL, MEAN_MODEL, (WAPE, SAVING)),
    Pair(LAG_MODEL, MEAN_MODEL, (WAPE, SAVING)),
    # La WAPE de un cuantil alto no es comparable: solo coste.
    Pair(ORDER_MODEL, DIRECT_MODEL, (SAVING,)),
)
METRIC_LABELS = {WAPE: "Δ WAPE (puntos)", SAVING: "Ahorro por ventana (€)"}
RELATIVE_LABELS = {WAPE: "Δ WAPE relativa", SAVING: "Ahorro relativo"}


@dataclass(frozen=True)
class PairResult:
    """Resultados bootstrap de una pareja en los dos esquemas."""

    pair: Pair
    series: Differences
    blocks: Differences
    point_series: Differences
    point_blocks: Differences


def _samples(differences: Differences, metric: str, relative: bool) -> object:
    if metric == WAPE:
        return differences.wape_relative if relative else differences.wape
    return differences.saving_relative if relative else differences.saving


def _point(differences: Differences, metric: str, relative: bool = False) -> float:
    return float(_samples(differences, metric, relative)[0])


def _format(value: float, metric: str, relative: bool = False) -> str:
    if pd.isna(value):
        return "n/d"
    if relative:
        return format_percent(value * 100)
    return format_euros(value) if metric == SAVING else format_number(value, 3)


def _interval(result: Differences, metric: str, relative: bool) -> str:
    low, high = percentile_interval(_samples(result, metric, relative))
    return f"[{_format(low, metric, relative)}; {_format(high, metric, relative)}]"


def run_bootstrap(matrices: ErrorMatrices) -> list[PairResult]:
    """Los dos esquemas para cada pareja (pareados, semilla fija por llamada)."""
    return [
        PairResult(
            pair=pair,
            series=series_bootstrap(matrices, pair.first, pair.second),
            blocks=weekly_block_bootstrap(matrices, pair.first, pair.second),
            point_series=point_estimate(matrices, pair.first, pair.second, "series"),
            point_blocks=point_estimate(matrices, pair.first, pair.second, "bloques"),
        )
        for pair in PAIRS
    ]


def _verdict(differences: Differences, metric: str) -> str:
    low, high = percentile_interval(_samples(differences, metric, False))
    return verdict(low, high, higher_is_better=metric == SAVING)


def main_table(results: list[PairResult]) -> str:
    """Estimación puntual, IC por series y por bloques, % ganados y veredictos."""
    rows = []
    for result in results:
        for metric in result.pair.metrics:
            higher = metric == SAVING
            rows.append(
                [
                    result.pair.label,
                    METRIC_LABELS[metric],
                    _format(_point(result.point_series, metric), metric),
                    _interval(result.series, metric, False),
                    _interval(result.blocks, metric, False),
                    format_percent(win_share(_samples(result.series, metric, False), higher) * 100),
                    format_percent(win_share(_samples(result.blocks, metric, False), higher) * 100),
                    _verdict(result.series, metric),
                    _verdict(result.blocks, metric),
                ]
            )
    return markdown_table(
        [
            "Pareja (primero − segundo)",
            "Métrica",
            "Estimación puntual",
            "IC 95 % por series",
            "IC 95 % por bloques",
            "Gana (series)",
            "Gana (bloques)",
            "Veredicto (series)",
            "Veredicto (bloques)",
        ],
        rows,
    )


def point_table(results: list[PairResult]) -> str:
    """Estimaciones puntuales con la definición de cada esquema (deben ser casi iguales)."""
    rows = []
    for result in results:
        for metric in result.pair.metrics:
            rows.append(
                [
                    result.pair.label,
                    METRIC_LABELS[metric],
                    _format(_point(result.point_series, metric), metric),
                    _format(_point(result.point_blocks, metric), metric),
                ]
            )
    return markdown_table(
        [
            "Pareja",
            "Métrica",
            "Definición por series (media de las WAPE por ventana, D4)",
            "Definición por bloques (WAPE agregada)",
        ],
        rows,
    )


def relative_table(results: list[PairResult]) -> str:
    """Las mismas cifras en relativo (% sobre el segundo modelo de la pareja)."""
    rows = []
    for result in results:
        for metric in result.pair.metrics:
            rows.append(
                [
                    result.pair.label,
                    RELATIVE_LABELS[metric],
                    _format(_point(result.point_series, metric, True), metric, True),
                    _interval(result.series, metric, True),
                    _interval(result.blocks, metric, True),
                ]
            )
    return markdown_table(
        [
            "Pareja (primero − segundo)",
            "Métrica",
            "Estimación puntual",
            "IC 95 % por series",
            "IC 95 % por bloques",
        ],
        rows,
    )


def _find(results: list[PairResult], first: str) -> PairResult:
    return next(result for result in results if result.pair.first == first)


def conclusions(results: list[PairResult]) -> list[str]:
    """Conclusiones generadas a partir de las cifras."""
    lines = []
    for first in (DIRECT_MODEL, LAG_MODEL):
        result = _find(results, first)
        wape_point = _format(_point(result.point_series, WAPE), WAPE)
        saving_point = _format(_point(result.point_series, SAVING), SAVING)
        verdicts = {
            (metric, scheme): _verdict(differences, metric)
            for metric in (WAPE, SAVING)
            for scheme, differences in (("series", result.series), ("bloques", result.blocks))
        }
        if all(value == "mejora real" for value in verdicts.values()):
            outcome = "es real según los dos esquemas y las dos métricas"
        elif all(value == "no concluyente" for value in verdicts.values()):
            outcome = "no es concluyente en ningún esquema ni métrica"
        else:
            detail = "; ".join(
                f"{METRIC_LABELS[metric]} por {scheme}: {value}"
                for (metric, scheme), value in verdicts.items()
            )
            outcome = f"depende del esquema y la métrica ({detail})"
        lines.append(
            f"- `{first}` frente a `{MEAN_MODEL}` (Δ WAPE {wape_point}, ahorro {saving_point} "
            f"por ventana): la mejora {outcome}."
        )
    order = _find(results, ORDER_MODEL)
    saving_point = _format(_point(order.point_series, SAVING), SAVING)
    series_verdict = _verdict(order.series, SAVING)
    blocks_verdict = _verdict(order.blocks, SAVING)
    if series_verdict == blocks_verdict == "mejora real":
        outcome = "ahorra de verdad según los dos esquemas"
    else:
        outcome = f"veredicto por series «{series_verdict}» y por bloques «{blocks_verdict}»"
    lines.append(
        f"- Pedir el cuantil calibrado de cada categoría frente a `{DIRECT_MODEL}` "
        f"(ahorro {saving_point} por ventana): {outcome}."
    )
    lines.append(
        "- Con tan pocas semanas el contraste por bloques es grueso; la principal es la de las "
        "series. Los intervalos miden la incertidumbre de muestreo de estas cuatro ventanas, no "
        "la de futuras ventanas con otros supuestos de coste."
    )
    return lines


def build_report(
    rows: pd.DataFrame,
    origins: Mapping[str, pd.Timestamp],
    generated_on: date,
    seconds: dict[str, float] | None = None,
) -> str:
    """Compone el informe desde las filas [model, backtest_window, id, date, cat_id, sales,
    forecast, sell_price] de las cuatro series de previsiones comparadas."""
    started = time.perf_counter()
    matrices = error_matrices(rows, origins)
    results = run_bootstrap(matrices)
    n_series = f"{len(matrices.series_ids):,}".replace(",", ".")
    n_resamples = f"{N_RESAMPLES:,}".replace(",", ".")
    if seconds is not None:
        seconds["bootstrap"] = time.perf_counter() - started
    parts = [
        "# Bootstrap de la diferencia entre modelos",
        "",
        "Intervalos de confianza bootstrap pareados de la diferencia de WAPE y de coste en € entre "
        "modelos, para saber si las mejoras son reales o ruido de muestreo. Se genera a partir de "
        "`predictions.parquet`, `quantile_predictions.parquet` y `sales_daily` en solo lectura; "
        "no reentrena modelos. No se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan resultados, ejecuta antes "
        f"`{RUNNER_COMMAND}`.",
        f"- {n_resamples} remuestreos por esquema, `numpy.random.default_rng({SEED})` en cada "
        f"llamada, IC percentil al {round(CONFIDENCE * 100)} % (percentiles 2,5 y 97,5).",
        "",
        "Siempre pareado: los mismos índices remuestreados sirven a los dos modelos de cada "
        "pareja, así que la diferencia mide solo lo que separa a los modelos y no el azar del "
        "muestreo común. Esquemas:",
        "",
        f"- **Por series (cifra principal)**: se remuestrean con reemplazo las "
        f"{n_series} series completas (en las {len(matrices.windows)} ventanas). La serie es "
        "la unidad de decisión de reposición. En cada remuestreo, la WAPE de cada ventana es "
        "Σ ponderada |e| / Σ ponderada real, se promedian las ventanas (D4) y el coste es el "
        "medio por ventana.",
        f"- **Por bloques semanales (contraste)**: se remuestrean con reemplazo las "
        f"{len(matrices.week_labels)} semanas ({len(matrices.windows)} ventanas × 4 semanas del "
        "horizonte), lo que recoge choques comunes a todas las series. Las ventanas pierden su "
        "identidad, así que la WAPE es la **agregada** Σ|e| / Σ real de las semanas elegidas y el "
        f"coste por ventana es Σ coste / {len(matrices.windows)}. Con solo "
        f"{len(matrices.week_labels)} semanas el contraste es grueso.",
        "",
        "Métricas: diferencia de WAPE en puntos (negativa = el primero mejora) y ahorro en € por "
        "ventana de 28 días con los supuestos C3 de `coste.py` (positivo = el primero ahorra; "
        "supuestos, no datos de Walmart). La tercera pareja es solo de coste: la WAPE de un "
        "cuantil alto no es comparable. Veredicto: «mejora real» si el IC no contiene 0 a favor "
        "del primero, «no concluyente» si lo contiene y «empeora» si no lo contiene en contra.",
        "",
        "## Tabla principal",
        "",
        main_table(results),
        "",
        "Estimaciones puntuales con la definición de cada esquema (casi iguales):",
        "",
        point_table(results),
        "",
        "## En relativo",
        "",
        "Diferencia de WAPE sobre la WAPE del segundo modelo y ahorro sobre su coste, remuestreo a "
        "remuestreo.",
        "",
        relative_table(results),
        "",
        "## Conclusiones",
        "",
        *conclusions(results),
        "",
    ]
    return "\n".join(parts).rstrip() + "\n"


def build_rows(
    raw: pd.DataFrame,
    actuals: pd.DataFrame,
    mean_forecasts: pd.DataFrame,
    origins: Mapping[str, pd.Timestamp],
) -> pd.DataFrame:
    """Filas de las cuatro previsiones comparadas sobre las filas evaluadas de `intervalos.md`.

    El pedido cuantílico calibrado sale de `build_evaluation` (sin reimplementar el posproceso);
    las previsiones de media se unen a esas mismas filas y todo real debe tener previsión (D6).
    """
    evaluation = build_evaluation(
        raw[raw["model"] == MODEL].drop(columns="model"), actuals, origins
    )
    base = evaluation.rows[["backtest_window", "id", "date", "cat_id", "sales", "sell_price"]]
    frames = [base.assign(model=ORDER_MODEL, forecast=evaluation.rows["order_cal"])]
    for model in (DIRECT_MODEL, LAG_MODEL, MEAN_MODEL):
        forecasts = mean_forecasts[mean_forecasts["model"] == model][
            ["backtest_window", "id", "date", "forecast"]
        ]
        merged = base.merge(forecasts, on=["backtest_window", "id", "date"], how="left")
        if merged["forecast"].isna().any():
            raise ValueError(
                f"{int(merged['forecast'].isna().sum())} reales sin previsión de {model} (D6)."
            )
        frames.append(merged.assign(model=model))
    return pd.concat(frames, ignore_index=True)


def load_rows(
    quantile_path: Path, predictions_path: Path, db_path: Path
) -> tuple[pd.DataFrame, dict[str, pd.Timestamp]]:
    """Lee las entradas (solo lectura) y devuelve las filas comparadas y los orígenes."""
    raw, actuals, _, origins, _ = load_inputs(quantile_path, predictions_path, db_path)
    with duckdb.connect() as con:
        forecasts = con.execute(
            "SELECT model, backtest_window, id, date, forecast FROM read_parquet(?) "
            "WHERE model IN (?, ?, ?)",
            [predictions_path.as_posix(), DIRECT_MODEL, LAG_MODEL, MEAN_MODEL],
        ).df()
    return build_rows(raw, actuals, forecasts, origins), origins


def write_report(
    quantile_path: Path = DEFAULT_QUANTILE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    generated_on: date | None = None,
) -> dict[str, float]:
    """Genera el informe desde los archivos existentes; devuelve los tiempos (s)."""
    seconds: dict[str, float] = {}
    started = time.perf_counter()
    rows, origins = load_rows(quantile_path, predictions_path, db_path)
    seconds["carga"] = time.perf_counter() - started
    report = build_report(rows, origins, generated_on or date.today(), seconds)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8", newline="\n")
    return seconds


def main(
    quantile_path: Path = DEFAULT_QUANTILE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> int:
    """Genera el informe; código de salida 1 si faltan resultados."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    missing = [str(path) for path in (quantile_path, predictions_path) if not path.is_file()]
    if missing:
        logging.error(
            "Faltan resultados (%s). Ejecuta antes python -m "
            "demandcast.evaluation.ejecutar_cuantiles.",
            ", ".join(missing),
        )
        return 1
    seconds = write_report(quantile_path, predictions_path, db_path, output_path)
    logging.info(
        "Informe escrito en %s (carga %.0f s, bootstrap %.0f s).",
        output_path,
        seconds["carga"],
        seconds["bootstrap"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
