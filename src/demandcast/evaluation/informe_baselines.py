"""Informe en Markdown con los resultados de los baselines (tarea 2.5).

Uso: uv run python -m demandcast.evaluation.informe_baselines

Lee data/interim/backtesting/metrics.parquet (lo genera ejecutar_backtesting) con DuckDB y
escribe docs/resultados/baselines.md: solo agregados, sin datos. El informe describe qué
muestra cada tabla; el análisis de por qué gana cada modelo es de la fase 4.

Decisiones que aplica:
- D4: la cifra principal es la media aritmética de las WAPE por ventana, no la WAPE combinada.
- D2: se repite la tabla principal sin las series con fallback.
- Las tablas por grupo promedian solo las ventanas en las que el grupo aparece (p. ej. la serie
  lanzada a mitad de horizonte, "sin_clase", solo cuenta en las ventanas donde hay datos) y la
  columna "Ventanas" dice cuántas son.
- Sin dependencias nuevas: el formateador de tablas Markdown es propio (`informe_comun`).
"""

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.informe_comun import (
    BACKTESTING_RUNNER,
    METRICS_PATH,
    command,
    format_count,
    format_number,
    markdown_table,
    report_path,
    run_report_main,
    write_markdown,
)
from demandcast.evaluation.metricas import METRIC_NAMES
from demandcast.models.baselines import BASELINES

BASELINE_NAMES = tuple(baseline.name for baseline in BASELINES)

DEFAULT_REPORT_PATH = report_path("baselines")
REPORT_COMMAND = command("informe_baselines")

# Los dos scopes globales (todas las series y sin las series con fallback, D2).
GLOBAL_SCOPE = "global"
WITHOUT_FALLBACK_SCOPE = "global_without_fallback"
GROUP_SECTIONS = (
    ("cat_id", "Por categoría (`cat_id`)", "Categoría"),
    ("dept_id", "Por departamento (`dept_id`)", "Departamento"),
    ("demand_class", "Por clase de demanda ADI/CV² (`demand_class`)", "Clase"),
)

# Consultas sobre la vista `metrics` (el parquet del runner). "group" va entre comillas
# porque es palabra reservada.
WINDOW_QUERY = """
SELECT model, backtest_window, wape, mae, rmse, n_obs
FROM metrics
WHERE scope = ?
"""
MODEL_MEANS_QUERY = """
SELECT model, avg(wape) AS wape, avg(mae) AS mae, avg(rmse) AS rmse
FROM metrics
WHERE scope = ?
GROUP BY model
"""
GROUP_MEANS_QUERY = """
SELECT "group", model, avg(wape) AS wape, count(*) AS windows, avg(n_obs) AS n_obs
FROM metrics
WHERE scope = ?
GROUP BY "group", model
"""


def ordered_models(model_means: pd.DataFrame) -> list[str]:
    """Modelos de mejor a peor media de WAPE; a igualdad, por nombre."""
    return list(model_means.sort_values(["wape", "model"])["model"])


def main_table(per_window: pd.DataFrame, model_means: pd.DataFrame) -> str:
    """WAPE por ventana, media de las WAPE, y media de MAE y de RMSE; una fila por modelo."""
    windows = sorted(per_window["backtest_window"].unique())
    wape = per_window.pivot(index="model", columns="backtest_window", values="wape")
    means = model_means.set_index("model")
    headers = [
        "Modelo",
        *(f"WAPE {window}" for window in windows),
        "Media WAPE",
        "Media MAE",
        "Media RMSE",
    ]
    rows = [
        [
            model,
            *(format_number(wape.loc[model, window]) for window in windows),
            *(format_number(means.loc[model, name]) for name in METRIC_NAMES),
        ]
        for model in ordered_models(model_means)
    ]
    return markdown_table(headers, rows)


def _excluded_lines(all_series: pd.DataFrame, without_fallback: pd.DataFrame) -> list[str]:
    """Una línea por modelo con las observaciones excluidas en cada ventana (D2).

    Se obtienen de comparar n_obs entre los scopes global y sin fallback: son observaciones
    (serie × día), no series, porque los resultados no guardan el recuento de series.
    """
    merged = all_series.merge(
        without_fallback, on=["model", "backtest_window"], suffixes=("_all", "_kept")
    )
    merged["excluded"] = merged["n_obs_all"] - merged["n_obs_kept"]
    lines = []
    for model, rows in merged.groupby("model", sort=True):
        by_window = ", ".join(
            f"{row.backtest_window} {format_count(row.excluded)}"
            for row in rows.sort_values("backtest_window").itertuples()
        )
        lines.append(f"- `{model}`: {by_window}")
    return lines


def group_table(group_means: pd.DataFrame, model_order: list[str], label: str) -> str:
    """Media de WAPE por modelo, ventanas en las que aparece y n_obs medio por ventana."""
    wape = group_means.pivot(index="group", columns="model", values="wape")
    info = group_means.groupby("group").agg(windows=("windows", "max"), n_obs=("n_obs", "mean"))
    headers = [label, *(f"WAPE {model}" for model in model_order), "Ventanas", "n_obs medio"]
    rows = [
        [
            str(group),
            *(format_number(wape.loc[group, model]) for model in model_order),
            str(int(info.loc[group, "windows"])),
            format_count(info.loc[group, "n_obs"]),
        ]
        for group in sorted(wape.index)
    ]
    return markdown_table(headers, rows)


def load_per_window(con: duckdb.DuckDBPyConnection, scope: str) -> pd.DataFrame:
    """Métricas por modelo y ventana de un scope global."""
    return con.execute(WINDOW_QUERY, [scope]).df()


def load_model_means(con: duckdb.DuckDBPyConnection, scope: str) -> pd.DataFrame:
    """Media aritmética por modelo de las métricas de cada ventana (D4)."""
    return con.execute(MODEL_MEANS_QUERY, [scope]).df()


def load_group_means(con: duckdb.DuckDBPyConnection, scope: str) -> pd.DataFrame:
    """Media de WAPE y n_obs por grupo y modelo, sobre las ventanas en las que el grupo aparece."""
    return con.execute(GROUP_MEANS_QUERY, [scope]).df()


def register_metrics(
    con: duckdb.DuckDBPyConnection, metrics_path: Path, models: Sequence[str] = BASELINE_NAMES
) -> None:
    """Crea la vista `metrics` sobre el parquet de resultados, solo con los modelos dados.

    Por defecto, los baselines.

    El parquet puede contener también los LightGBM (3.5): este informe es de los baselines.
    """
    target = metrics_path.as_posix().replace("'", "''")
    names = ", ".join("'" + name.replace("'", "''") + "'" for name in models)
    con.execute(
        "CREATE OR REPLACE VIEW metrics AS "
        f"SELECT * FROM read_parquet('{target}') WHERE model IN ({names})"
    )


def build_report(con: duckdb.DuckDBPyConnection, generated_on: date) -> str:
    """Compone el informe completo (Markdown) a partir de la vista `metrics`."""
    all_series = load_per_window(con, GLOBAL_SCOPE)
    without_fallback = load_per_window(con, WITHOUT_FALLBACK_SCOPE)
    all_means = load_model_means(con, GLOBAL_SCOPE)
    kept_means = load_model_means(con, WITHOUT_FALLBACK_SCOPE)
    n_windows = all_series["backtest_window"].nunique()

    parts = [
        "# Resultados de los baselines",
        "",
        "Resultados del backtesting de los baselines con origen móvil y ventanas de 28 días. "
        "Informe generado a partir de `data/interim/backtesting/metrics.parquet`: no se edita "
        "a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}` (si no existen los resultados, ejecuta antes "
        f"`{BACKTESTING_RUNNER}`).",
        "",
        "Definiciones:",
        "",
        "- **WAPE** = Σ|real − previsión| / Σ real, sobre todas las series y días de la ventana.",
        "- **MAE** = media de |real − previsión| y **RMSE** = raíz de la media de "
        "(real − previsión)².",
        f"- **Cifra principal (D4)**: media aritmética de las {n_windows} WAPE por ventana; "
        "no es la WAPE combinada de todas las ventanas.",
        "- **Series con fallback (D2)**: series sin historia suficiente en el origen, cuya "
        "previsión es la media de los días disponibles (0 si no hay ninguno).",
        "",
        "## Todas las series",
        "",
        "WAPE de cada ventana, media de las WAPE y media de MAE y de RMSE, de mejor a peor "
        "media de WAPE.",
        "",
        main_table(all_series, all_means),
        "",
        "## Sin las series con fallback (D2)",
        "",
        "La misma tabla sin las series con fallback.",
        "",
        main_table(without_fallback, kept_means),
        "",
        "Observaciones (serie × día) excluidas por modelo y ventana:",
        "",
        *_excluded_lines(all_series, without_fallback),
    ]

    model_order = ordered_models(all_means)
    for scope, title, label in GROUP_SECTIONS:
        parts += [
            "",
            f"## {title}",
            "",
            "Media de las WAPE de las ventanas en las que aparece el grupo, para cada modelo; "
            "`Ventanas` es el número de esas ventanas y `n_obs medio`, las observaciones "
            "(serie × día) evaluadas por ventana.",
            "",
            group_table(load_group_means(con, scope), model_order, label),
        ]
    return "\n".join(parts) + "\n"


def write_report(
    metrics_path: Path = METRICS_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    generated_on: date | None = None,
    models: Sequence[str] = BASELINE_NAMES,
) -> None:
    """Lee los resultados y escribe el informe (UTF-8 y saltos de línea LF en cualquier sistema)."""
    with duckdb.connect() as con:
        register_metrics(con, metrics_path, models)
        report = build_report(con, generated_on or date.today())
    write_markdown(output_path, report)


def main(
    metrics_path: Path = METRICS_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    models: Sequence[str] = BASELINE_NAMES,
) -> int:
    """Genera el informe; código de salida 1 si faltan los resultados del backtesting."""
    return run_report_main(
        [metrics_path],
        BACKTESTING_RUNNER,
        output_path,
        lambda: write_report(metrics_path, output_path, models=models),
    )


if __name__ == "__main__":
    raise SystemExit(main())
