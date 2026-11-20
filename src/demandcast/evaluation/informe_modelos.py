"""Informe Markdown de los cinco modelos (tarea 3.6), sin reejecutar el backtesting.

Uso: uv run python -m demandcast.evaluation.informe_modelos

Lee los parquet ya guardados, sales_daily en SOLO LECTURA (para las ventas reales) y las
importancias del último run de cada LightGBM en MLflow. Solo agrega resultados: no entrena,
no calcula intervalos ni costes. Escribe docs/resultados/modelos.md, que sí se versiona.
"""

import logging
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, resolve_window_dates
from demandcast.evaluation.informe_baselines import (
    GLOBAL_SCOPE,
    GROUP_SECTIONS,
    WITHOUT_FALLBACK_SCOPE,
    format_metric,
    group_table,
    load_group_means,
    load_model_means,
    load_per_window,
    main_table,
    markdown_table,
    ordered_models,
    register_metrics,
)
from demandcast.evaluation.registro_mlflow import (
    DEFAULT_TRACKING_URI,
    load_feature_importance,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_METRICS_PATH = PROJECT_ROOT / "data" / "interim" / "backtesting" / "metrics.parquet"
DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "data" / "interim" / "backtesting" / "predictions.parquet"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "resultados" / "modelos.md"
REPORT_COMMAND = "uv run python -m demandcast.evaluation.informe_modelos"
RUNNER_COMMAND = "uv run python -m demandcast.evaluation.ejecutar_backtesting"
MODEL_NAMES = (
    "naive",
    "seasonal_naive_7",
    "moving_average_28",
    "lightgbm_lag28",
    "lightgbm_direct",
)
REFERENCE_MODEL = "moving_average_28"
CHALLENGER_MODEL = "lightgbm_direct"
MODEL_DESCRIPTIONS = {
    "naive": "`naive`: repite la última venta observada antes del origen.",
    "seasonal_naive_7": "`seasonal_naive_7`: repite las ventas de la última semana.",
    "moving_average_28": "`moving_average_28`: media de las ventas de los últimos 28 días.",
    "lightgbm_lag28": "`lightgbm_lag28`: LightGBM global con features de lags ≥ 28 días.",
    "lightgbm_direct": (
        "`lightgbm_direct`: LightGBM global con features calculadas en el origen y el día del "
        "horizonte `h`; entrena con 52 orígenes anteriores al origen."
    ),
}
EVALUATED_QUERY = """
SELECT p.model, p.backtest_window, p.id, p.date, p.forecast, a.sales,
       a.cat_id, a.dept_id,
       date_diff('day', o.origin, p.date) AS day,
       ceil(date_diff('day', o.origin, p.date) / 7.0) AS week
FROM predictions AS p
JOIN window_origins AS o ON p.backtest_window = o.backtest_window
JOIN actuals AS a ON p.id = a.id AND p.date = a.date
WHERE p.date > o.origin AND p.date <= o.origin + INTERVAL 28 DAYS
"""


def create_evaluated_view(con: duckdb.DuckDBPyConnection) -> None:
    """Vista de predicciones con real observado (D6); los demás días no entran."""
    con.execute(f"CREATE OR REPLACE VIEW evaluated AS {EVALUATED_QUERY}")


def register_predictions(con: duckdb.DuckDBPyConnection, predictions_path: Path) -> None:
    """Crea la vista `predictions` sobre el parquet de predicciones."""
    target = predictions_path.as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW predictions AS SELECT * FROM read_parquet('{target}')")


def weekly_wape(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """WAPE por modelo, ventana y semana del horizonte (1..4), con su n_obs."""
    return (
        con.sql(
            """
        SELECT model, backtest_window, week,
               sum(abs(sales - forecast)) AS abs_error,
               sum(sales) AS total_sales,
               count(*) AS n_obs
        FROM evaluated
        GROUP BY ALL
        ORDER BY model, backtest_window, week
        """
        )
        .df()
        .assign(wape=lambda frame: frame["abs_error"] / frame["total_sales"])
    )


def mean_weekly_wape(per_window: pd.DataFrame) -> pd.DataFrame:
    """Media aritmética por semana de las WAPE de las ventanas."""
    return (
        per_window.groupby(["model", "week"], as_index=False)["wape"]
        .mean()
        .sort_values(["model", "week"])
    )


def bias_by_window(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Σ previsión / Σ real por modelo y ventana (< 1 = infraprevisión)."""
    return con.sql(
        """
        SELECT model, backtest_window, sum(forecast) / sum(sales) AS bias
        FROM evaluated
        GROUP BY ALL
        ORDER BY model, backtest_window
        """
    ).df()


def series_win_rates(
    con: duckdb.DuckDBPyConnection,
    challenger: str = CHALLENGER_MODEL,
    reference: str = REFERENCE_MODEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """% de series en que el retador tiene menos Σ|e|, por ventana y por categoría."""
    comparison = con.sql(
        f"""
        WITH errors AS (
            SELECT backtest_window, id, cat_id, model,
                   sum(abs(sales - forecast)) AS abs_error
            FROM evaluated
            WHERE model IN ('{challenger}', '{reference}')
            GROUP BY ALL
        )
        SELECT backtest_window, id, cat_id,
               max(abs_error) FILTER (WHERE model = '{challenger}') AS challenger_error,
               max(abs_error) FILTER (WHERE model = '{reference}') AS reference_error
        FROM errors
        GROUP BY ALL
        """
    ).df()
    comparisons = comparison.dropna(subset=["challenger_error", "reference_error"]).assign(
        wins=lambda frame: frame["challenger_error"] < frame["reference_error"]
    )

    def summarize(by: list[str]) -> pd.DataFrame:
        return (
            comparisons.groupby(by, as_index=False)["wins"]
            .agg(["sum", "count"])
            .rename(columns={"sum": "wins", "count": "series"})
        )

    return summarize(["backtest_window"]), summarize(["backtest_window", "cat_id"])


def mean_gain_share(importance: pd.DataFrame) -> pd.DataFrame:
    """Cuota media de gain por feature, normalizando por ventana antes de promediar."""
    totals = importance.groupby("backtest_window")["gain"].transform("sum")
    shares = importance.assign(share=importance["gain"] / totals)
    return (
        shares.groupby("feature", as_index=False)["share"]
        .mean()
        .sort_values("share", ascending=False)
        .reset_index(drop=True)
    )


def improvement_table(per_window: pd.DataFrame) -> str:
    """Diferencia de WAPE de cada LightGBM frente a la media móvil (negativo = mejora)."""
    global_rows = per_window.copy()
    wape = global_rows.pivot(index="model", columns="backtest_window", values="wape")
    windows = sorted(global_rows["backtest_window"].unique())
    headers = [
        "Modelo",
        *(f"Δ WAPE {window}" for window in windows),
        "Δ media WAPE",
        "Mejora media",
        "Gana (x/4)",
    ]
    rows = []
    for model in ("lightgbm_lag28", "lightgbm_direct"):
        difference = wape.loc[model] - wape.loc[REFERENCE_MODEL]
        mean_reference = wape.loc[REFERENCE_MODEL].mean()
        relative = (wape.loc[model].mean() - mean_reference) / mean_reference * 100
        rows.append(
            [
                model,
                *(format_metric(difference[window]) for window in windows),
                format_metric(difference.mean()),
                f"{format_metric(relative)} %",
                f"{int((difference < 0).sum())}/{len(windows)}",
            ]
        )
    return markdown_table(headers, rows)


def weekly_table(per_window: pd.DataFrame) -> str:
    """Una fila por modelo y una columna por semana, media de las ventanas."""
    means = mean_weekly_wape(per_window)
    values = means.pivot(index="model", columns="week", values="wape")
    weeks = sorted(means["week"].unique())
    order = means.sort_values(["model", "week"])["model"].drop_duplicates()
    headers = ["Modelo", *(f"Semana {int(week)}" for week in weeks)]
    return markdown_table(
        headers,
        [[model, *(format_metric(values.loc[model, week]) for week in weeks)] for model in order],
    )


def _percent(value: float) -> str:
    return f"{format_metric(value * 100)} %"


def win_rate_table(per_window: pd.DataFrame, by_category: pd.DataFrame) -> str:
    """Porcentaje de series ganadas, por ventana, media y categoría."""
    window_rates = per_window.assign(rate=per_window["wins"] / per_window["series"])
    mean_rate = window_rates["rate"].mean()
    category = (
        by_category.assign(rate=by_category["wins"] / by_category["series"])
        .groupby("cat_id")["rate"]
        .mean()
        .sort_index()
    )
    parts = [
        "Por ventana:",
        "",
        markdown_table(
            ["Ventana", "Series ganadas", "% de series"],
            [
                [
                    row.backtest_window,
                    f"{int(row.wins)} de {int(row.series)}",
                    _percent(row.rate),
                ]
                for row in window_rates.itertuples()
            ]
            + [["Media", "n/d", _percent(mean_rate)]],
        ),
        "",
        "Media de las tasas por ventana, por categoría:",
        "",
        markdown_table(
            ["Categoría", "% de series ganadas"],
            [[category_name, _percent(rate)] for category_name, rate in category.items()],
        ),
    ]
    return "\n".join(parts)


def bias_table(bias: pd.DataFrame) -> str:
    """Sesgo por ventana y su media, una fila por modelo."""
    means = bias.groupby("model")["bias"].mean()
    windows = sorted(bias["backtest_window"].unique())
    values = bias.pivot(index="model", columns="backtest_window", values="bias")
    return markdown_table(
        ["Modelo", *windows, "Media"],
        [
            [
                model,
                *(format_metric(values.loc[model, window]) for window in windows),
                format_metric(means[model]),
            ]
            for model in means.index
        ],
    )


def importance_table(importance: pd.DataFrame) -> str:
    """Top 10 de cuota media de gain, ya normalizada por ventana."""
    shares = mean_gain_share(importance).head(10)
    return markdown_table(
        ["Posición", "Feature", "Cuota media de gain"],
        [
            [str(position), row.feature, _percent(row.share)]
            for position, row in enumerate(shares.itertuples(), start=1)
        ],
    )


def build_report(
    con: duckdb.DuckDBPyConnection,
    importances: dict[str, pd.DataFrame],
    generated_on: date,
) -> str:
    """Compone el informe completo con las vistas metrics/predictions/actuals/window_origins."""
    create_evaluated_view(con)
    all_series = load_per_window(con, GLOBAL_SCOPE)
    without_fallback = load_per_window(con, WITHOUT_FALLBACK_SCOPE)
    all_means = load_model_means(con, GLOBAL_SCOPE)
    kept_means = load_model_means(con, WITHOUT_FALLBACK_SCOPE)
    order = ordered_models(all_means)
    parts = [
        "# Resultados de los modelos",
        "",
        "Resultados del backtesting temporal de tres baselines y dos LightGBM en cuatro ventanas "
        "de 28 días. Se genera a partir de `metrics.parquet` y `predictions.parquet` (ya "
        "ejecutados), `sales_daily` en solo lectura y los últimos runs de MLflow; no reentrena "
        "ni vuelve a evaluar modelos. No se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan resultados, ejecuta antes "
        f"`{RUNNER_COMMAND}`.",
        "",
        "Definiciones:",
        "",
        "- **WAPE** = Σ|real − previsión| / Σ real; **MAE** = media de |real − previsión|; "
        "**RMSE** = raíz de la media de (real − previsión)².",
        "- **Cifra principal (D4)**: media aritmética de las WAPE por ventana, "
        "no la WAPE combinada.",
        "- **Fallback (D2)**: series sin historia suficiente en el origen, previstas con la media "
        "de los días disponibles (0 si no hay ninguno).",
        "- Los días sin venta real observada no entran en las métricas adicionales (D6).",
        "",
        "Modelos:",
        "",
        *(f"- {description}" for description in MODEL_DESCRIPTIONS.values()),
        "",
        "## Tabla principal",
        "",
        "WAPE por ventana y media de las métricas por ventana, de mejor a peor media de WAPE.",
        "",
        main_table(all_series, all_means),
        "",
        "## Sin las series con fallback (D2)",
        "",
        main_table(without_fallback, kept_means),
        "",
        "## Mejora frente a la media móvil 28",
        "",
        "Diferencia de WAPE de cada LightGBM menos `moving_average_28` (negativo = mejora). "
        "La mejora relativa se calcula con las medias D4: (WAPE del modelo − WAPE de referencia) "
        "/ WAPE de referencia.",
        "",
        improvement_table(all_series),
        "",
        "## WAPE por semana del horizonte",
        "",
        "Semana = ⌈(día − origen)/7⌉, de 1 a 4. Cada celda es la media de las WAPE de esa "
        "semana en las cuatro ventanas, uniendo predicciones y ventas reales "
        "solo en días con real.",
        "",
        weekly_table(weekly_wape(con)),
    ]
    for scope, title, label in GROUP_SECTIONS:
        parts += [
            "",
            f"## {title}",
            "",
            "Media de las WAPE de las ventanas en las que aparece el grupo, por modelo; "
            "`Ventanas` indica cuántas son y `n_obs medio`, las observaciones "
            "evaluadas por ventana.",
            "",
            group_table(load_group_means(con, scope), order, label),
        ]
    wins, category_wins = series_win_rates(con)
    parts += [
        "",
        "## Por serie: `lightgbm_direct` frente a `moving_average_28`",
        "",
        "Porcentaje de series en las que el directo tiene menos error absoluto total (Σ|e|) "
        "en la ventana; los empates no cuentan como victoria.",
        "",
        win_rate_table(wins, category_wins),
        "",
        "## Sesgo de las previsiones",
        "",
        "Σ previsión / Σ real por modelo: menos de 1 indica infraprevisión; "
        "más de 1, sobreprevisión.",
        "",
        bias_table(bias_by_window(con)),
        "",
        "## Importancia de las features (gain)",
        "",
        "Top 10 por cuota media: el gain de cada feature se divide por el gain total de su "
        "ventana y se promedia esa cuota en las cuatro ventanas.",
        "",
    ]
    for model in ("lightgbm_direct", "lightgbm_lag28"):
        parts += [f"### {model}", "", importance_table(importances[model]), ""]
    parts += [
        "## Limitaciones",
        "",
        "- Solo se ha evaluado una configuración fija de hiperparámetros, sin ajuste.",
        "- Las diferencias entre modelos todavía no tienen contraste estadístico: el bootstrap "
        "corresponde a la fase 4.",
        "- El peso de `item_id` en la importancia sugiere memorización por serie; el modelo no "
        "debería generalizarse a productos nuevos sin evaluarlos aparte.",
        "",
    ]
    return "\n".join(parts).rstrip() + "\n"


def write_report(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    generated_on: date | None = None,
) -> None:
    """Genera el informe desde los archivos existentes, sin modificar la base."""
    importances = {
        model: load_feature_importance(model, tracking_uri)
        for model in ("lightgbm_direct", "lightgbm_lag28")
    }
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        register_metrics(con, metrics_path, MODEL_NAMES)
        register_predictions(con, predictions_path)
        target = db_path.as_posix().replace("'", "''")
        con.execute(f"ATTACH '{target}' AS real (READ_ONLY)")
        con.execute(
            "CREATE OR REPLACE VIEW actuals AS "
            "SELECT id, date, sales, cat_id, dept_id FROM real.sales_daily"
        )
        con.execute("USE real")
        origins = pd.DataFrame(
            [
                {
                    "backtest_window": window.name,
                    "origin": resolve_window_dates(con, window).origin,
                }
                for window in BACKTEST_WINDOWS
            ]
        )
        con.execute("USE memory")
        con.register("window_origins", origins)
        report = build_report(con, importances, generated_on or date.today())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8", newline="\n")


def main(
    metrics_path: Path = DEFAULT_METRICS_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    tracking_uri: str = DEFAULT_TRACKING_URI,
) -> int:
    """Genera el informe; código de salida 1 si faltan resultados."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    missing = [str(path) for path in (metrics_path, predictions_path) if not path.is_file()]
    if missing:
        logging.error(
            "Faltan resultados (%s). Ejecuta antes python -m "
            "demandcast.evaluation.ejecutar_backtesting.",
            ", ".join(missing),
        )
        return 1
    write_report(metrics_path, predictions_path, db_path, output_path, tracking_uri)
    logging.info("Informe escrito en %s.", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
