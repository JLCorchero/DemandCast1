"""Informe Markdown de los cinco modelos (tarea 3.6), sin reejecutar el backtesting.

Uso: uv run python -m demandcast.evaluation.informe_modelos

Lee los parquet ya guardados, sales_daily en SOLO LECTURA (para las ventas reales) y las
importancias del último run de cada LightGBM en MLflow. Solo agrega resultados: no entrena,
no calcula intervalos ni costes. Escribe docs/resultados/modelos.md, que sí se versiona.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.informe_baselines import (
    GLOBAL_SCOPE,
    GROUP_SECTIONS,
    WITHOUT_FALLBACK_SCOPE,
    group_table,
    load_group_means,
    load_model_means,
    load_per_window,
    main_table,
    ordered_models,
    register_metrics,
)
from demandcast.evaluation.informe_comun import (
    BACKTESTING_RUNNER,
    DIRECT_MODEL,
    LAG_MODEL,
    METRICS_PATH,
    MODEL_NAMES,
    NAIVE_MODEL,
    PREDICTIONS_PATH,
    REFERENCE_MODEL,
    SEASONAL_MODEL,
    command,
    evaluation_connection,
    format_number,
    format_percent,
    format_share,
    markdown_table,
    report_path,
    run_report_main,
    write_markdown,
)
from demandcast.evaluation.registro_mlflow import (
    DEFAULT_TRACKING_URI,
    load_feature_importance,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH

DEFAULT_REPORT_PATH = report_path("modelos")
REPORT_COMMAND = command("informe_modelos")
MODEL_DESCRIPTIONS = {
    NAIVE_MODEL: f"`{NAIVE_MODEL}`: repite la última venta observada antes del origen.",
    SEASONAL_MODEL: f"`{SEASONAL_MODEL}`: repite las ventas de la última semana.",
    REFERENCE_MODEL: f"`{REFERENCE_MODEL}`: media de las ventas de los últimos 28 días.",
    LAG_MODEL: f"`{LAG_MODEL}`: LightGBM global con features de lags ≥ 28 días.",
    DIRECT_MODEL: (
        f"`{DIRECT_MODEL}`: LightGBM global con features calculadas en el origen y el día del "
        "horizonte `h`; entrena con 52 orígenes anteriores al origen."
    ),
}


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
    challenger: str = DIRECT_MODEL,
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
    for model in (LAG_MODEL, DIRECT_MODEL):
        difference = wape.loc[model] - wape.loc[REFERENCE_MODEL]
        mean_reference = wape.loc[REFERENCE_MODEL].mean()
        relative = (wape.loc[model].mean() - mean_reference) / mean_reference * 100
        rows.append(
            [
                model,
                *(format_number(difference[window]) for window in windows),
                format_number(difference.mean()),
                format_percent(relative, 3),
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
        [[model, *(format_number(values.loc[model, week]) for week in weeks)] for model in order],
    )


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
                    format_share(row.rate, 3),
                ]
                for row in window_rates.itertuples()
            ]
            + [["Media", "n/d", format_share(mean_rate, 3)]],
        ),
        "",
        "Media de las tasas por ventana, por categoría:",
        "",
        markdown_table(
            ["Categoría", "% de series ganadas"],
            [[category_name, format_share(rate, 3)] for category_name, rate in category.items()],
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
                *(format_number(values.loc[model, window]) for window in windows),
                format_number(means[model]),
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
            [str(position), row.feature, format_share(row.share, 3)]
            for position, row in enumerate(shares.itertuples(), start=1)
        ],
    )


def build_report(
    con: duckdb.DuckDBPyConnection,
    importances: dict[str, pd.DataFrame],
    generated_on: date,
) -> str:
    """Compone el informe completo con las vistas metrics/predictions/actuals/window_origins."""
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
        f"`{BACKTESTING_RUNNER}`.",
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
        f"Diferencia de WAPE de cada LightGBM menos `{REFERENCE_MODEL}` (negativo = mejora). "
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
        f"## Por serie: `{DIRECT_MODEL}` frente a `{REFERENCE_MODEL}`",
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
    for model in (DIRECT_MODEL, LAG_MODEL):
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
    metrics_path: Path = METRICS_PATH,
    predictions_path: Path = PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    generated_on: date | None = None,
) -> None:
    """Genera el informe desde los archivos existentes, sin modificar la base."""
    with evaluation_connection(predictions_path, db_path) as con:
        importances = {
            model: load_feature_importance(model, tracking_uri)
            for model in (DIRECT_MODEL, LAG_MODEL)
        }
        register_metrics(con, metrics_path, MODEL_NAMES)
        report = build_report(con, importances, generated_on or date.today())
    write_markdown(output_path, report)


def main(
    metrics_path: Path = METRICS_PATH,
    predictions_path: Path = PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    tracking_uri: str = DEFAULT_TRACKING_URI,
) -> int:
    """Genera el informe; código de salida 1 si faltan resultados."""
    return run_report_main(
        [metrics_path, predictions_path],
        BACKTESTING_RUNNER,
        output_path,
        lambda: write_report(metrics_path, predictions_path, db_path, output_path, tracking_uri),
    )


if __name__ == "__main__":
    raise SystemExit(main())
