"""Análisis por serie de dónde gana el naive estacional 7 (tarea 4.1).

Uso: uv run python -m demandcast.evaluation.analisis_naive_estacional

No reejecuta modelos: usa las predicciones ya guardadas y agrega sus errores con los reales.
El perfil histórico se calcula solo con sales_eda, anterior a la primera ventana, y sin días de
la tienda cerrada. Escribe docs/resultados/naive_estacional.md, que sí se versiona.
"""

import logging
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, resolve_window_dates
from demandcast.evaluation.informe_baselines import format_count, format_metric, markdown_table
from demandcast.evaluation.informe_modelos import (
    create_evaluated_view,
    register_predictions,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_PREDICTIONS_PATH = PROJECT_ROOT / "data" / "interim" / "backtesting" / "predictions.parquet"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "resultados" / "naive_estacional.md"
REPORT_COMMAND = "uv run python -m demandcast.evaluation.analisis_naive_estacional"
RUNNER_COMMAND = "uv run python -m demandcast.evaluation.ejecutar_backtesting"
PROFILE_SQL_PATH = PROJECT_ROOT / "sql" / "22_perfil_series.sql"
CLASS_SQL_PATH = PROJECT_ROOT / "sql" / "20_clase_por_serie.sql"
NAIVE_MODEL = "seasonal_naive_7"
RIVALS = ("moving_average_28", "lightgbm_direct")
PROFILE_FEATURES = ("mean_sales", "zero_share", "weekly_strength", "trend_ratio")
# Los errores son sumas de previsiones float: dos errores iguales en aritmética exacta pueden
# diferir en ~1e-14 según el orden de suma. Por debajo de esta tolerancia se consideran empate.
TIE_TOLERANCE = 1e-6
# Umbral para decir que el naive estacional "prevé casi siempre 0" en una serie.
MOSTLY_ZERO_SHARE = 0.8
PROFILE_LABELS = {
    "mean_sales": "Nivel de ventas (`mean_sales`)",
    "zero_share": "Proporción de ceros (`zero_share`)",
    "weekly_strength": "Fuerza semanal (`weekly_strength`)",
    "trend_ratio": "Tendencia (`trend_ratio`)",
}


def _read_sql(path: Path) -> str:
    """Lee una consulta versionada sin modificarla."""
    return path.read_text(encoding="utf-8")


def create_series_profile(
    con: duckdb.DuckDBPyConnection,
    profile_sql_path: Path = PROFILE_SQL_PATH,
    class_sql_path: Path = CLASS_SQL_PATH,
) -> pd.DataFrame:
    """Crea y devuelve el perfil; `actuals` y `sales_eda` deben estar disponibles.

    `sales_daily` solo suministra el catálogo `actuals` (id/categoría/departamento). La consulta
    22 no lo lee: todas sus características de ventas se derivan de `sales_eda`.
    """
    con.execute(
        "CREATE OR REPLACE TEMP VIEW series_catalog AS "
        "SELECT DISTINCT id, cat_id, dept_id FROM actuals"
    )
    class_query = _read_sql(class_sql_path).rstrip().removesuffix(";")
    con.execute(f"CREATE OR REPLACE TEMP VIEW series_classes AS {class_query}")
    return con.execute(_read_sql(profile_sql_path)).df()


def series_comparison(con: duckdb.DuckDBPyConnection, rival: str) -> pd.DataFrame:
    """Una fila por serie: errores acumulados, estado, ganancia y ventanas ganadas."""
    if rival not in RIVALS:
        raise ValueError(f"Rival no soportado: {rival}")
    result = con.execute(
        """
        WITH errors AS (
            SELECT backtest_window, id, cat_id, dept_id, model,
                   sum(abs(sales - forecast)) AS abs_error,
                   sum(abs(sales)) AS zero_error,
                   count(*) FILTER (WHERE forecast = 0) AS zero_forecasts,
                   count(*) AS n_days
            FROM evaluated
            WHERE model IN (?, ?)
            GROUP BY ALL
        ),
        paired AS (
            SELECT backtest_window, id, cat_id, dept_id,
                   max(abs_error) FILTER (WHERE model = ?) AS naive_error,
                   max(abs_error) FILTER (WHERE model = ?) AS rival_error,
                   max(zero_error) FILTER (WHERE model = ?) AS zero_error,
                   max(zero_forecasts) FILTER (WHERE model = ?) AS naive_zero_forecasts,
                   max(n_days) FILTER (WHERE model = ?) AS n_days
            FROM errors
            GROUP BY ALL
        ),
        total AS (
            SELECT id, cat_id, dept_id,
                   sum(naive_error) AS naive_error,
                   sum(rival_error) AS rival_error,
                   sum(zero_error) AS zero_error,
                   sum(naive_zero_forecasts) / sum(n_days) AS naive_zero_share,
                   count(*) AS n_windows,
                   count(*) FILTER (WHERE naive_error < rival_error - ?) AS windows_won
            FROM paired
            GROUP BY ALL
        )
        SELECT * FROM total ORDER BY id
        """,
        [
            NAIVE_MODEL,
            rival,
            NAIVE_MODEL,
            rival,
            NAIVE_MODEL,
            NAIVE_MODEL,
            NAIVE_MODEL,
            TIE_TOLERANCE,
        ],
    ).df()
    if result[["naive_error", "rival_error"]].isna().any().any():
        missing = result.loc[result[["naive_error", "rival_error"]].isna().any(axis=1), "id"]
        raise ValueError(f"Faltan errores para una comparación: {', '.join(missing)}")
    result["rival"] = rival
    result["outcome"] = _compare(result["naive_error"], result["rival_error"])
    result["relative_gain"] = (
        (result["rival_error"] - result["naive_error"]) / result["rival_error"]
    ).where(result["rival_error"] != 0)
    return result


def _compare(naive_error: pd.Series, rival_error: pd.Series) -> pd.Series:
    """'gana' / 'empate' / 'pierde' del naive frente al rival, con tolerancia TIE_TOLERANCE."""
    difference = naive_error - rival_error
    outcome = pd.Series("empate", index=naive_error.index)
    outcome[difference < -TIE_TOLERANCE] = "gana"
    outcome[difference > TIE_TOLERANCE] = "pierde"
    return outcome


def all_series_comparisons(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Comparaciones del naive estacional con sus dos rivales, apiladas."""
    return pd.concat([series_comparison(con, rival) for rival in RIVALS], ignore_index=True)


def wape_by_window(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """WAPE por ventana recalculada con la misma unión exacta usada por el análisis."""
    return con.sql(
        f"""
        SELECT model, backtest_window,
               sum(abs(sales - forecast)) / sum(sales) AS wape
        FROM evaluated
        WHERE model IN ('{NAIVE_MODEL}', 'moving_average_28')
        GROUP BY model, backtest_window
        ORDER BY model, backtest_window
        """
    ).df()


def _outcome_summary(comparison: pd.DataFrame) -> pd.DataFrame:
    """Recuento, cuota del error y victorias 4/4, separados por rival."""
    rows = []
    for rival, frame in comparison.groupby("rival", sort=False):
        wins = int((frame["outcome"] == "gana").sum())
        ties = int((frame["outcome"] == "empate").sum())
        losses = int((frame["outcome"] == "pierde").sum())
        total_rival_error = frame["rival_error"].sum()
        winners = frame[frame["outcome"] == "gana"]
        winning_rival_error = winners["rival_error"].sum()
        saved_error = (winners["rival_error"] - winners["naive_error"]).sum()
        rows.append(
            {
                "rival": rival,
                "wins": wins,
                "ties": ties,
                "losses": losses,
                "win_rate": wins / (wins + losses) if wins + losses else float("nan"),
                "wins_all_windows": int(
                    ((frame["outcome"] == "gana") & (frame["windows_won"] == 4)).sum()
                ),
                "rival_error_share": winning_rival_error / total_rival_error
                if total_rival_error
                else float("nan"),
                "saved_error_share": saved_error / total_rival_error
                if total_rival_error
                else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def _group_summary(comparison: pd.DataFrame, column: str) -> pd.DataFrame:
    """Resultados gana/empata/pierde y tasa por rival y grupo de serie."""
    work = comparison.copy()
    work[column] = work[column].fillna("sin_clase")
    summary = (
        work.assign(
            wins=work["outcome"].eq("gana").astype(int),
            ties=work["outcome"].eq("empate").astype(int),
            losses=work["outcome"].eq("pierde").astype(int),
        )
        .groupby(["rival", column], as_index=False)
        .agg(wins=("wins", "sum"), ties=("ties", "sum"), losses=("losses", "sum"))
    )
    summary["n_series"] = summary["wins"] + summary["ties"] + summary["losses"]
    summary["win_rate"] = summary["wins"] / (summary["wins"] + summary["losses"])
    return summary.sort_values(["rival", column]).reset_index(drop=True)


def _merge_profile(comparison: pd.DataFrame, profile: pd.DataFrame) -> pd.DataFrame:
    """Añade el perfil fijo, conservando todas las series de comparación."""
    return comparison.merge(
        profile, on=["id", "cat_id", "dept_id"], how="left", validate="many_to_one"
    )


def quintile_summary(
    comparison: pd.DataFrame,
    profile: pd.DataFrame,
    feature: str,
) -> pd.DataFrame:
    """Resultados por quintil de un perfil; las series NULL forman una fila separada."""
    if feature not in PROFILE_FEATURES:
        raise ValueError(f"Feature de perfil no soportada: {feature}")
    work = _merge_profile(comparison, profile)
    ranked = work[work[feature].notna()].copy()
    if not ranked.empty:
        ranked = ranked.sort_values([feature, "id"], kind="stable").reset_index(drop=True)
        ranks = ranked.groupby("rival", sort=False)[feature].cumcount() + 1
        sizes = ranked.groupby("rival", sort=False)[feature].transform("size")
        ranked["quintile_number"] = ((ranks - 1) * 5 // sizes) + 1
    null_rows = work[work[feature].isna()].copy()
    null_rows["quintile_number"] = 0

    def summarize(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        if frame.empty:
            return pd.DataFrame()
        summary = (
            frame.assign(
                wins=frame["outcome"].eq("gana").astype(int),
                ties=frame["outcome"].eq("empate").astype(int),
                losses=frame["outcome"].eq("pierde").astype(int),
            )
            .groupby(["rival", "quintile_number"], as_index=False)
            .agg(
                low=(feature, "min"),
                high=(feature, "max"),
                wins=("wins", "sum"),
                ties=("ties", "sum"),
                losses=("losses", "sum"),
            )
        )
        summary["quintile"] = label
        return summary

    pieces = [summarize(ranked, "Q"), summarize(null_rows, "Sin perfil")]
    summary = pd.concat([piece for piece in pieces if not piece.empty], ignore_index=True)
    if not summary.empty:
        populated = summary["quintile"].eq("Q")
        summary.loc[populated, "quintile"] = "Q" + summary.loc[populated, "quintile_number"].astype(
            str
        )
    summary["n_series"] = summary["wins"] + summary["ties"] + summary["losses"]
    summary["win_rate"] = summary["wins"] / (summary["wins"] + summary["losses"])
    return summary.sort_values(
        ["rival", "quintile_number"], key=lambda values: values, ignore_index=True
    )


def winner_loser_medians(
    comparison: pd.DataFrame, profile: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Medianas del perfil de ganadoras y perdedoras frente a la media móvil; con recuentos."""
    moving = _merge_profile(comparison[comparison["rival"].eq("moving_average_28")], profile)
    records = []
    sizes = []
    for outcome in ("gana", "pierde"):
        frame = moving[moving["outcome"].eq(outcome)]
        record = {
            "outcome": outcome,
            **{feature: frame[feature].median() for feature in PROFILE_FEATURES},
        }
        records.append(record)
        sizes.append({"outcome": outcome, "n_series": len(frame)})
    return pd.DataFrame(records), pd.DataFrame(sizes)


def zero_diagnostic(comparison: pd.DataFrame) -> pd.DataFrame:
    """Diagnóstico de los ceros por rival, en las series que gana y en las que pierde el naive.

    Compara con el pronóstico constante 0 (error = Σ ventas reales): si en las series que gana
    el naive también gana el 0, la ventaja viene de prever ceros, no del patrón semanal.
    """
    rows = []
    for (rival, outcome), frame in comparison.groupby(["rival", "outcome"], sort=False):
        if outcome == "empate":
            continue
        rows.append(
            {
                "rival": rival,
                "outcome": outcome,
                "n_series": len(frame),
                "zero_beats_rival": (
                    _compare(frame["zero_error"], frame["rival_error"]) == "gana"
                ).mean(),
                "zero_not_worse_than_naive": (
                    _compare(frame["zero_error"], frame["naive_error"]) != "pierde"
                ).mean(),
                "median_naive_zero_share": frame["naive_zero_share"].median(),
                "mostly_zero": (frame["naive_zero_share"] > MOSTLY_ZERO_SHARE).mean(),
            }
        )
    order = {"gana": 0, "pierde": 1}
    result = pd.DataFrame(rows)
    result["rival_order"] = result["rival"].map(RIVALS.index)
    result["outcome_order"] = result["outcome"].map(order)
    return (
        result.sort_values(["rival_order", "outcome_order"])
        .drop(columns=["rival_order", "outcome_order"])
        .reset_index(drop=True)
    )


def _percent(value: float) -> str:
    """Porcentaje con coma decimal y un decimal; n/d si no está definido."""
    return f"{value * 100:.1f}".replace(".", ",") + " %" if pd.notna(value) else "n/d"


def _format_error(value: float) -> str:
    """Error absoluto acumulado: un decimal y punto de millar (p. ej. 1.686,0)."""
    if pd.isna(value):
        return "n/d"
    return f"{value:,.1f}".replace(",", "_").replace(".", ",").replace("_", ".")


def _outcome_table(summary: pd.DataFrame) -> str:
    return markdown_table(
        [
            "Rival",
            "Gana",
            "Empata",
            "Pierde",
            "% victorias",
            "Gana 4/4",
            "Cuota del error",
            "Error ahorrado",
        ],
        [
            [
                row.rival,
                format_count(row.wins),
                format_count(row.ties),
                format_count(row.losses),
                _percent(row.win_rate),
                format_count(row.wins_all_windows),
                _percent(row.rival_error_share),
                _percent(row.saved_error_share),
            ]
            for row in summary.itertuples()
        ],
    )


def _group_table(summary: pd.DataFrame, label: str, rival: str) -> str:
    rows = summary[summary["rival"].eq(rival)]
    group_column = next(
        column
        for column in rows.columns
        if column not in {"rival", "wins", "ties", "losses", "n_series", "win_rate"}
    )
    return markdown_table(
        [label, "Series", "Gana / empata / pierde", "% victorias (sin empates)"],
        [
            [
                str(getattr(row, group_column)),
                format_count(row.n_series),
                f"{format_count(row.wins)} / {format_count(row.ties)} / {format_count(row.losses)}",
                _percent(row.win_rate),
            ]
            for row in rows.itertuples()
        ],
    )


def _quintile_table(summary: pd.DataFrame, rival: str) -> str:
    rows = summary[summary["rival"].eq(rival)]
    return markdown_table(
        ["Quintil", "Límite", "Series", "Gana / empata / pierde", "% victorias"],
        [
            [
                row.quintile,
                f"[{format_metric(row.low)}, {format_metric(row.high)}]"
                if row.quintile != "Sin perfil"
                else "n/d",
                format_count(row.n_series),
                f"{format_count(row.wins)} / {format_count(row.ties)} / {format_count(row.losses)}",
                _percent(row.win_rate),
            ]
            for row in rows.itertuples()
        ],
    )


def _zero_table(diagnostic: pd.DataFrame) -> str:
    labels = {"gana": "Gana el naive", "pierde": "Pierde el naive"}
    return markdown_table(
        [
            "Rival",
            "Series",
            "Grupo",
            "El 0 bate al rival",
            "El 0 no es peor que el naive",
            "Mediana de días con previsión 0 del naive",
            f"Naive con > {int(MOSTLY_ZERO_SHARE * 100)} % de días a 0",
        ],
        [
            [
                row.rival,
                format_count(row.n_series),
                labels[row.outcome],
                _percent(row.zero_beats_rival),
                _percent(row.zero_not_worse_than_naive),
                _percent(row.median_naive_zero_share),
                _percent(row.mostly_zero),
            ]
            for row in diagnostic.itertuples()
        ],
    )


def _median_table(medians: pd.DataFrame, sizes: pd.DataFrame) -> str:
    combined = medians.merge(sizes, on="outcome")
    labels = {"gana": "Ganadoras", "pierde": "Perdedoras"}
    return markdown_table(
        ["Resultado", "Series", *(feature for feature in PROFILE_FEATURES)],
        [
            [
                labels[row.outcome],
                format_count(row.n_series),
                *(format_metric(getattr(row, feature)) for feature in PROFILE_FEATURES),
            ]
            for row in combined.itertuples()
        ],
    )


def _top_series_table(comparison: pd.DataFrame, profile: pd.DataFrame) -> str:
    moving = _merge_profile(comparison[comparison["rival"].eq("moving_average_28")], profile)
    direct = comparison[comparison["rival"].eq("lightgbm_direct")][
        ["id", "naive_error", "rival_error", "windows_won"]
    ].rename(
        columns={
            "naive_error": "direct_naive_error",
            "rival_error": "direct_error",
            "windows_won": "direct_windows_won",
        }
    )
    top = (
        moving[moving["outcome"].eq("gana")]
        .assign(error_saved=lambda frame: frame["rival_error"] - frame["naive_error"])
        .merge(direct, on="id", validate="1:1")
        .sort_values(["error_saved", "id"], ascending=[False, True])
        .head(15)
    )
    return markdown_table(
        [
            "id",
            "Categoría",
            "Clase",
            "mean_sales",
            "zero_share",
            "weekly_strength",
            "trend_ratio",
            "Error seasonal",
            "Error media móvil",
            "Error LightGBM",
            "Ahorro",
            "Ventanas ganadas vs MA",
            "Ventanas ganadas vs LGBM",
        ],
        [
            [
                row.id,
                row.cat_id,
                row.demand_class if pd.notna(row.demand_class) else "sin_clase",
                format_metric(row.mean_sales),
                format_metric(row.zero_share),
                format_metric(row.weekly_strength),
                format_metric(row.trend_ratio),
                _format_error(row.naive_error),
                _format_error(row.rival_error),
                _format_error(row.direct_error),
                _format_error(row.error_saved),
                f"{int(row.windows_won)}/{int(row.n_windows)}",
                f"{int(row.direct_windows_won)}/4",
            ]
            for row in top.itertuples()
        ],
    )


def _quintile_rate(quintiles: dict[str, pd.DataFrame], feature: str, rival: str, q: str) -> float:
    """Tasa de victorias del naive en un quintil concreto de una característica del perfil."""
    summary = quintiles[feature]
    row = summary[summary["rival"].eq(rival) & summary["quintile"].eq(q)]
    return float(row["win_rate"].iloc[0]) if not row.empty else float("nan")


def _direction(low: float, high: float) -> str:
    """'sube' / 'baja' / 'no cambia' al pasar del primer al último quintil."""
    if pd.isna(low) or pd.isna(high) or abs(high - low) < 0.005:
        return "no cambia"
    return "sube" if high > low else "baja"


def _conclusions(
    comparison: pd.DataFrame,
    quintiles: dict[str, pd.DataFrame],
    diagnostic: pd.DataFrame,
) -> list[str]:
    """Conclusiones descriptivas generadas a partir de las tablas (sin cifras fijas)."""
    counts = _outcome_summary(comparison).set_index("rival")
    moving = counts.loc["moving_average_28"]
    direct = counts.loc["lightgbm_direct"]
    ma, lg = "moving_average_28", "lightgbm_direct"

    def rates(feature: str, rival: str) -> tuple[float, float]:
        return (
            _quintile_rate(quintiles, feature, rival, "Q1"),
            _quintile_rate(quintiles, feature, rival, "Q5"),
        )

    sales_q1, sales_q5 = rates("mean_sales", ma)
    zero_q1, zero_q5 = rates("zero_share", ma)
    week_q1, week_q5 = rates("weekly_strength", ma)
    week_lg_q5 = _quintile_rate(quintiles, "weekly_strength", lg, "Q5")
    sales_lg_q5 = _quintile_rate(quintiles, "mean_sales", lg, "Q5")
    diag = diagnostic.set_index(["rival", "outcome"])
    win_ma = diag.loc[(ma, "gana")]
    lose_ma = diag.loc[(ma, "pierde")]

    win_lg = diag.loc[(lg, "gana")]

    def more_or_less(value: float, reference: float, more: str, less: str, same: str) -> str:
        if pd.isna(value) or pd.isna(reference) or abs(value - reference) < 0.0005:
            return same
        return more if value > reference else less

    small_series = sales_q5 < sales_q1 and zero_q5 > zero_q1
    where_text = (
        "gana sobre todo en series de poca venta e intermitentes"
        if small_series
        else "no se concentra claramente en las series pequeñas o intermitentes"
    )
    if week_q5 < week_q1:
        weekly_text = (
            "La estacionalidad semanal **no** explica la ventaja: cuanto más fuerte es el patrón "
            "semanal, menos gana"
        )
    else:
        weekly_text = "La ventaja no baja con la fuerza del patrón semanal"
    zero_effect = win_ma.zero_beats_rival > 0.5
    if zero_effect:
        why_text = (
            "El error absoluto premia prever la mediana, que en una serie intermitente es 0; la "
            "media móvil prevé la media (> 0) y paga ese sesgo cada día sin venta. El naive "
            "estacional gana sobre todo porque copia los ceros, no por el patrón semanal."
        )
    else:
        why_text = (
            "El pronóstico 0 no explica la mayoría de sus victorias: la ventaja tiene otro origen."
        )
    direct_series = more_or_less(direct.win_rate, moving.win_rate, "más", "menos", "las mismas")
    direct_saved = more_or_less(
        direct.saved_error_share, moving.saved_error_share, "más", "menos", "lo mismo"
    )
    strong_week = more_or_less(week_lg_q5, week_q5, "más", "menos", "igual")
    big_series = more_or_less(sales_lg_q5, sales_q5, "más", "menos", "igual")
    if strong_week == "menos" and big_series == "menos":
        direct_text = (
            "el modelo directo, que también prevé una media, sufre igual o más el efecto de los "
            "ceros en las series intermitentes, pero recoge mejor que la media móvil el patrón "
            "semanal y el nivel de las series grandes"
        )
    else:
        direct_text = (
            "no hay indicios de que el modelo directo recoja mejor que la media móvil el patrón "
            "semanal de las series grandes"
        )

    return [
        f"- **Dónde gana.** Frente a la media móvil, el naive estacional {where_text}: su tasa "
        f"de victorias {_direction(sales_q1, sales_q5)} de {_percent(sales_q1)} en el Q1 de "
        f"`mean_sales` a {_percent(sales_q5)} en el Q5, y {_direction(zero_q1, zero_q5)} de "
        f"{_percent(zero_q1)} a {_percent(zero_q5)} del Q1 al Q5 de `zero_share`. {weekly_text} "
        f"({_percent(week_q1)} en el Q1 de `weekly_strength` y {_percent(week_q5)} en el Q5).",
        f"- **Por qué gana.** En las series que gana a la media móvil, el pronóstico constante 0 "
        f"también la bate en el {_percent(win_ma.zero_beats_rival)} y no es peor que el naive "
        f"estacional en el {_percent(win_ma.zero_not_worse_than_naive)}; la mediana de días que el "
        f"naive prevé 0 es {_percent(win_ma.median_naive_zero_share)} (frente a "
        f"{_percent(lose_ma.median_naive_zero_share)} en las que pierde). {why_text}",
        f"- **Cuánto pesa.** Esas series suponen el {_percent(moving.rival_error_share)} del error "
        f"de la media móvil, y lo que el naive ahorra en ellas es el "
        f"{_percent(moving.saved_error_share)} de ese error total.",
        f"- **Frente a `lightgbm_direct`.** Gana en {direct_series} series "
        f"({_percent(direct.win_rate)} frente a {_percent(moving.win_rate)}) y ahorra "
        f"{direct_saved} ({_percent(direct.saved_error_share)} del error del rival frente a "
        f"{_percent(moving.saved_error_share)}); en esas victorias el 0 bate a LightGBM en el "
        f"{_percent(win_lg.zero_beats_rival)}. En cambio, en el Q5 de `weekly_strength` gana "
        f"{strong_week} ({_percent(week_lg_q5)} frente a {_percent(week_q5)}) y en el Q5 de "
        f"`mean_sales` {big_series} ({_percent(sales_lg_q5)} frente a {_percent(sales_q5)}): "
        f"{direct_text}.",
        "- Todo el análisis es descriptivo. No se realizó bootstrap, intervalo, contraste "
        "estadístico ni selector por serie; tampoco prueba causalidad.",
    ]


def build_report(
    con: duckdb.DuckDBPyConnection,
    profile: pd.DataFrame,
    generated_on: date,
) -> str:
    """Compone el informe completo a partir de la vista `evaluated` y del perfil."""
    comparison = all_series_comparisons(con)
    enriched = _merge_profile(comparison, profile)
    counts = _outcome_summary(comparison)
    medians, median_sizes = winner_loser_medians(comparison, profile)
    group_specs = (
        ("cat_id", "Categoría", "Categoría (`cat_id`)"),
        ("dept_id", "Departamento", "Departamento (`dept_id`)"),
        ("demand_class", "Clase", "Clase de demanda (`demand_class`)"),
    )
    group_summaries = {column: _group_summary(enriched, column) for column, _, _ in group_specs}
    diagnostic = zero_diagnostic(comparison)
    quintiles = {
        feature: quintile_summary(comparison, profile, feature) for feature in PROFILE_FEATURES
    }

    profile_null = int(profile[list(PROFILE_FEATURES)].isna().any(axis=1).sum())
    parts = [
        "# Análisis del naive estacional por serie",
        "",
        "Análisis de las series en las que `seasonal_naive_7` tiene menos error absoluto que la "
        "media móvil 28 o `lightgbm_direct`. Se genera sin reentrenar desde "
        "`data/interim/backtesting/predictions.parquet`, los reales de la base y `sales_eda`; "
        "no se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan predicciones, ejecuta antes "
        f"`{RUNNER_COMMAND}`.",
        f"- Corte temporal del perfil: `sales_eda`, que termina el 2016-01-31, antes de W1. "
        f"Hay {format_count(profile_null)} series con al menos una característica NULL.",
        "",
        "Definiciones:",
        "",
        "- **Error de una serie y modelo** = Σ|real − previsión| en las cuatro ventanas, solo en "
        "días con real (D6).",
        "- El naive **gana** si su error es estrictamente menor; **empata** si es igual (con "
        f"tolerancia {TIE_TOLERANCE:g} por el redondeo de las sumas); los empates no entran en el "
        "% de victorias.",
        "- **Ganancia relativa** = (error rival − error naive) / error rival; es NaN si el rival "
        "tiene error 0.",
        "- El perfil usa los últimos 364 días de `sales_eda`, excluye `store_closed` y no usa días "
        "de backtesting: fuerza semanal, proporción de ceros, nivel y ratio de tendencia.",
        "- **Fuerza semanal** (`weekly_strength`) = ε², la varianza explicada por el día de la "
        "semana corregida por su sesgo: η² sale > 0 aunque no haya patrón (≈ 6/363 con 364 días), "
        "ε² resta ese sesgo y vale ≈ 0 sin patrón (puede ser algo negativo).",
        "",
        "## Recuento",
        "",
        "`Cuota del error` es la fracción de Σ|error del rival| que recae sobre las series donde "
        "gana el naive; `Error ahorrado`, la fracción de ese error total que el naive ahorra en "
        "ellas (Σ(error rival − error naive) en las series que gana). `% victorias` excluye "
        "empates.",
        "",
        _outcome_table(counts),
        "",
        "## Por grupo",
        "",
        "Victorias, empates y derrotas por rival. Las series sin clase histórica se muestran como "
        "`sin_clase`.",
    ]
    for column, label, title in group_specs:
        parts += ["", f"### {title}"]
        for rival in RIVALS:
            parts += [
                "",
                f"Frente a `{rival}`:",
                "",
                _group_table(group_summaries[column], label, rival),
            ]

    parts += [
        "",
        "## Por perfil",
        "",
        "Quintiles calculados sobre todas las series con valor no NULL; los límites son "
        "inclusivos. Las series sin perfil aparecen en una fila aparte.",
    ]
    for feature in PROFILE_FEATURES:
        parts += ["", f"### {PROFILE_LABELS[feature]}"]
        for rival in RIVALS:
            parts += ["", f"Frente a `{rival}`:", "", _quintile_table(quintiles[feature], rival)]

    parts += [
        "",
        "## El efecto de los ceros",
        "",
        "Comparación con el pronóstico constante 0 (error = Σ ventas reales). Si el 0 también bate "
        "al rival donde gana el naive, su ventaja viene de prever ceros en series intermitentes.",
        "",
        _zero_table(diagnostic),
        "",
        "## Ganadoras frente a perdedoras",
        "",
        "Comparación frente a `moving_average_28`. Medianas del perfil fijo; los empates se "
        "excluyen.",
        "",
        _median_table(medians, median_sizes),
        "",
        "## Top 15 por error absoluto ahorrado",
        "",
        "Series que ganan a `moving_average_28`, ordenadas por `error rival − error naive`. Los "
        "errores son sumas absolutas en las cuatro ventanas.",
        "",
        _top_series_table(comparison, profile),
        "",
        "## Conclusiones",
        "",
        *_conclusions(comparison, quintiles, diagnostic),
        "",
    ]
    return "\n".join(parts).rstrip() + "\n"


def write_report(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    generated_on: date | None = None,
) -> None:
    """Lee las fuentes en solo lectura y escribe el informe UTF-8 con saltos LF."""
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        # Fija el orden de reducción de SUM para que las cifras sean idénticas entre ejecuciones;
        # los empates no dependen de ello gracias a TIE_TOLERANCE.
        con.execute("SET threads = 1")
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
        con.register("window_origins", origins)
        con.execute("USE memory")
        con.execute("CREATE OR REPLACE TEMP VIEW sales_eda AS SELECT * FROM real.sales_eda")
        create_evaluated_view(con)
        profile = create_series_profile(con)
        report = build_report(con, profile, generated_on or date.today())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8", newline="\n")


def main(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> int:
    """Genera el informe; devuelve 1 con un mensaje claro si falta una fuente."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    missing = [str(path) for path in (predictions_path, db_path) if not path.is_file()]
    if missing:
        logging.error("Faltan fuentes (%s). Ejecuta antes el backtesting/base.", ", ".join(missing))
        return 1
    write_report(predictions_path, db_path, output_path)
    logging.info("Informe escrito en %s.", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
