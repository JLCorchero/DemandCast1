"""Análisis por serie de dónde gana el naive estacional 7 (tarea 4.1).

Uso: uv run python -m demandcast.evaluation.analisis_naive_estacional

No reejecuta modelos: usa las predicciones ya guardadas y agrega sus errores con los reales.
El perfil histórico se calcula solo con sales_eda, anterior a la primera ventana, y sin días de
la tienda cerrada. Escribe docs/resultados/naive_estacional.md, que sí se versiona.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.informe_comun import (
    BACKTESTING_RUNNER,
    DIRECT_MODEL,
    PREDICTIONS_PATH,
    REFERENCE_MODEL,
    SEASONAL_MODEL,
    command,
    evaluation_connection,
    format_count,
    format_number,
    format_share,
    markdown_table,
    report_path,
    run_report_main,
    write_markdown,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_REPORT_PATH = report_path("naive_estacional")
REPORT_COMMAND = command("analisis_naive_estacional")
PROFILE_SQL_PATH = PROJECT_ROOT / "sql" / "22_perfil_series.sql"
CLASS_SQL_PATH = PROJECT_ROOT / "sql" / "20_clase_por_serie.sql"
NAIVE_MODEL = SEASONAL_MODEL
RIVALS = (REFERENCE_MODEL, DIRECT_MODEL)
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
        WHERE model IN ('{NAIVE_MODEL}', '{REFERENCE_MODEL}')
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
    moving = _merge_profile(comparison[comparison["rival"].eq(REFERENCE_MODEL)], profile)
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
                format_share(row.win_rate),
                format_count(row.wins_all_windows),
                format_share(row.rival_error_share),
                format_share(row.saved_error_share),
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
                format_share(row.win_rate),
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
                f"[{format_number(row.low)}, {format_number(row.high)}]"
                if row.quintile != "Sin perfil"
                else "n/d",
                format_count(row.n_series),
                f"{format_count(row.wins)} / {format_count(row.ties)} / {format_count(row.losses)}",
                format_share(row.win_rate),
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
                format_share(row.zero_beats_rival),
                format_share(row.zero_not_worse_than_naive),
                format_share(row.median_naive_zero_share),
                format_share(row.mostly_zero),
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
                *(format_number(getattr(row, feature)) for feature in PROFILE_FEATURES),
            ]
            for row in combined.itertuples()
        ],
    )


def _top_series_table(comparison: pd.DataFrame, profile: pd.DataFrame) -> str:
    moving = _merge_profile(comparison[comparison["rival"].eq(REFERENCE_MODEL)], profile)
    direct = comparison[comparison["rival"].eq(DIRECT_MODEL)][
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
                format_number(row.mean_sales),
                format_number(row.zero_share),
                format_number(row.weekly_strength),
                format_number(row.trend_ratio),
                format_number(row.naive_error, 1),
                format_number(row.rival_error, 1),
                format_number(row.direct_error, 1),
                format_number(row.error_saved, 1),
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
    moving = counts.loc[REFERENCE_MODEL]
    direct = counts.loc[DIRECT_MODEL]
    ma, lg = REFERENCE_MODEL, DIRECT_MODEL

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
        f"de victorias {_direction(sales_q1, sales_q5)} de {format_share(sales_q1)} en el Q1 de "
        f"`mean_sales` a {format_share(sales_q5)} en el Q5, y {_direction(zero_q1, zero_q5)} de "
        f"{format_share(zero_q1)} a {format_share(zero_q5)} del Q1 al Q5 de `zero_share`. "
        f"{weekly_text} ({format_share(week_q1)} en el Q1 de `weekly_strength` y "
        f"{format_share(week_q5)} en el Q5).",
        f"- **Por qué gana.** En las series que gana a la media móvil, el pronóstico constante 0 "
        f"también la bate en el {format_share(win_ma.zero_beats_rival)} y no es peor que el naive "
        f"estacional en el {format_share(win_ma.zero_not_worse_than_naive)}; la mediana de días "
        f"que el naive prevé 0 es {format_share(win_ma.median_naive_zero_share)} (frente a "
        f"{format_share(lose_ma.median_naive_zero_share)} en las que pierde). {why_text}",
        f"- **Cuánto pesa.** Esas series suponen el {format_share(moving.rival_error_share)} del "
        f"error de la media móvil, y lo que el naive ahorra en ellas es el "
        f"{format_share(moving.saved_error_share)} de ese error total.",
        f"- **Frente a `{DIRECT_MODEL}`.** Gana en {direct_series} series "
        f"({format_share(direct.win_rate)} frente a {format_share(moving.win_rate)}) y ahorra "
        f"{direct_saved} ({format_share(direct.saved_error_share)} del error del rival frente a "
        f"{format_share(moving.saved_error_share)}); en esas victorias el 0 bate a LightGBM en el "
        f"{format_share(win_lg.zero_beats_rival)}. En cambio, en el Q5 de `weekly_strength` "
        f"gana "
        f"{strong_week} ({format_share(week_lg_q5)} frente a {format_share(week_q5)}) y en el "
        f"Q5 de `mean_sales` {big_series} ({format_share(sales_lg_q5)} frente a "
        f"{format_share(sales_q5)}): "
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
        f"Análisis de las series en las que `{NAIVE_MODEL}` tiene menos error absoluto que la "
        f"media móvil 28 o `{DIRECT_MODEL}`. Se genera sin reentrenar desde "
        "`data/interim/backtesting/predictions.parquet`, los reales de la base y `sales_eda`; "
        "no se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan predicciones, ejecuta antes "
        f"`{BACKTESTING_RUNNER}`.",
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
        f"Comparación frente a `{REFERENCE_MODEL}`. Medianas del perfil fijo; los empates se "
        "excluyen.",
        "",
        _median_table(medians, median_sizes),
        "",
        "## Top 15 por error absoluto ahorrado",
        "",
        f"Series que ganan a `{REFERENCE_MODEL}`, ordenadas por `error rival − error naive`. Los "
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
    predictions_path: Path = PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    generated_on: date | None = None,
) -> None:
    """Lee las fuentes en solo lectura y escribe el informe UTF-8 con saltos LF."""
    # Un solo hilo fija el orden de reducción de SUM para que las cifras sean idénticas entre
    # ejecuciones; los empates no dependen de ello gracias a TIE_TOLERANCE.
    with evaluation_connection(predictions_path, db_path, single_thread=True, with_eda=True) as con:
        profile = create_series_profile(con)
        report = build_report(con, profile, generated_on or date.today())
    write_markdown(output_path, report)


def main(
    predictions_path: Path = PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> int:
    """Genera el informe; devuelve 1 con un mensaje claro si falta una fuente."""
    return run_report_main(
        [predictions_path, db_path],
        BACKTESTING_RUNNER,
        output_path,
        lambda: write_report(predictions_path, db_path, output_path),
    )


if __name__ == "__main__":
    raise SystemExit(main())
