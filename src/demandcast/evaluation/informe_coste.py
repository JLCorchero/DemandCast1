"""Informe Markdown del coste de negocio en € de los cinco modelos (tarea 4.2).

Uso: uv run python -m demandcast.evaluation.informe_coste

Lee `predictions.parquet` y `sales_daily` (SOLO LECTURA; `cat_id` y `sell_price` del día
predicho) y traduce el error a euros con los supuestos de `coste.py` (C1-C4). Solo días con
real (D6). No reentrena ni ajusta la previsión para minimizar el coste. Escribe
docs/resultados/coste.md, que sí se versiona.
"""

import logging
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.backtesting import (
    BACKTEST_WINDOWS,
    HORIZON_DAYS,
    resolve_window_dates,
)
from demandcast.evaluation.coste import OVERSTOCK_RATE, STOCKOUT_MARGIN, daily_cost
from demandcast.evaluation.informe_baselines import markdown_table
from demandcast.evaluation.informe_modelos import (
    DEFAULT_PREDICTIONS_PATH,
    MODEL_NAMES,
    REFERENCE_MODEL,
    register_predictions,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "resultados" / "coste.md"
REPORT_COMMAND = "uv run python -m demandcast.evaluation.informe_coste"
RUNNER_COMMAND = "uv run python -m demandcast.evaluation.ejecutar_backtesting"
DAYS_PER_YEAR = 365
# Cocientes rotura/sobra de la sensibilidad C4, iguales en todas las categorías.
SENSITIVITY_RATIOS = (1, 3, 5, 10)
BASE_SCENARIO = "Supuestos C1-C2"
CATEGORY_REASONS = {
    "FOODS": "margen bruto típico de la alimentación; la merma por caducidad es alta",
    "HOUSEHOLD": "margen bruto típico del hogar; producto no perecedero, merma baja",
    "HOBBIES": "margen bruto típico de ocio y papelería; producto no perecedero, merma baja",
}
EVALUATED_COST_QUERY = """
SELECT p.model, p.backtest_window, p.id, p.date, p.forecast,
       a.sales, a.cat_id, a.sell_price
FROM predictions AS p
JOIN window_origins AS o ON p.backtest_window = o.backtest_window
JOIN actuals AS a ON p.id = a.id AND p.date = a.date
WHERE p.date > o.origin AND p.date <= o.origin + INTERVAL 28 DAYS
"""


def format_euros(value: float) -> str:
    """Euros con 0 decimales y punto de millar: 12.345 €."""
    return f"{value:,.0f}".translate(str.maketrans(",.", ".,")) + " €"


def format_number(value: float, decimals: int = 3) -> str:
    """Número con coma decimal y punto de millar."""
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def format_percent(value: float) -> str:
    """Porcentaje con un decimal y coma decimal."""
    return f"{format_number(value, 1)} %"


MISSING_FORECASTS_QUERY = f"""
SELECT m.model, m.backtest_window, count(*) AS missing
FROM (SELECT DISTINCT model, backtest_window FROM predictions) AS m
JOIN window_origins AS o ON m.backtest_window = o.backtest_window
JOIN actuals AS a ON a.date > o.origin AND a.date <= o.origin + INTERVAL {HORIZON_DAYS} DAYS
LEFT JOIN predictions AS p
  ON p.model = m.model AND p.backtest_window = m.backtest_window
 AND p.id = a.id AND p.date = a.date
WHERE p.id IS NULL
GROUP BY ALL
ORDER BY ALL
"""


def check_forecasts_cover_actuals(con: duckdb.DuckDBPyConnection) -> None:
    """D6 estricto: todo real de la ventana debe tener previsión, por modelo y ventana."""
    missing = con.sql(MISSING_FORECASTS_QUERY).fetchall()
    if missing:
        detail = "; ".join(f"{model} {window}: {count} filas" for model, window, count in missing)
        raise ValueError(f"Hay ventas reales sin previsión (D6): {detail}.")


def load_evaluated(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Filas evaluadas (D6) con `sell_price` y `cat_id` del día predicho.

    Falla si algún real de la ventana no tiene previsión: el INNER JOIN lo descartaría
    en silencio.
    """
    check_forecasts_cover_actuals(con)
    return con.sql(EVALUATED_COST_QUERY).df()


def aggregate_costs(costs: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Suma costes y unidades por los campos `by`; `abs_error` = Σ(shortage + excess)."""
    prepared = costs.assign(abs_error=costs["shortage"] + costs["excess"])
    result = prepared.groupby(by, as_index=False)[
        ["stockout_cost", "overstock_cost", "cost", "abs_error", "sales"]
    ].sum()
    counts = prepared.groupby(by, as_index=False).size().rename(columns={"size": "n_obs"})
    return result.merge(counts, on=by)


def per_window_costs(costs: pd.DataFrame) -> pd.DataFrame:
    """Coste, rotura y sobrestock por modelo y ventana (toda la tienda)."""
    return aggregate_costs(costs, ["model", "backtest_window"])


def mean_costs(per_window: pd.DataFrame) -> pd.DataFrame:
    """Media de las ventanas por modelo, de menor a mayor coste (empates por nombre)."""
    means = per_window.groupby("model", as_index=False)[
        ["cost", "stockout_cost", "overstock_cost"]
    ].mean()
    return means.sort_values(["cost", "model"]).reset_index(drop=True)


def savings_data(per_window: pd.DataFrame, reference_model: str = REFERENCE_MODEL) -> pd.DataFrame:
    """Ahorro de cada modelo frente a la referencia: por ventana, media, %, x/n y anual."""
    cost = per_window.pivot(index="model", columns="backtest_window", values="cost")
    reference = cost.loc[reference_model]
    rows = []
    for model in cost.index:
        if model == reference_model:
            continue
        saving = reference - cost.loc[model]
        mean_saving = saving.mean()
        rows.append(
            {
                "model": model,
                **{f"saving_{window}": saving[window] for window in cost.columns},
                "mean_saving": mean_saving,
                "percent": mean_saving / reference.mean() * 100,
                "wins": int((saving > 0).sum()),
                "windows": len(cost.columns),
                "annual": mean_saving * DAYS_PER_YEAR / HORIZON_DAYS,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_saving", ascending=False, kind="stable")


def category_costs(costs: pd.DataFrame) -> pd.DataFrame:
    """Coste medio por ventana de cada modelo y categoría, con su reparto."""
    per = aggregate_costs(costs, ["model", "cat_id", "backtest_window"])
    return per.groupby(["cat_id", "model"], as_index=False)[
        ["cost", "stockout_cost", "overstock_cost"]
    ].mean()


def sensitivity(rows: pd.DataFrame) -> pd.DataFrame:
    """Coste medio por modelo en cada escenario (C1-C2 y cocientes iguales en todas)."""
    scenarios = [(BASE_SCENARIO, STOCKOUT_MARGIN, OVERSTOCK_RATE)]
    for ratio in SENSITIVITY_RATIOS:
        rates = {category: margin / ratio for category, margin in STOCKOUT_MARGIN.items()}
        scenarios.append((f"Cociente {ratio}", STOCKOUT_MARGIN, rates))
    frames = []
    for name, margin, rate in scenarios:
        costs = daily_cost(rows, margin, rate)
        means = per_window_costs(costs).groupby("model", as_index=False)["cost"].mean()
        frames.append(means.assign(scenario=name))
    return pd.concat(frames, ignore_index=True)


def ranking(scenario_costs: pd.DataFrame) -> list[str]:
    """Modelos de menor a mayor coste; a igualdad, por nombre."""
    return list(scenario_costs.sort_values(["cost", "model"])["model"])


def main_table(per_window: pd.DataFrame, means: pd.DataFrame) -> str:
    """Coste por ventana, media y reparto, un modelo por fila."""
    cost = per_window.pivot(index="model", columns="backtest_window", values="cost")
    windows = list(cost.columns)
    headers = [
        "Modelo",
        *(f"Coste {window}" for window in windows),
        "Coste medio",
        "Rotura (media)",
        "Sobrestock (media)",
    ]
    rows = [
        [
            row.model,
            *(format_euros(cost.loc[row.model, window]) for window in windows),
            format_euros(row.cost),
            format_euros(row.stockout_cost),
            format_euros(row.overstock_cost),
        ]
        for row in means.itertuples()
    ]
    return markdown_table(headers, rows)


def savings_table(data: pd.DataFrame, windows: list[str]) -> str:
    """Tabla de ahorro frente a la referencia."""
    headers = [
        "Modelo",
        *(f"Ahorro {window}" for window in windows),
        "Ahorro medio",
        "Ahorro medio (%)",
        "Ahorra (x/4)",
        "Anualizado",
    ]
    rows = [
        [
            row["model"],
            *(format_euros(row[f"saving_{window}"]) for window in windows),
            format_euros(row["mean_saving"]),
            format_percent(row["percent"]),
            f"{row['wins']}/{row['windows']}",
            format_euros(row["annual"]),
        ]
        for _, row in data.iterrows()
    ]
    return markdown_table(headers, rows)


def category_table(data: pd.DataFrame, order: list[str]) -> str:
    """Coste medio y reparto por categoría y modelo."""
    rows = []
    for category in sorted(data["cat_id"].unique()):
        subset = data[data["cat_id"] == category].set_index("model")
        for model in order:
            row = subset.loc[model]
            rows.append(
                [
                    category,
                    model,
                    format_euros(row["cost"]),
                    format_euros(row["stockout_cost"]),
                    format_euros(row["overstock_cost"]),
                ]
            )
    return markdown_table(
        ["Categoría", "Modelo", "Coste medio", "Rotura (media)", "Sobrestock (media)"], rows
    )


def sensitivity_table(data: pd.DataFrame) -> tuple[str, bool]:
    """Tabla de sensibilidad y si el ganador cambia en algún escenario."""
    scenarios = list(dict.fromkeys(data["scenario"]))
    winners = {name: ranking(data[data["scenario"] == name])[0] for name in scenarios}
    base_winner = winners[BASE_SCENARIO]
    models = [model for model in MODEL_NAMES if model in set(data["model"])]
    rows = []
    for name in scenarios:
        subset = data[data["scenario"] == name].set_index("model")
        order = ranking(data[data["scenario"] == name])
        rows.append(
            [
                name,
                *(format_euros(subset.loc[model, "cost"]) for model in models),
                " < ".join(order),
                winners[name],
                "sí" if winners[name] != base_winner else "no",
            ]
        )
    headers = ["Escenario", *models, "Ranking (menor a mayor coste)", "Ganador", "Cambia"]
    return markdown_table(headers, rows), any(w != base_winner for w in winners.values())


def conclusions(
    means: pd.DataFrame, savings: pd.DataFrame, sens: pd.DataFrame, changes: bool
) -> list[str]:
    """Conclusiones generadas a partir de las cifras."""
    best = means.iloc[0]
    reference = means.set_index("model").loc[REFERENCE_MODEL]
    lines = []
    if best["model"] == REFERENCE_MODEL:
        lines.append(
            f"- El modelo de menor coste es `{REFERENCE_MODEL}`, con {format_euros(best['cost'])} "
            "por ventana de 28 días."
        )
    else:
        row = savings.set_index("model").loc[best["model"]]
        lines.append(
            f"- El modelo de menor coste es `{best['model']}`, con {format_euros(best['cost'])} "
            f"por ventana de 28 días: ahorra {format_euros(row['mean_saving'])} "
            f"({format_percent(row['percent'])}) frente a `{REFERENCE_MODEL}` "
            f"({format_euros(reference['cost'])}); ahorra en {int(row['wins'])} de "
            f"{int(row['windows'])} ventanas y, como extrapolación simple, "
            f"{format_euros(row['annual'])} al año."
        )
    total = best["stockout_cost"] + best["overstock_cost"]
    if total > 0:
        stockout_share = best["stockout_cost"] / total * 100
        dominant = "la rotura" if stockout_share >= 50 else "el sobrestock"
        lines.append(
            f"- En `{best['model']}` domina {dominant}: la rotura es el "
            f"{format_percent(stockout_share)} del coste y el sobrestock el "
            f"{format_percent(100 - stockout_share)}."
        )
    else:
        lines.append(f"- `{best['model']}` no tiene coste (previsión exacta).")
    winners = {
        name: ranking(sens[sens["scenario"] == name])[0] for name in dict.fromkeys(sens["scenario"])
    }
    if changes:
        changed = [
            f"{name} (`{winner}`)" for name, winner in winners.items() if winner != best["model"]
        ]
        lines.append(
            f"- La sensibilidad C4 **cambia el ganador** en: {', '.join(changed)}. "
            "La conclusión depende de los supuestos de coste."
        )
    else:
        ratios = ", ".join(str(ratio) for ratio in SENSITIVITY_RATIOS)
        lines.append(
            f"- El ganador (`{best['model']}`) **no cambia** en ningún escenario de la "
            f"sensibilidad C4 (cocientes {ratios}): la conclusión es robusta a esos supuestos."
        )
    lines.append(
        "- Observación prudente: con un cociente rotura/sobra mayor que 1, la previsión que "
        "minimiza el coste esperado no es la media sino un cuantil alto de la demanda, y todas "
        "las previsiones de este proyecto son de media. Esto se retomará con los cuantiles."
    )
    return lines


def build_report(rows: pd.DataFrame, generated_on: date) -> str:
    """Compone el informe desde filas [model, backtest_window, id, date, forecast, sales,
    cat_id, sell_price] ya restringidas a días con real."""
    costs = daily_cost(rows)
    per_window = per_window_costs(costs)
    means = mean_costs(per_window)
    windows = sorted(per_window["backtest_window"].unique())
    savings = savings_data(per_window)
    sens = sensitivity(rows)
    sens_text, changes = sensitivity_table(sens)
    assumption_rows = [
        [
            category,
            format_percent(STOCKOUT_MARGIN[category] * 100),
            format_percent(OVERSTOCK_RATE[category] * 100),
            format_number(STOCKOUT_MARGIN[category] / OVERSTOCK_RATE[category], 1),
            CATEGORY_REASONS[category],
        ]
        for category in STOCKOUT_MARGIN
    ]
    parts = [
        "# Coste de negocio de las previsiones",
        "",
        "Traducción a euros del error de los cinco modelos en las cuatro ventanas de 28 días "
        "(tienda CA_1, categorías FOODS, HOUSEHOLD y HOBBIES). Se genera a partir de "
        "`predictions.parquet` y `sales_daily` en solo lectura; no reentrena modelos. "
        "No se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan resultados, ejecuta antes "
        f"`{RUNNER_COMMAND}`.",
        "",
        "**Los costes son supuestos aprobados para el proyecto (C1-C4), no datos de Walmart.**",
        "",
        "Fórmula (C3, por día y serie, sin compensar errores entre días):",
        "",
        "`coste = c_rotura × max(real − previsión, 0) + c_sobra × max(previsión − real, 0)`",
        "",
        "con `c_rotura` = margen bruto × `sell_price` del día y `c_sobra` = tasa de merma y "
        "almacenaje × `sell_price` del día. Precio y categoría son los del día predicho. "
        "Solo entran los días con venta real (D6).",
        "",
        markdown_table(
            ["Categoría", "Margen de rotura (C1)", "Tasa de sobrestock (C2)", "Cociente", "Motivo"],
            assumption_rows,
        ),
        "",
        "## Tabla principal",
        "",
        "Coste total por ventana (28 días, toda la tienda) y media de las cuatro ventanas "
        "(cifra principal, como D4), con su reparto en rotura y sobrestock. De menor a mayor "
        "coste medio.",
        "",
        main_table(per_window, means),
        "",
        f"## Ahorro frente a `{REFERENCE_MODEL}`",
        "",
        "Ahorro = coste de la media móvil − coste del modelo (positivo = ahorra). El porcentaje "
        "es sobre el coste medio de la media móvil. `Anualizado` = ahorro medio por ventana × "
        f"{DAYS_PER_YEAR}/{HORIZON_DAYS}: es una extrapolación simple.",
        "",
        savings_table(savings, windows),
        "",
        "## Por categoría",
        "",
        "Coste medio por ventana de cada modelo y su reparto.",
        "",
        category_table(category_costs(costs), list(means["model"])),
        "",
        "## Sensibilidad al cociente rotura/sobra (C4)",
        "",
        "Se mantiene el margen de rotura de cada categoría (C1) y la tasa de sobrestock pasa a "
        "ser margen / cociente, con el mismo cociente en todas las categorías. Coste medio por "
        "ventana.",
        "",
        sens_text,
        "",
        "## Conclusiones",
        "",
        *conclusions(means, savings, sens, changes),
        "",
    ]
    return "\n".join(parts).rstrip() + "\n"


def write_report(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    generated_on: date | None = None,
) -> None:
    """Genera el informe desde los archivos existentes, sin modificar la base."""
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        register_predictions(con, predictions_path)
        target = db_path.as_posix().replace("'", "''")
        con.execute(f"ATTACH '{target}' AS real (READ_ONLY)")
        con.execute(
            "CREATE OR REPLACE VIEW actuals AS "
            "SELECT id, date, sales, cat_id, sell_price FROM real.sales_daily"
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
        rows = load_evaluated(con)
    report = build_report(rows, generated_on or date.today())
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8", newline="\n")


def main(
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
) -> int:
    """Genera el informe; código de salida 1 si faltan las predicciones."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not predictions_path.is_file():
        logging.error(
            "Faltan resultados (%s). Ejecuta antes python -m "
            "demandcast.evaluation.ejecutar_backtesting.",
            predictions_path,
        )
        return 1
    write_report(predictions_path, db_path, output_path)
    logging.info("Informe escrito en %s.", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
