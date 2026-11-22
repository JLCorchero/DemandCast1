"""Informe Markdown de intervalos de predicción y pedido por cuantil (tarea 4.3).

Uso: uv run python -m demandcast.evaluation.informe_intervalos

Lee `quantile_predictions.parquet` (cuantiles brutos W0-W4), `predictions.parquet` (media móvil 28
y `lightgbm_direct`) y `sales_daily` en SOLO LECTURA. No entrena nada: aplica el posproceso y la
calibración CQR de `intervalos.py` y calcula cobertura, ancho, pinball y coste en €. Escribe
docs/resultados/intervalos.md, que sí se versiona.
"""

import logging
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from demandcast.evaluation.backtesting import (
    HORIZON_DAYS,
    resolve_window_dates,
)
from demandcast.evaluation.coste import OVERSTOCK_RATE, STOCKOUT_MARGIN, daily_cost
from demandcast.evaluation.ejecutar_backtesting import DEFAULT_OUT_DIR, load_demand_classes
from demandcast.evaluation.ejecutar_cuantiles import QUANTILE_PREDICTIONS_FILE
from demandcast.evaluation.informe_baselines import markdown_table
from demandcast.evaluation.informe_coste import (
    category_costs,
    category_table,
    format_euros,
    format_number,
    format_percent,
    main_table,
    mean_costs,
    per_window_costs,
    savings_data,
    savings_table,
)
from demandcast.evaluation.intervalos import (
    INTERVAL_LEVELS,
    WINDOWS_WITH_CALIBRATION,
    Evaluation,
    all_quantiles,
    build_evaluation,
    interval_metrics,
    order_quantiles,
    pinball_by_quantile,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

DEFAULT_QUANTILE_PATH = DEFAULT_OUT_DIR / QUANTILE_PREDICTIONS_FILE
DEFAULT_PREDICTIONS_PATH = DEFAULT_OUT_DIR / "predictions.parquet"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "docs" / "resultados" / "intervalos.md"
REPORT_COMMAND = "uv run python -m demandcast.evaluation.informe_intervalos"
RUNNER_COMMAND = "uv run python -m demandcast.evaluation.ejecutar_cuantiles"
MODEL = "lightgbm_quantile"
BASELINE = "empirical_quantile"
MEAN_MODEL = "moving_average_28"
DIRECT_MODEL = "lightgbm_direct"
# Nombres de los pedidos en las tablas de coste (los dos últimos son referencia).
ORDER_NAMES = {
    "moving_average_28": "moving_average_28 (media)",
    "lightgbm_direct": "lightgbm_direct (media)",
    "quantile_raw": "lightgbm_quantile pedido",
    "quantile_cal": "lightgbm_quantile pedido + CQR",
    "empirical_cal": "empirical_quantile pedido + CQR",
    "quantile_raw_cont": "lightgbm_quantile pedido (sin redondear)",
    "quantile_cal_cont": "lightgbm_quantile pedido + CQR (sin redondear)",
}
MEAN_ORDER = ORDER_NAMES["moving_average_28"]
DIRECT_ORDER = ORDER_NAMES["lightgbm_direct"]
WEEK_LABELS = {1: "h 1-7", 2: "h 8-14", 3: "h 15-21", 4: "h 22-28"}
# Margen de tolerancia para decir que la cobertura "se queda corta" o "se pasa".
COVERAGE_TOLERANCE = 0.01


def _percent(value: float) -> str:
    return format_percent(value * 100)


def _mean_by(frame: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Media de las métricas por ventana, agrupando por los campos `by`."""
    columns = [
        "coverage_raw",
        "width_raw",
        "coverage_cal",
        "width_cal",
        "coverage_op",
        "width_op",
    ]
    return frame.groupby(by, as_index=False, sort=True)[columns].mean()


def coverage_summary(evaluations: Mapping[str, Evaluation]) -> pd.DataFrame:
    """Cobertura y ancho por modelo, nivel y ventana (la ventana 'Media' es la media D4)."""
    records = []
    for model, evaluation in evaluations.items():
        for level in INTERVAL_LEVELS:
            per_window = interval_metrics(evaluation.rows, level, ["backtest_window"])
            for row in per_window.itertuples():
                records.append(
                    {"model": model, "level": level, "window": row.backtest_window, **row._asdict()}
                )
            mean = _mean_by(per_window.assign(all=1), ["all"]).iloc[0]
            records.append({"model": model, "level": level, "window": "Media", **mean.to_dict()})
    return pd.DataFrame(records)


def coverage_table(summary: pd.DataFrame, only_mean: bool) -> str:
    """Tabla de cobertura y ancho (solo la media, o todas las ventanas)."""
    subset = summary[summary["window"] == "Media"] if only_mean else summary
    headers = ["Modelo", "Nivel"]
    if not only_mean:
        headers.append("Ventana")
    headers += ["Cobertura sin CQR", "Cobertura con CQR", "Ancho sin CQR", "Ancho con CQR"]
    rows = []
    for row in subset.itertuples():
        cells = [row.model, _percent(row.level)]
        if not only_mean:
            cells.append(row.window)
        cells += [
            _percent(row.coverage_raw),
            _percent(row.coverage_cal),
            format_number(row.width_raw, 3),
            format_number(row.width_cal, 3),
        ]
        rows.append(cells)
    return markdown_table(headers, rows)


def operational_table(summary: pd.DataFrame) -> str:
    """Cobertura y ancho de los intervalos enteros operativos (floor/ceil del calibrado)."""
    subset = summary[summary["window"] == "Media"]
    rows = [
        [
            row.model,
            _percent(row.level),
            _percent(row.coverage_cal),
            _percent(row.coverage_op),
            format_number(row.width_cal, 3),
            format_number(row.width_op, 3),
        ]
        for row in subset.itertuples()
    ]
    return markdown_table(
        [
            "Modelo",
            "Nivel",
            "Cobertura continua (con CQR)",
            "Cobertura operativa (entera)",
            "Ancho continuo (con CQR)",
            "Ancho operativo (entero)",
        ],
        rows,
    )


def rounding_table(evaluations: Mapping[str, Evaluation]) -> str:
    """Coste C3 en W0 de cada regla de redondeo del pedido y la regla elegida por modelo."""
    rows = []
    for model, evaluation in evaluations.items():
        costs = evaluation.rounding_costs.set_index("rule")["cost"]
        rows.append(
            [
                model,
                format_euros(costs["ceil"]),
                format_euros(costs["nearest"]),
                f"`{evaluation.rounding_rule}`",
            ]
        )
    return markdown_table(
        ["Modelo", "Coste W0 con `ceil`", "Coste W0 con redondeo al más cercano", "Regla elegida"],
        rows,
    )


def group_coverage_table(
    rows: pd.DataFrame, group_column: str, label: str, order: list[str] | None = None
) -> str:
    """Cobertura y ancho (media de ventanas) por grupo y nivel, sin y con CQR."""
    records = []
    for level in INTERVAL_LEVELS:
        per_window = interval_metrics(rows, level, ["backtest_window", group_column])
        means = _mean_by(per_window, [group_column]).assign(level=level)
        records.append(means)
    table = pd.concat(records, ignore_index=True)
    groups = order or sorted(table[group_column].unique())
    lines = []
    for group in groups:
        for level in INTERVAL_LEVELS:
            match = table[(table[group_column] == group) & (table["level"] == level)]
            if match.empty:
                continue
            row = match.iloc[0]
            lines.append(
                [
                    str(group),
                    _percent(level),
                    _percent(row["coverage_raw"]),
                    _percent(row["coverage_cal"]),
                    format_number(row["width_raw"], 3),
                    format_number(row["width_cal"], 3),
                ]
            )
    return markdown_table(
        [
            label,
            "Nivel",
            "Cobertura sin CQR",
            "Cobertura con CQR",
            "Ancho sin CQR",
            "Ancho con CQR",
        ],
        lines,
    )


def add_horizon_week(rows: pd.DataFrame, origins: Mapping[str, pd.Timestamp]) -> pd.DataFrame:
    """Semana del horizonte (1..4) = ⌈(día − origen)/7⌉."""
    days = (rows["date"] - rows["backtest_window"].map(origins)).dt.days
    return rows.assign(week=np.ceil(days / 7).astype(int).map(WEEK_LABELS))


def pinball_table(
    model_pinball: pd.DataFrame, baseline_pinball: pd.DataFrame
) -> tuple[str, pd.DataFrame]:
    """Pinball medio por cuantil: modelo frente a baseline y mejora relativa."""
    model = model_pinball.groupby("quantile")["pinball"].mean()
    baseline = baseline_pinball.groupby("quantile")["pinball"].mean()
    table = pd.DataFrame({"model": model, "baseline": baseline})
    table["improvement"] = (table["baseline"] - table["model"]) / table["baseline"] * 100
    rows = [
        [
            format_number(quantile, 4),
            format_number(row.model, 4),
            format_number(row.baseline, 4),
            format_percent(row.improvement),
        ]
        for quantile, row in table.iterrows()
    ]
    text = markdown_table(
        ["Cuantil", f"{MODEL}", f"{BASELINE}", "Mejora"],
        rows,
    )
    return text, table


def format_offset(value: float) -> str:
    """Q̂: 0, notación científica si es minúsculo (< 0,0005) y 3 decimales en el resto."""
    if value == 0:
        return "0"
    if abs(value) < 0.0005:
        return f"{value:.1e}".replace(".", ",")
    return format_number(value, 3)


def zero_mass_text(model_rows: pd.DataFrame, summary: pd.DataFrame) -> str:
    """Explica la sobrecobertura del intervalo del 80 % por la masa en 0, con las cifras."""
    row = summary[
        (summary["model"] == MODEL) & (summary["level"] == 0.80) & (summary["window"] == "Media")
    ].iloc[0]
    zeros = float((model_rows["sales"] == 0).mean())
    return (
        f"Masa en 0: el {_percent(zeros)} de los reales evaluados son 0. Si P(y = 0) > 0,10, el "
        "cuantil 0,10 es 0 y todos los ceros caen dentro del intervalo (lo = 0), por lo que el "
        f"intervalo del 80 % cubre {_percent(row['coverage_cal'])}, por encima del nominal, y CQR "
        "no puede estrecharlo sin dejar fuera ceros (Q̂ ≈ 0). La sobrecobertura no es un fallo de "
        "calibración sino de la discretización de una demanda con mucha masa en 0; cuanto menos "
        "ceros tiene una clase, más se acerca al nominal:"
    )


def zero_mass_table(model_rows: pd.DataFrame) -> str:
    """Masa en 0 y cobertura del 80 % con CQR por clase de demanda (media de ventanas)."""
    level = 0.80
    coverage_by_class = interval_metrics(model_rows, level, ["backtest_window", "demand_class"])
    coverage_mean = coverage_by_class.groupby("demand_class")["coverage_cal"].mean()
    zero_share = (
        model_rows.assign(zero=model_rows["sales"] == 0)
        .groupby(["backtest_window", "demand_class"])["zero"]
        .mean()
        .groupby("demand_class")
        .mean()
    )
    rows = [
        [name, _percent(zero_share[name]), _percent(coverage_mean[name])]
        for name in sorted(coverage_mean.index)
    ]
    return markdown_table(["Clase", "Reales = 0", "Cobertura del 80 % (con CQR)"], rows)


def offsets_table(evaluations: Mapping[str, Evaluation]) -> str:
    """Q̂ de cada modelo, ventana, nivel o cuantil y categoría."""
    rows = []
    for model, evaluation in evaluations.items():
        for row in evaluation.offsets.itertuples():
            what = (
                f"intervalo {_percent(row.param)}"
                if row.kind == "interval"
                else f"pedido τ = {format_number(row.param, 3)}"
            )
            rows.append(
                [
                    model,
                    row.backtest_window,
                    what,
                    row.cat_id,
                    format_offset(row.q_hat),
                    f"{row.n_cal:,}".replace(",", "."),
                ]
            )
    return markdown_table(
        ["Modelo", "Ventana", "Calibración", "Categoría", "Q̂", "n calibración"], rows
    )


def corrections_table(evaluations: Mapping[str, Evaluation]) -> str:
    """Intervalos con lo > hi corregidos y cruces de cuantiles antes de reordenar."""
    rows = []
    for model, evaluation in evaluations.items():
        crossings = evaluation.crossings.set_index("backtest_window")
        for window in evaluation.rows["backtest_window"].unique():
            inverted = evaluation.corrections[evaluation.corrections["backtest_window"] == window]
            counts = {round(r.level * 100): int(r.n_inverted) for r in inverted.itertuples()}
            rows.append(
                [
                    model,
                    window,
                    str(counts[80]),
                    str(counts[95]),
                    f"{int(crossings.loc[window, 'n_crossings']):,}".replace(",", "."),
                    f"{int(crossings.loc[window, 'n_rows']):,}".replace(",", "."),
                ]
            )
    return markdown_table(
        [
            "Modelo",
            "Ventana",
            "lo > hi corregidos (80 %)",
            "lo > hi corregidos (95 %)",
            "Filas con cuantiles cruzados (antes de reordenar)",
            "Filas previstas",
        ],
        rows,
    )


def order_cost_rows(
    evaluations: Mapping[str, Evaluation], mean_forecasts: pd.DataFrame
) -> pd.DataFrame:
    """Filas de coste (con `model`, `forecast` y `sell_price`) de los cinco pedidos."""
    quantile_rows = evaluations[MODEL].rows
    base = quantile_rows[["backtest_window", "id", "date", "cat_id", "sales", "sell_price"]]
    frames = [
        base.assign(model=ORDER_NAMES["quantile_raw"], forecast=quantile_rows["order_raw"]),
        base.assign(model=ORDER_NAMES["quantile_cal"], forecast=quantile_rows["order_cal"]),
        base.assign(model=ORDER_NAMES["quantile_raw_cont"], forecast=quantile_rows["order_q"]),
        base.assign(
            model=ORDER_NAMES["quantile_cal_cont"], forecast=quantile_rows["order_cal_cont"]
        ),
    ]
    baseline_rows = evaluations[BASELINE].rows
    frames.append(
        baseline_rows[["backtest_window", "id", "date", "cat_id", "sales", "sell_price"]].assign(
            model=ORDER_NAMES["empirical_cal"], forecast=baseline_rows["order_cal"]
        )
    )
    for model in (MEAN_MODEL, DIRECT_MODEL):
        forecasts = mean_forecasts[mean_forecasts["model"] == model][
            ["backtest_window", "id", "date", "forecast"]
        ]
        merged = base.merge(forecasts, on=["backtest_window", "id", "date"], how="left")
        if merged["forecast"].isna().any():
            raise ValueError(
                f"{int(merged['forecast'].isna().sum())} reales sin previsión de {model} (D6)."
            )
        frames.append(merged.assign(model=ORDER_NAMES[model]))
    return pd.concat(frames, ignore_index=True)


def _saving_text(data: pd.DataFrame, model: str) -> dict[str, float]:
    return data.set_index("model").loc[model].to_dict()


def conclusions(
    summary: pd.DataFrame,
    pinball: pd.DataFrame,
    means: pd.DataFrame,
    savings_mean: pd.DataFrame,
    savings_direct: pd.DataFrame,
    zero_share: float | None = None,
) -> list[str]:
    """Conclusiones generadas a partir de las cifras."""
    lines = []
    for level in INTERVAL_LEVELS:
        row = summary[
            (summary["model"] == MODEL)
            & (summary["level"] == level)
            & (summary["window"] == "Media")
        ].iloc[0]
        raw, cal = row["coverage_raw"], row["coverage_cal"]
        if raw < level - COVERAGE_TOLERANCE:
            verdict = "se queda corta"
        elif raw > level + COVERAGE_TOLERANCE:
            verdict = "se pasa"
        else:
            verdict = "queda cerca del nivel nominal"
        width_change = (row["width_cal"] - row["width_raw"]) / row["width_raw"] * 100
        if abs(cal - raw) < 0.0005 and abs(width_change) < 0.05:
            effect = (
                f"con CQR no cambia (cobertura {_percent(cal)} y ancho "
                f"{format_number(row['width_cal'], 3)}): los Q̂ no desplazan los límites"
            )
        else:
            effect = (
                f"con CQR pasa a {_percent(cal)} ({_percent(abs(cal - level))} de distancia al "
                f"nominal frente a {_percent(abs(raw - level))}), "
                + (
                    f"sin cambio apreciable de ancho ({format_number(row['width_cal'], 3)})"
                    if abs(width_change) < 0.05
                    else f"con un ancho que {'crece' if width_change >= 0 else 'baja'} un "
                    f"{format_percent(abs(width_change))} "
                    f"({format_number(row['width_raw'], 3)} → "
                    f"{format_number(row['width_cal'], 3)})"
                )
            )
        lines.append(
            f"- Intervalo continuo del {_percent(level)}: sin calibrar la cobertura es "
            f"{_percent(raw)} y {verdict}; {effect}. El intervalo entero operativo cubre "
            f"{_percent(row['coverage_op'])} con un ancho de {format_number(row['width_op'], 3)}: "
            "se pasa del nominal porque con demanda discreta y muchos ceros el floor/ceil "
            "añade cobertura."
        )
    if zero_share is not None:
        lines.append(
            f"- Masa en 0: el {_percent(zero_share)} de los reales son 0, así que el límite "
            "inferior del intervalo del 80 % es 0 en esas series y todos los ceros quedan "
            "dentro: la sobrecobertura de los intervalos viene de la discretización de una "
            "demanda con mucha masa en 0 (más marcada en las clases con más ceros), no de "
            "una mala calibración."
        )
    wins = int((pinball["improvement"] > 0).sum())
    mean_improvement = pinball["improvement"].mean()
    lines.append(
        f"- Pinball: `{MODEL}` mejora al baseline empírico en {wins} de {len(pinball)} cuantiles "
        f"(mejora media {format_percent(mean_improvement)}): "
        + (
            "el modelo aporta información más allá del cuantil histórico de cada serie."
            if wins == len(pinball)
            else "no bate al baseline empírico en todos los cuantiles."
        )
    )
    best = means.iloc[0]
    by_name = means.set_index("model")["cost"]
    lines.append(
        f"- Pedido en €: el de menor coste medio es `{best['model']}` con "
        f"{format_euros(best['cost'])} por ventana."
    )
    for label, order in (("sin calibrar", "quantile_raw"), ("con CQR", "quantile_cal")):
        name = ORDER_NAMES[order]
        direct = _saving_text(savings_direct, name)
        reference = _saving_text(savings_mean, name)
        for what, row in (("`lightgbm_direct`", direct), ("`moving_average_28`", reference)):
            sign = "ahorra" if row["mean_saving"] > 0 else "cuesta de más"
            lines.append(
                f"- Pedir el cuantil de cada categoría {label} {sign} "
                f"{format_euros(abs(row['mean_saving']))} por ventana "
                f"({format_percent(abs(row['percent']))}) frente a {what}; ahorra en "
                f"{int(row['wins'])} de {int(row['windows'])} ventanas."
            )
    lines.append(
        "- Referencia sin redondear del pedido: "
        f"{format_euros(by_name[ORDER_NAMES['quantile_raw_cont']])} sin calibrar y "
        f"{format_euros(by_name[ORDER_NAMES['quantile_cal_cont']])} con CQR, frente a "
        f"{format_euros(by_name[ORDER_NAMES['quantile_raw']])} y "
        f"{format_euros(by_name[ORDER_NAMES['quantile_cal']])} con la regla de redondeo elegida "
        "en W0."
    )
    return lines


def build_report(
    raw: pd.DataFrame,
    actuals: pd.DataFrame,
    mean_forecasts: pd.DataFrame,
    origins: Mapping[str, pd.Timestamp],
    classes: pd.Series,
    generated_on: date,
) -> str:
    """Compone el informe.

    `raw`: [model, backtest_window, id, date, quantile, value] de los dos modelos cuantílicos con
    todas las ventanas de `origins` (la primera solo calibra). `actuals`: [backtest_window, id,
    date, sales, cat_id, sell_price] de esas ventanas. `mean_forecasts`: [model, backtest_window,
    id, date, forecast] de la media móvil y `lightgbm_direct`. `classes`: id → clase ADI/CV².
    """
    evaluations = {
        model: build_evaluation(raw[raw["model"] == model].drop(columns="model"), actuals, origins)
        for model in (MODEL, BASELINE)
    }
    quantiles = all_quantiles()
    taus = order_quantiles()
    summary = coverage_summary(evaluations)
    pinball = {
        model: pinball_by_quantile(evaluation.rows, quantiles)
        for model, evaluation in evaluations.items()
    }
    pinball_text, pinball_data = pinball_table(pinball[MODEL], pinball[BASELINE])

    costs = daily_cost(order_cost_rows(evaluations, mean_forecasts))
    per_window = per_window_costs(costs)
    means = mean_costs(per_window)
    windows = sorted(per_window["backtest_window"].unique())
    savings_mean = savings_data(per_window, MEAN_ORDER)
    savings_direct = savings_data(per_window, DIRECT_ORDER)

    model_rows = add_horizon_week(evaluations[MODEL].rows, origins)
    model_rows = model_rows.assign(demand_class=model_rows["id"].map(classes).fillna("sin_clase"))
    evaluated_windows = windows
    evaluated_counts = (
        evaluations[MODEL].rows.groupby("backtest_window").size().reindex(evaluated_windows)
    )
    assumption_rows = [
        [
            category,
            format_percent(STOCKOUT_MARGIN[category] * 100),
            format_percent(OVERSTOCK_RATE[category] * 100),
            format_number(taus[category], 3),
        ]
        for category in STOCKOUT_MARGIN
    ]
    interval_text = ", ".join(
        f"{_percent(level)} = ({format_number(low, 3)}; {format_number(high, 3)})"
        for level, (low, high) in INTERVAL_LEVELS.items()
    )
    parts = [
        "# Intervalos de predicción y pedido por cuantil",
        "",
        "Intervalos del 80 % y del 95 % para `lightgbm_quantile` (LightGBM cuantílico, mismas "
        "features y orígenes que `lightgbm_direct`) frente a `empirical_quantile` (cuantil "
        "empírico de los últimos 56 días con real), con calibración conformal CQR, y coste en € de "
        "pedir el cuantil de coste óptimo. Se genera a partir de `quantile_predictions.parquet`, "
        "`predictions.parquet` y `sales_daily` en solo lectura; no reentrena modelos. "
        "No se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan resultados, ejecuta antes "
        f"`{RUNNER_COMMAND}`.",
        "- Observaciones evaluadas por ventana: "
        + ", ".join(f"{w} {int(n):,}".replace(",", ".") for w, n in evaluated_counts.items()),
        "",
        "## Cuantiles y posproceso",
        "",
        f"Se entrenan {len(quantiles)} cuantiles por origen. Intervalos: {interval_text}. "
        "Cuantil de pedido de cada categoría: el cociente crítico del vendedor de periódicos, "
        "τ = margen / (margen + tasa de sobrestock), calculado a partir de los supuestos C1-C2 "
        "(`coste.py`, supuestos, no datos de Walmart):",
        "",
        markdown_table(
            ["Categoría", "Margen de rotura (C1)", "Tasa de sobrestock (C2)", "τ de pedido"],
            assumption_rows,
        ),
        "",
        "Posproceso, en este orden: (1) recorte a ≥ 0 y reordenación de los cuantiles de cada "
        "fila para que no se crucen; (2) calibración CQR por categoría sobre los valores "
        "CONTINUOS (la cifra principal de los intervalos); (3) enteros, después de calibrar: "
        'el intervalo "operativo" es floor/ceil del intervalo calibrado, y el pedido se redondea '
        "con la regla (`ceil` o al entero más cercano, `floor(x + 0,5)`) de menor coste C3 en la "
        "ventana de calibración W0, nunca en las evaluadas.",
        "",
        "Calibración: cada ventana se calibra con las previsiones de la ventana anterior "
        "(W1 con W0, W2 con W1, W3 con W2, W4 con W3), cuyos reales caen en o antes del origen de "
        "la ventana evaluada. W0 solo calibra W1: no es de evaluación. Para un intervalo, "
        "E = max(lo − y, y − hi) y Q̂ es el ⌈(n+1)(1−α)⌉-ésimo menor E de la categoría; el "
        "intervalo pasa a [lo − Q̂, hi + Q̂] (con recorte a ≥ 0; si queda lo > hi, ambos valen "
        "el punto medio, sin redondear). Para el pedido, E = y − q, Q̂ es el ⌈(n+1)τ⌉-ésimo menor "
        "E y el pedido es max(q + Q̂, 0) antes de redondear.",
        "",
        "Aviso: CQR supone intercambiabilidad, que en series temporales no se cumple. Aquí es una "
        "corrección empírica, y por eso la cobertura se mide fuera de la calibración (en la "
        "ventana evaluada).",
        "",
        "## Cobertura y ancho",
        "",
        "Cobertura = proporción de reales con lo ≤ y ≤ hi (extremos incluidos); ancho = media de "
        "hi − lo. Media de las cuatro ventanas (D4).",
        "",
        coverage_table(summary, only_mean=True),
        "",
        "Por ventana:",
        "",
        coverage_table(summary[summary["window"] != "Media"], only_mean=False),
        "",
        "### Intervalos enteros operativos",
        "",
        "Floor del límite inferior y ceil del superior del intervalo ya calibrado (media de las "
        "cuatro ventanas). Cubren más que el nominal: con demanda discreta y muchos ceros, "
        "redondear hacia fuera añade cobertura.",
        "",
        operational_table(summary),
        "",
        "Intervalos con lo > hi que hubo que corregir tras CQR y filas con cuantiles cruzados "
        "antes de reordenar (tras reordenar no queda ninguno):",
        "",
        corrections_table(evaluations),
        "",
        "Q̂ de cada calibración:",
        "",
        offsets_table(evaluations),
        "",
        f"## Cobertura de `{MODEL}` por grupo",
        "",
        "Media de las cuatro ventanas, sin y con CQR.",
        "",
        "Por categoría:",
        "",
        group_coverage_table(model_rows, "cat_id", "Categoría"),
        "",
        "Por clase de demanda (`sql/20`):",
        "",
        group_coverage_table(model_rows, "demand_class", "Clase"),
        "",
        zero_mass_text(model_rows, summary),
        "",
        zero_mass_table(model_rows),
        "",
        "Por semana del horizonte:",
        "",
        group_coverage_table(model_rows, "week", "Semana", list(WEEK_LABELS.values())),
        "",
        "## Pinball por cuantil",
        "",
        "Pérdida pinball media (menor es mejor) sobre el cuantil reordenado, antes de redondear y "
        "calibrar; mejora = (baseline − modelo) / baseline. Media de las cuatro ventanas.",
        "",
        pinball_text,
        "",
        "## Pedido en €",
        "",
        "Regla de redondeo del pedido, elegida con el coste C3 de W0 (previsiones sin calibrar, "
        "porque W0 no tiene ventana anterior). La regla se elige por modelo, con el W0 de "
        "cada uno: es una propiedad de las salidas de cada modelo y no usa datos de las "
        "ventanas evaluadas:",
        "",
        rounding_table(evaluations),
        "",
        "Coste C3 (`coste.md`) de cinco pedidos: las previsiones de media de la media móvil 28 y "
        "de `lightgbm_direct`, el cuantil de pedido de cada categoría sin calibrar y con CQR, y el "
        "pedido del baseline empírico con CQR (misma calibración, para comparar a igualdad). Los "
        'pedidos cuantílicos van redondeados con la regla de W0; las dos filas "sin redondear" '
        "son solo referencia. "
        "Coste por ventana de 28 días y media de las cuatro, con el reparto en rotura y "
        "sobrestock.",
        "",
        main_table(per_window, means),
        "",
        f"### Ahorro frente a `{MEAN_MODEL}`",
        "",
        "Ahorro = coste de la media móvil − coste del pedido (positivo = ahorra); `Anualizado` es "
        "una extrapolación simple (× 365/28).",
        "",
        savings_table(savings_mean, windows),
        "",
        f"### Ahorro frente a `{DIRECT_MODEL}`",
        "",
        savings_table(savings_direct, windows),
        "",
        "### Por categoría",
        "",
        category_table(category_costs(costs), list(means["model"])),
        "",
        "## Conclusiones",
        "",
        *conclusions(
            summary,
            pinball_data,
            means,
            savings_mean,
            savings_direct,
            float((model_rows["sales"] == 0).mean()),
        ),
        "",
        "Las conclusiones dependen de los supuestos de coste C1-C2 y no incluyen contraste "
        "estadístico (bootstrap, tarea 4.4).",
        "",
    ]
    return "\n".join(parts).rstrip() + "\n"


def load_inputs(
    quantile_path: Path, predictions_path: Path, db_path: Path
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.Timestamp], pd.Series]:
    """Lee los parquet y las ventas reales de W0-W4 (solo lectura) y los orígenes."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute("SET enable_progress_bar = false")
        origins = {
            window.name: pd.Timestamp(resolve_window_dates(con, window).origin)
            for window in WINDOWS_WITH_CALIBRATION
        }
        origin_frame = pd.DataFrame(
            [{"backtest_window": name, "origin": origin} for name, origin in origins.items()]
        )
        con.register("window_origins", origin_frame)
        actuals = con.execute(
            f"""
            SELECT o.backtest_window, a.id, a.date, a.sales, a.cat_id, a.sell_price
            FROM sales_daily AS a
            JOIN window_origins AS o
              ON a.date > o.origin AND a.date <= o.origin + INTERVAL {HORIZON_DAYS} DAYS
            """
        ).df()
        raw = con.execute("SELECT * FROM read_parquet(?)", [quantile_path.as_posix()]).df()
        mean_forecasts = con.execute(
            "SELECT model, backtest_window, id, date, forecast FROM read_parquet(?) "
            "WHERE model IN (?, ?)",
            [predictions_path.as_posix(), MEAN_MODEL, DIRECT_MODEL],
        ).df()
        classes = load_demand_classes(con)
    return raw, actuals, mean_forecasts, origins, classes


def write_report(
    quantile_path: Path = DEFAULT_QUANTILE_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    db_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_REPORT_PATH,
    generated_on: date | None = None,
) -> None:
    """Genera el informe desde los archivos existentes, sin modificar la base."""
    raw, actuals, mean_forecasts, origins, classes = load_inputs(
        quantile_path, predictions_path, db_path
    )
    report = build_report(
        raw, actuals, mean_forecasts, origins, classes, generated_on or date.today()
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8", newline="\n")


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
    write_report(quantile_path, predictions_path, db_path, output_path)
    logging.info("Informe escrito en %s.", output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
