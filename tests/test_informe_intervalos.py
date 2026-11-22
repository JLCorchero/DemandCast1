"""Pruebas del informe de intervalos con un caso sintético calculado a mano.

Cuatro ventanas (W0 solo calibra; W1-W3 se evalúan), 10 series FOODS y 10 HOBBIES, 3 días por
ventana, precio 2 €. Reales constantes: FOODS 6 y HOBBIES 4. Los cuantiles brutos del modelo son
centro + (τ − 0,5) × 10 (centro 5 en FOODS y 3 en HOBBIES) y los del baseline valen el centro.
- Intervalo 80 % continuo: FOODS [1, 9] y HOBBIES [0, 7] (ancho medio 7,5); con CQR, E = −3 en
  las dos categorías → [4, 6] y [3, 4] (ancho medio 1,5). Cobertura 100 % antes y después
  (extremos). Operativo (floor/ceil del calibrado): [4, 6] y [3, 4] → ancho 1,5.
- Intervalo 95 % continuo: FOODS [0,25; 9,75] y HOBBIES [0; 7,75] (ancho 8,625); con CQR,
  E = −3,75 → [4, 6] y [3,75; 4] (ancho 1,125). Operativo: [4, 6] y [3, 4] → ancho 1,5.
- Pedido continuo sin calibrar: FOODS 7,5 y HOBBIES 7,3023. Con CQR (E = y − q, Q̂ = −1,5 y
  −3,3023): 6 y 4 exactos.
- Regla de redondeo en W0 (sin calibrar): ceil → FOODS 8 y HOBBIES 8: 30 × 2 × 0,10 × 2 +
  30 × 4 × 0,03 × 2 = 12 + 7,2 = 19,2 €; al más cercano → 8 y 7: 12 + 30 × 3 × 0,03 × 2 =
  17,4 € → gana `nearest`. En el baseline (pedidos enteros 5 y 3) empatan → `ceil`.
- Coste por ventana: pedido sin calibrar con `nearest` 17,4 €; con CQR 0 €; sin redondear
  30 × 1,5 × 0,10 × 2 + 30 × 3,3023 × 0,03 × 2 = 14,94 €. Media móvil (FOODS 4, HOBBIES 3): 60 €.
  `lightgbm_direct` (FOODS 5, HOBBIES 4): 18 €.
"""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from test_intervalos import CENTER, IDS, ORIGINS, make_pipeline_inputs

from demandcast.evaluation.informe_comun import EMPIRICAL_MODEL as BASELINE
from demandcast.evaluation.informe_comun import QUANTILE_MODEL as MODEL
from demandcast.evaluation.informe_intervalos import build_report, main
from demandcast.evaluation.intervalos import all_quantiles

SALES = {"FOODS": 6.0, "HOBBIES": 4.0}


def make_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series]:
    raw_model, actuals = make_pipeline_inputs()
    actuals = actuals.assign(sales=actuals["cat_id"].map(SALES))
    category = actuals.drop_duplicates("id").set_index("id")["cat_id"]
    raw_baseline = raw_model.assign(value=raw_model["id"].map(category).map(CENTER))
    raw = pd.concat(
        [raw_model.assign(model=MODEL), raw_baseline.assign(model=BASELINE)], ignore_index=True
    )
    evaluated = actuals[actuals["backtest_window"] != "W0"]
    forecast = {"moving_average_28": {"FOODS": 4.0, "HOBBIES": 3.0}}
    forecast["lightgbm_direct"] = {"FOODS": 5.0, "HOBBIES": 4.0}
    mean_forecasts = pd.concat(
        [
            evaluated[["backtest_window", "id", "date"]].assign(
                model=model, forecast=evaluated["cat_id"].map(values)
            )
            for model, values in forecast.items()
        ],
        ignore_index=True,
    )
    classes = pd.Series({**dict.fromkeys(IDS["FOODS"], "smooth"), "B0": "lumpy"})
    return raw, actuals, mean_forecasts, classes


@pytest.fixture(scope="module")
def report() -> str:
    raw, actuals, mean_forecasts, classes = make_inputs()
    return build_report(raw, actuals, mean_forecasts, ORIGINS, classes, date(2026, 11, 22))


def test_sections_in_order(report: str) -> None:
    headings = [
        "# Intervalos de predicción y pedido por cuantil",
        "## Cuantiles y posproceso",
        "## Cobertura y ancho",
        "## Cobertura de `lightgbm_quantile` por grupo",
        "## Pinball por cuantil",
        "## Pedido en €",
        "### Ahorro frente a `moving_average_28`",
        "### Ahorro frente a `lightgbm_direct`",
        "### Por categoría",
        "## Conclusiones",
    ]
    positions = [report.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "- Fecha de generación: 2026-11-22" in report
    assert "intercambiabilidad" in report
    assert "no datos de Walmart" in report
    assert "W1 60, W2 60, W3 60" in report


def test_tau_table_comes_from_the_cost_constants(report: str) -> None:
    assert "| FOODS | 30,0 % | 10,0 % | 0,750 |" in report
    assert "| HOUSEHOLD | 35,0 % | 3,0 % | 0,921 |" in report
    assert "| HOBBIES | 40,0 % | 3,0 % | 0,930 |" in report


def test_coverage_and_width_by_hand(report: str) -> None:
    assert f"| {MODEL} | 80,0 % | 100,0 % | 100,0 % | 7,500 | 1,500 |" in report
    assert f"| {MODEL} | 95,0 % | 100,0 % | 100,0 % | 8,625 | 1,125 |" in report
    assert f"| {MODEL} | 80,0 % | W1 | 100,0 % | 100,0 % | 7,500 | 1,500 |" in report
    assert "| FOODS | 80,0 % | 100,0 % | 100,0 % | 8,000 | 2,000 |" in report
    assert "| HOBBIES | 95,0 % | 100,0 % | 100,0 % | 7,750 | 0,250 |" in report
    assert "| smooth | 80,0 % |" in report and "| lumpy | 80,0 % |" in report
    assert "| sin_clase | 80,0 % |" in report  # B1..B9 no tienen clase
    assert "| h 1-7 | 80,0 % |" in report


def test_operational_intervals_and_rounding_rule_by_hand(report: str) -> None:
    assert f"| {MODEL} | 80,0 % | 100,0 % | 100,0 % | 1,500 | 1,500 |" in report
    assert f"| {MODEL} | 95,0 % | 100,0 % | 100,0 % | 1,125 | 1,500 |" in report
    assert f"| {MODEL} | 19 € | 17 € | `nearest` |" in report
    assert f"| {BASELINE} | 42 € | 42 € | `ceil` |" in report  # empate: gana ceil
    assert "### Intervalos enteros operativos" in report


def test_pinball_by_hand(report: str) -> None:
    """τ = 0,1, real FOODS 6 y HOBBIES 4: modelo FOODS q = 1 → 0,1 × 5 = 0,5; HOBBIES q = −1 → 0
    → 0,1 × 4 = 0,4; media 0,45. Baseline: q = 5 y 3 → 0,1 × 1 las dos → 0,1; mejora −350 %."""
    assert "| 0,1000 | 0,4500 | 0,1000 | -350,0 % |" in report


def test_costs_savings_and_wins_by_hand(report: str) -> None:
    # coste medio por ventana de cada pedido
    assert "| lightgbm_quantile pedido + CQR | 0 € | 0 € | 0 € | 0 € |" in report
    assert "| lightgbm_quantile pedido | 17 € | 17 € | 17 € | 17 € |" in report
    assert "| lightgbm_quantile pedido (sin redondear) | 15 € | 15 € | 15 € | 15 € |" in report
    assert "| moving_average_28 (media) | 60 € | 60 € | 60 € | 60 € |" in report
    assert "| lightgbm_direct (media) | 18 € | 18 € | 18 € | 18 € |" in report
    # ahorro frente a la media móvil: 60 − 0 = 60 (100 %, 3/3, 60 × 365/28 = 782 €)
    assert (
        "| lightgbm_quantile pedido + CQR | 60 € | 60 € | 60 € | 60 € | 100,0 % | 3/3 | 782 € |"
        in report
    )
    # frente al directo: 18 − 17,4 = 0,6 → 1 €, 3,3 %, 3/3, 0,6 × 365/28 = 8 €
    assert "| lightgbm_quantile pedido | 1 € | 1 € | 1 € | 1 € | 3,3 % | 3/3 | 8 € |" in report
    # frente al directo con CQR: 18 € (100 %, 3/3, 18 × 365/28 = 235 €)
    assert (
        "| lightgbm_quantile pedido + CQR | 18 € | 18 € | 18 € | 18 € | 100,0 % | 3/3 | 235 € |"
        in report
    )


def test_conclusions_are_generated_from_the_figures(report: str) -> None:
    conclusions = report[report.index("## Conclusiones") :]
    assert "se pasa" in conclusions  # cobertura sin calibrar 100 % frente a 80 % nominal
    # empate a 0 € entre los dos pedidos con CQR: gana el de menor nombre
    assert "el de menor coste medio es `empirical_quantile pedido + CQR` con 0 €" in conclusions
    assert "sin calibrar ahorra 1 € por ventana (3,3 %)" in conclusions
    assert "Referencia sin redondear del pedido: 15 € sin calibrar y 0 € con CQR" in conclusions
    assert "El intervalo entero operativo cubre 100,0 % con un ancho de 1,500" in conclusions
    assert "ahorra 18 €" in conclusions  # con CQR frente al directo


def test_report_is_deterministic_and_lf(report: str) -> None:
    raw, actuals, mean_forecasts, classes = make_inputs()
    again = build_report(raw, actuals, mean_forecasts, ORIGINS, classes, date(2026, 11, 22))
    assert again == report
    assert report.endswith("\n") and "\r" not in report


def test_a_missing_mean_forecast_is_an_error() -> None:
    raw, actuals, mean_forecasts, classes = make_inputs()
    broken = mean_forecasts[
        ~((mean_forecasts["model"] == "lightgbm_direct") & (mean_forecasts["id"] == "F0"))
    ]
    with pytest.raises(ValueError, match="reales sin previsión de lightgbm_direct"):
        build_report(raw, actuals, broken, ORIGINS, classes, date(2026, 11, 22))


def test_missing_results_return_exit_code_1(tmp_path: Path) -> None:
    code = main(
        quantile_path=tmp_path / "no.parquet",
        predictions_path=tmp_path / "tampoco.parquet",
        db_path=tmp_path / "x.duckdb",
        output_path=tmp_path / "intervalos.md",
    )
    assert code == 1
    assert not (tmp_path / "intervalos.md").exists()


def test_seven_quantiles_are_used() -> None:
    assert len(all_quantiles()) == 7


def test_conclusion_says_cqr_changes_nothing_when_coverage_and_width_are_equal() -> None:
    from demandcast.evaluation.informe_intervalos import conclusions

    summary = pd.DataFrame(
        [
            {
                "model": MODEL,
                "level": level,
                "window": "Media",
                "coverage_raw": 0.9,
                "coverage_cal": 0.9,
                "width_raw": 3.0,
                "width_cal": 3.0,
                "coverage_op": 0.97,
                "width_op": 3.5,
            }
            for level in (0.8, 0.95)
        ]
    )
    pinball = pd.DataFrame({"improvement": [1.0, 2.0]})
    names = [
        "lightgbm_quantile pedido (sin redondear)",
        "lightgbm_quantile pedido + CQR (sin redondear)",
        "lightgbm_quantile pedido",
        "lightgbm_quantile pedido + CQR",
    ]
    means = pd.DataFrame(
        {
            "model": names,
            "cost": [1.0, 2.0, 3.0, 4.0],
            "stockout_cost": [1.0] * 4,
            "overstock_cost": [0.0] * 4,
        }
    )
    savings = pd.DataFrame(
        {
            "model": ["lightgbm_quantile pedido", "lightgbm_quantile pedido + CQR"],
            "mean_saving": [1.0, 2.0],
            "percent": [1.0, 2.0],
            "wins": [4, 4],
            "windows": [4, 4],
        }
    )
    text = "\n".join(conclusions(summary, pinball, means, savings, savings))
    assert "con CQR no cambia (cobertura 90,0 % y ancho 3,000)" in text
    assert "cubre 97,0 % con un ancho de 3,500" in text


def test_report_explains_zero_mass_and_the_per_model_rounding_rule(report: str) -> None:
    """Reales constantes 6 y 4: ningún 0, así que el informe lo dice con 0,0 %; la tabla por clase
    (smooth = FOODS, lumpy = B0, sin_clase = el resto) trae la columna de reales = 0."""
    assert "Masa en 0: el 0,0 % de los reales evaluados son 0." in report
    assert "| Clase | Reales = 0 | Cobertura del 80 % (con CQR) |" in report
    assert "| smooth | 0,0 % | 100,0 % |" in report
    assert "La regla se elige por modelo, con el W0 de cada uno" in report
    assert "- Masa en 0: el 0,0 % de los reales son 0" in report
    assert "≈ 1e-22" not in report
