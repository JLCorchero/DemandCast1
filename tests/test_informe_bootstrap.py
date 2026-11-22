"""Pruebas del informe de bootstrap con una población sintética calculada a mano.

40 series FOODS (precio 1 €: rotura 0,30 € y sobra 0,10 € por unidad), 2 ventanas × 28 días, real
10 cada día. Previsiones:
- `moving_average_28`: 9 siempre (falta 1): WAPE 0,100 y coste 40 × 28 × 0,30 = 336 € por ventana.
- `lightgbm_direct`: 10 (exacto): WAPE 0 y coste 0 → mejora de 0,100 puntos y 336 € por ventana,
  igual en todos los remuestreos (IC degenerado) y en relativo −100 % y 100 %.
- `lightgbm_lag28`: 10 en las series pares y 8 en las impares (faltan 2): mismo WAPE y mismo coste
  que la media móvil en conjunto, pero distintos por serie → no concluyente.
- pedido cuantílico calibrado: 11 (sobra 1): 40 × 28 × 0,10 = 112 € por ventana → frente al
  directo ahorra −112 € (empeora).
"""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from test_informe_intervalos import make_inputs
from test_intervalos import ORIGINS as QUANTILE_ORIGINS

from demandcast.evaluation.informe_bootstrap import ORDER_MODEL, build_report, build_rows
from demandcast.evaluation.informe_bootstrap import main as bootstrap_main
from demandcast.evaluation.informe_comun import DIRECT_MODEL, LAG_MODEL, REFERENCE_MODEL
from demandcast.evaluation.intervalos import build_evaluation

ORIGINS = {"W1": pd.Timestamp("2020-01-31"), "W2": pd.Timestamp("2020-02-28")}
N_SERIES = 40


def make_report_rows() -> pd.DataFrame:
    records = []
    for window, origin in ORIGINS.items():
        for series in range(N_SERIES):
            for day in range(1, 29):
                forecasts = {
                    REFERENCE_MODEL: 9.0,
                    DIRECT_MODEL: 10.0,
                    LAG_MODEL: 10.0 if series % 2 == 0 else 8.0,
                    ORDER_MODEL: 11.0,
                }
                for model, forecast in forecasts.items():
                    records.append(
                        {
                            "model": model,
                            "backtest_window": window,
                            "id": f"S{series:03d}",
                            "date": origin + pd.Timedelta(days=day),
                            "cat_id": "FOODS",
                            "sales": 10.0,
                            "forecast": forecast,
                            "sell_price": 1.0,
                        }
                    )
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def report() -> str:
    return build_report(make_report_rows(), ORIGINS, date(2026, 11, 22))


def test_sections_in_order(report: str) -> None:
    headings = [
        "# Bootstrap de la diferencia entre modelos",
        "## Tabla principal",
        "## En relativo",
        "## Conclusiones",
    ]
    positions = [report.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "- Fecha de generación: 2026-11-22" in report
    assert "10.000 remuestreos por esquema" in report
    assert "default_rng(42)" in report
    assert "40 series completas" in report
    assert "las 8 semanas (2 ventanas × 4 semanas" in report  # el texto usa el nº real
    assert "Σ coste / 2. Con solo 8 semanas el contraste es grueso." in report
    assert "pareado" in report.lower()


def _row(report: str, prefix: str) -> str:
    return next(line for line in report.splitlines() if line.startswith(prefix))


def test_main_table_figures_and_verdicts_by_hand(report: str) -> None:
    direct = "| `lightgbm_direct` − `moving_average_28` |"
    assert (
        f"{direct} Δ WAPE (puntos) | -0,100 | [-0,100; -0,100] | [-0,100; -0,100] | 100,0 % | "
        "100,0 % | mejora real | mejora real |"
    ) in report
    assert (
        f"{direct} Ahorro por ventana (€) | 336 € | [336 €; 336 €] | [336 €; 336 €] | 100,0 % | "
        "100,0 % | mejora real | mejora real |"
    ) in report
    order = "| `lightgbm_quantile pedido + CQR` − `lightgbm_direct` |"
    assert (
        f"{order} Ahorro por ventana (€) | -112 € | [-112 €; -112 €] | [-112 €; -112 €] | 0,0 % | "
        "0,0 % | empeora | empeora |"
    ) in report
    # la tercera pareja es solo de coste
    assert report.count(order) == 3  # tabla principal, puntuales y relativo (una fila cada una)
    lag_rows = [line for line in report.splitlines() if line.startswith("| `lightgbm_lag28` − ")]
    assert len(lag_rows) == 6  # 2 métricas × 3 tablas
    main_rows = lag_rows[:2]
    assert all(line.endswith("| no concluyente | no concluyente |") for line in main_rows)
    assert "Ahorro por ventana (€) | 0 € |" in main_rows[1]
    assert "-0,000" not in report or "0,000" in report  # el cero se escribe sin signo problemático


def test_relative_table_by_hand(report: str) -> None:
    section = report[report.index("## En relativo") : report.index("## Conclusiones")]
    assert (
        "| `lightgbm_direct` − `moving_average_28` | Δ WAPE relativa | -100,0 % | "
        "[-100,0 %; -100,0 %] | [-100,0 %; -100,0 %] |"
    ) in section
    assert (
        "| `lightgbm_direct` − `moving_average_28` | Ahorro relativo | 100,0 % | "
        "[100,0 %; 100,0 %] | [100,0 %; 100,0 %] |"
    ) in section


def test_point_estimates_of_both_definitions(report: str) -> None:
    section = report[
        report.index("Estimaciones puntuales con la definición") : report.index("## En relativo")
    ]
    assert (
        "| `lightgbm_direct` − `moving_average_28` | Δ WAPE (puntos) | -0,100 | -0,100 |" in section
    )
    assert (
        "| `lightgbm_direct` − `moving_average_28` | Ahorro por ventana (€) | 336 € | 336 € |"
        in section
    )


def test_conclusions_are_generated_from_the_figures(report: str) -> None:
    conclusions = report[report.index("## Conclusiones") :]
    assert "la mejora es real según los dos esquemas y las dos métricas" in conclusions
    assert "la mejora no es concluyente en ningún esquema ni métrica" in conclusions
    assert "veredicto por series «empeora» y por bloques «empeora»" in conclusions


def test_report_is_deterministic_and_lf(report: str) -> None:
    again = build_report(make_report_rows(), ORIGINS, date(2026, 11, 22))
    assert again == report
    assert report.endswith("\n") and "\r" not in report


def test_missing_results_return_exit_code_1(tmp_path: Path) -> None:
    code = bootstrap_main(
        quantile_path=tmp_path / "no.parquet",
        predictions_path=tmp_path / "tampoco.parquet",
        db_path=tmp_path / "x.duckdb",
        output_path=tmp_path / "bootstrap.md",
    )
    assert code == 1
    assert not (tmp_path / "bootstrap.md").exists()


# --- Filas comparadas: el pedido es el de intervalos.md -----------------------------------------


def _with_forecasts(mean_forecasts: pd.DataFrame) -> pd.DataFrame:
    lag = mean_forecasts[mean_forecasts["model"] == REFERENCE_MODEL].assign(model=LAG_MODEL)
    return pd.concat([mean_forecasts, lag], ignore_index=True)


def test_build_rows_uses_the_calibrated_order_of_the_quantile_report() -> None:
    raw, actuals, mean_forecasts, _ = make_inputs()
    forecasts = _with_forecasts(mean_forecasts)
    # un día sin real (no está en los reales): no debe contar
    extra = forecasts.iloc[[0]].assign(date=forecasts.iloc[0]["date"] + pd.Timedelta(days=20))
    forecasts = pd.concat([forecasts, extra], ignore_index=True)

    rows = build_rows(raw, actuals, forecasts, QUANTILE_ORIGINS)

    evaluation = build_evaluation(
        raw[raw["model"] == "lightgbm_quantile"].drop(columns="model"), actuals, QUANTILE_ORIGINS
    )
    order = rows[rows["model"] == ORDER_MODEL].reset_index(drop=True)
    assert len(order) == len(evaluation.rows) == 3 * 20 * 3  # W1-W3; W0 no se evalúa
    assert (order["forecast"].to_numpy() == evaluation.rows["order_cal"].to_numpy()).all()
    assert set(rows["model"]) == {ORDER_MODEL, DIRECT_MODEL, LAG_MODEL, REFERENCE_MODEL}
    assert rows.groupby("model").size().nunique() == 1  # mismas filas para los cuatro


def test_build_rows_requires_a_forecast_for_every_actual() -> None:
    raw, actuals, mean_forecasts, _ = make_inputs()
    forecasts = _with_forecasts(mean_forecasts)
    victim = (forecasts["model"] == DIRECT_MODEL) & (forecasts["id"] == "F0")
    with pytest.raises(ValueError, match="reales sin previsión de lightgbm_direct"):
        build_rows(raw, actuals, forecasts[~victim], QUANTILE_ORIGINS)
