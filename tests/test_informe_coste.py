"""Pruebas del informe de coste con un mini caso calculado a mano.

Dos series, F (FOODS) y H (HOUSEHOLD), y dos ventanas (W1 con 2 días, W2 con 1 día).
Reales: F vende 10 y H vende 4 cada día. Precio de F: 2 € el 1/feb, 3 € el 2/feb y el 2/mar;
H siempre 10 €. Hay además una previsión de F el 3/feb SIN venta real (no debe contar).
- `moving_average_28` (referencia): F prevé 6 (faltan 4) y H prevé 7 (sobran 3).
  Coste con C1-C2: F 4 × 0,30 × precio, H 3 × 0,03 × 10 = 0,9 por día.
  W1 = 2,4 + 3,6 + 0,9 × 2 = 7,8; W2 = 3,6 + 0,9 = 4,5; media 6,15.
- `lightgbm_direct`: F prevé 8 (faltan 2) y H prevé 4 (exacto).
  W1 = 1,2 + 1,8 = 3,0; W2 = 1,8; media 2,4.
- Ahorro del directo: W1 4,8; W2 2,7; media 3,75 (60,98 %); anual 3,75 × 365/28.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demandcast.evaluation.coste import daily_cost
from demandcast.evaluation.informe_coste import (
    HORIZON_DAYS,
    build_report,
    category_costs,
    format_euros,
    load_evaluated,
    mean_costs,
    per_window_costs,
    savings_data,
    sensitivity,
    sensitivity_table,
)
from demandcast.evaluation.informe_coste import main as coste_main
from demandcast.evaluation.informe_modelos import MODEL_NAMES

ORIGINS = {"W1": date(2020, 1, 31), "W2": date(2020, 3, 1)}
MOVING = "moving_average_28"
DIRECT = "lightgbm_direct"
# (serie, categoría, fecha, precio, venta real)
ACTUAL_DAYS = [
    ("F", "FOODS", "2020-02-01", 2.0, 10),
    ("F", "FOODS", "2020-02-02", 3.0, 10),
    ("F", "FOODS", "2020-03-02", 3.0, 10),
    ("H", "HOUSEHOLD", "2020-02-01", 10.0, 4),
    ("H", "HOUSEHOLD", "2020-02-02", 10.0, 4),
    ("H", "HOUSEHOLD", "2020-03-02", 10.0, 4),
]
FORECASTS = {
    MOVING: {"F": 6.0, "H": 7.0},
    DIRECT: {"F": 8.0, "H": 4.0},
    "lightgbm_lag28": {"F": 6.0, "H": 7.0},
    "naive": {"F": 10.0, "H": 4.0},
    "seasonal_naive_7": {"F": 0.0, "H": 0.0},
}


def make_connection(skip: tuple[str, str, str] | None = None) -> duckdb.DuckDBPyConnection:
    actuals = pd.DataFrame(
        [
            {
                "id": series,
                "date": pd.Timestamp(day),
                "sales": float(sales),
                "cat_id": category,
                "sell_price": price,
            }
            for series, category, day, price, sales in ACTUAL_DAYS
        ]
    )
    predictions = []
    for model in MODEL_NAMES:
        for series, _, day, _, _ in ACTUAL_DAYS:
            if skip == (model, series, day):
                continue
            window = "W1" if day < "2020-03-01" else "W2"
            predictions.append(
                {
                    "model": model,
                    "backtest_window": window,
                    "id": series,
                    "date": pd.Timestamp(day),
                    "forecast": FORECASTS[model][series],
                }
            )
        # día sin venta real: no debe contar
        predictions.append(
            {
                "model": model,
                "backtest_window": "W1",
                "id": "F",
                "date": pd.Timestamp("2020-02-03"),
                "forecast": 100.0,
            }
        )
    origins = pd.DataFrame(
        [{"backtest_window": name, "origin": origin} for name, origin in ORIGINS.items()]
    )
    con = duckdb.connect()
    con.register("predictions", pd.DataFrame(predictions))
    con.register("actuals", actuals)
    con.register("window_origins", origins)
    return con


@pytest.fixture
def rows() -> pd.DataFrame:
    return load_evaluated(make_connection())


def test_day_without_actual_is_not_counted(rows: pd.DataFrame) -> None:
    assert len(rows) == 5 * 6
    assert (rows["forecast"] < 100).all()


def test_mean_cost_and_split_by_hand(rows: pd.DataFrame) -> None:
    per_window = per_window_costs(daily_cost(rows))
    indexed = per_window.set_index(["model", "backtest_window"])
    assert indexed.loc[(MOVING, "W1"), "cost"] == pytest.approx(7.8)
    assert indexed.loc[(MOVING, "W2"), "cost"] == pytest.approx(4.5)
    assert indexed.loc[(DIRECT, "W1"), "cost"] == pytest.approx(3.0)
    assert indexed.loc[(MOVING, "W1"), "stockout_cost"] == pytest.approx(6.0)
    assert indexed.loc[(MOVING, "W1"), "overstock_cost"] == pytest.approx(1.8)
    # Σ(shortage + excess) = Σ|e|: media móvil W1 = 4 + 4 + 3 + 3 = 14
    assert indexed.loc[(MOVING, "W1"), "abs_error"] == pytest.approx(14.0)
    means = mean_costs(per_window)
    by_model = means.set_index("model")
    assert by_model.loc[MOVING, "cost"] == pytest.approx(6.15)
    assert by_model.loc[MOVING, "stockout_cost"] == pytest.approx(4.8)
    assert by_model.loc[MOVING, "overstock_cost"] == pytest.approx(1.35)
    assert by_model.loc[DIRECT, "cost"] == pytest.approx(2.4)
    # naive (F exacto, H exacto) cuesta 0 y va primero
    assert means["model"].iloc[0] == "naive"


def test_price_is_the_one_of_the_predicted_day(rows: pd.DataFrame) -> None:
    """El 1/feb el precio de F es 2 €, no el de la última fecha (3 €)."""
    costs = daily_cost(rows)
    first = costs[(costs["model"] == MOVING) & (costs["id"] == "F")]
    first = first[first["date"] == "2020-02-01"]
    assert first["cost"].iloc[0] == pytest.approx(4 * 0.30 * 2.0)


def test_savings_by_hand(rows: pd.DataFrame) -> None:
    per_window = per_window_costs(daily_cost(rows))
    savings = savings_data(per_window).set_index("model")
    direct = savings.loc[DIRECT]
    assert direct["saving_W1"] == pytest.approx(4.8)
    assert direct["saving_W2"] == pytest.approx(2.7)
    assert direct["mean_saving"] == pytest.approx(3.75)
    assert direct["percent"] == pytest.approx(3.75 / 6.15 * 100)
    assert (direct["wins"], direct["windows"]) == (2, 2)
    assert direct["annual"] == pytest.approx(3.75 * 365 / 28)
    assert HORIZON_DAYS == 28
    # la estacional prevé 0: peor que la media móvil en las dos ventanas
    assert savings.loc["seasonal_naive_7", "wins"] == 0
    assert MOVING not in savings.index


def test_category_costs_by_hand(rows: pd.DataFrame) -> None:
    by_category = category_costs(daily_cost(rows)).set_index(["cat_id", "model"])
    # F con la media móvil: W1 2,4 + 3,6 = 6,0; W2 3,6; media 4,8, toda de rotura
    assert by_category.loc[("FOODS", MOVING), "cost"] == pytest.approx(4.8)
    assert by_category.loc[("FOODS", MOVING), "overstock_cost"] == 0
    # H: W1 1,8; W2 0,9; media 1,35, toda de sobrestock
    assert by_category.loc[("HOUSEHOLD", MOVING), "cost"] == pytest.approx(1.35)
    assert by_category.loc[("HOUSEHOLD", MOVING), "stockout_cost"] == 0


def test_sensitivity_ratio_one_is_margin_times_abs_error_by_price(rows: pd.DataFrame) -> None:
    """Cociente 1, media móvil: W1 = 0,3 × 4 × (2 + 3) + 0,35 × 3 × 10 × 2 = 6 + 21 = 27;
    W2 = 0,3 × 4 × 3 + 0,35 × 3 × 10 = 3,6 + 10,5 = 14,1."""
    data = sensitivity(rows)
    one = data[data["scenario"] == "Cociente 1"].set_index("model")["cost"]
    assert one[MOVING] == pytest.approx((27.0 + 14.1) / 2)
    assert one[DIRECT] == pytest.approx(2.4)  # solo rotura de F
    base = data[data["scenario"] == "Supuestos C1-C2"].set_index("model")["cost"]
    assert base[MOVING] == pytest.approx(6.15)


def test_sensitivity_marks_winner_change() -> None:
    """X con rotura 2 e Y con sobra 3, precio 1, FOODS, real 10.
    C1-C2: X 2 × 0,3 = 0,6; Y 3 × 0,1 = 0,3 → gana Y. Cociente 1: X 0,6; Y 0,9 → gana X."""
    frame = pd.DataFrame(
        {
            "model": ["X", "Y"],
            "backtest_window": ["W1", "W1"],
            "id": ["F", "F"],
            "date": pd.to_datetime(["2020-02-01"] * 2),
            "forecast": [8.0, 13.0],
            "sales": [10.0, 10.0],
            "cat_id": ["FOODS", "FOODS"],
            "sell_price": [1.0, 1.0],
        }
    )
    text, changes = sensitivity_table(sensitivity(frame))
    assert changes
    lines = [line for line in text.splitlines()[2:]]
    by_name = {line.split(" | ")[0].lstrip("| "): line for line in lines}
    assert by_name["Supuestos C1-C2"].endswith("| Y | no |")
    assert by_name["Cociente 1"].endswith("| X | sí |")
    assert "X < Y" in by_name["Cociente 1"]


def test_sensitivity_without_change(rows: pd.DataFrame) -> None:
    _, changes = sensitivity_table(sensitivity(rows))
    assert not changes


def test_euro_format() -> None:
    assert format_euros(12345.4) == "12.345 €"
    assert format_euros(-1234567.6) == "-1.234.568 €"
    assert format_euros(0) == "0 €"


def test_complete_report_sections_and_figures(rows: pd.DataFrame) -> None:
    report = build_report(rows, date(2026, 11, 22))
    headings = [
        "# Coste de negocio de las previsiones",
        "## Tabla principal",
        "## Ahorro frente a `moving_average_28`",
        "## Por categoría",
        "## Sensibilidad al cociente rotura/sobra (C4)",
        "## Conclusiones",
    ]
    positions = [report.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "- Fecha de generación: 2026-11-22" in report
    assert "supuestos aprobados" in report
    assert "no datos de Walmart" in report
    assert "| FOODS | 30,0 % | 10,0 % | 3,0 |" in report
    assert "| HOUSEHOLD | 35,0 % | 3,0 % | 11,7 |" in report
    # euros con 0 decimales: directo 3,0 / 1,8 / media 2,4 y ahorro 4,8 / 2,7 / 3,75
    assert "| lightgbm_direct | 3 € | 2 € | 2 € |" in report
    assert "| lightgbm_direct | 5 € | 3 € | 4 € | 61,0 % | 2/2 | 49 € |" in report
    assert "cuantil alto" in report
    assert "no cambia" in report
    assert report.endswith("\n")
    assert "\r" not in report


def test_report_is_deterministic(rows: pd.DataFrame) -> None:
    assert build_report(rows, date(2026, 11, 22)) == build_report(rows, date(2026, 11, 22))


def test_missing_predictions_returns_exit_code_1(tmp_path: Path) -> None:
    code = coste_main(
        predictions_path=tmp_path / "no_existe.parquet",
        db_path=tmp_path / "x.duckdb",
        output_path=tmp_path / "coste.md",
    )
    assert code == 1
    assert not (tmp_path / "coste.md").exists()


def test_actual_without_forecast_raises() -> None:
    """Se quita la previsión de H el 2/feb en W1 para `naive`: falta 1 fila con real."""
    con = make_connection(skip=("naive", "H", "2020-02-02"))
    with pytest.raises(ValueError, match="naive W1: 1 filas"):
        load_evaluated(con)
