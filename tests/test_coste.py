"""Pruebas de `daily_cost` con cifras calculadas a mano."""

import pandas as pd
import pytest

from demandcast.evaluation.coste import OVERSTOCK_RATE, STOCKOUT_MARGIN, daily_cost


def make_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["F", "H", "F", "B"],
            "date": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"]),
            "cat_id": ["FOODS", "HOUSEHOLD", "FOODS", "HOBBIES"],
            "sales": [10.0, 4.0, 5.0, 2.0],
            "forecast": [6.0, 7.0, 5.0, 0.5],
            "sell_price": [2.0, 10.0, 3.0, 4.0],
        }
    )


def test_constants_are_the_approved_ones() -> None:
    assert STOCKOUT_MARGIN == {"FOODS": 0.30, "HOUSEHOLD": 0.35, "HOBBIES": 0.40}
    assert OVERSTOCK_RATE == {"FOODS": 0.10, "HOUSEHOLD": 0.03, "HOBBIES": 0.03}


def test_daily_cost_by_hand() -> None:
    result = daily_cost(make_rows())
    # FOODS rotura: 4 uds × 0,30 × 2 € = 2,4
    assert result["shortage"][0] == 4
    assert result["stockout_cost"][0] == pytest.approx(2.4)
    assert result["overstock_cost"][0] == 0
    # HOUSEHOLD sobra: 3 uds × 0,03 × 10 € = 0,9
    assert result["excess"][1] == 3
    assert result["overstock_cost"][1] == pytest.approx(0.9)
    assert result["stockout_cost"][1] == 0
    # exacto
    assert result["cost"][2] == 0
    # HOBBIES con previsión fraccionaria: 1,5 uds × 0,40 × 4 € = 2,4
    assert result["shortage"][3] == pytest.approx(1.5)
    assert result["cost"][3] == pytest.approx(2.4)


def test_does_not_mutate_input() -> None:
    rows = make_rows()
    daily_cost(rows)
    assert "cost" not in rows.columns


def test_unknown_category_raises() -> None:
    rows = make_rows().assign(cat_id=["FOODS", "HOUSEHOLD", "FOODS", "TOYS"])
    with pytest.raises(ValueError, match="TOYS"):
        daily_cost(rows)


def test_null_price_raises() -> None:
    rows = make_rows()
    rows.loc[1, "sell_price"] = None
    with pytest.raises(ValueError, match="sell_price"):
        daily_cost(rows)


def test_custom_rates_are_used() -> None:
    result = daily_cost(
        make_rows(),
        stockout_margin={"FOODS": 1.0, "HOUSEHOLD": 1.0, "HOBBIES": 1.0},
        overstock_rate={"FOODS": 0.5, "HOUSEHOLD": 0.5, "HOBBIES": 0.5},
    )
    assert result["cost"][0] == pytest.approx(8.0)  # 4 × 1 × 2
    assert result["cost"][1] == pytest.approx(15.0)  # 3 × 0,5 × 10
