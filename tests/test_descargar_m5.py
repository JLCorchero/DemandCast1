"""Pruebas del filtrado de M5 sin acceder a Kaggle."""

import pandas as pd
from pandas.testing import assert_frame_equal

from data.descargar_m5 import filter_subset


def build_sales() -> pd.DataFrame:
    """Crea ventas con varias tiendas y categorías para probar el filtro."""
    return pd.DataFrame(
        {
            "id": ["FOODS_CA1", "HOUSEHOLD_CA1", "HOBBIES_CA1", "OTHER_CA1", "FOODS_CA2"],
            "store_id": ["CA_1", "CA_1", "CA_1", "CA_1", "CA_2"],
            "cat_id": ["FOODS", "HOUSEHOLD", "HOBBIES", "OTHER", "FOODS"],
            "d_1": [1, 2, 3, 4, 5],
            "d_2": [6, 7, 8, 9, 10],
        }
    )


def build_prices() -> pd.DataFrame:
    """Crea precios con el mismo producto en dos tiendas."""
    return pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_2", "CA_1"],
            "item_id": ["FOODS_001", "FOODS_001", "HOUSEHOLD_001"],
            "wm_yr_wk": [11101, 11101, 11101],
            "sell_price": [1.5, 1.7, 3.0],
        }
    )


def build_calendar() -> pd.DataFrame:
    """Crea un calendario mínimo con y sin eventos."""
    return pd.DataFrame(
        {
            "date": ["2011-01-29", "2011-01-30"],
            "d": ["d_1", "d_2"],
            "event_name_1": [None, "SuperBowl"],
        }
    )


def test_filter_subset_keeps_only_ca1_sales_from_target_categories() -> None:
    """Solo deben quedar las series de CA_1 de las categorías aprobadas."""
    sales = build_sales()
    original_sales = sales.copy(deep=True)

    filtered_sales, _, _ = filter_subset(sales, build_prices(), build_calendar())

    assert filtered_sales["id"].tolist() == ["FOODS_CA1", "HOUSEHOLD_CA1", "HOBBIES_CA1"]
    assert filtered_sales["store_id"].unique().tolist() == ["CA_1"]
    assert set(filtered_sales["cat_id"]) == {"FOODS", "HOUSEHOLD", "HOBBIES"}
    assert_frame_equal(sales, original_sales)


def test_filter_subset_filters_prices_only_by_store() -> None:
    """Los precios conservan todos los productos de CA_1 y excluyen otras tiendas."""
    prices = build_prices()
    original_prices = prices.copy(deep=True)

    _, filtered_prices, _ = filter_subset(build_sales(), prices, build_calendar())

    assert filtered_prices["store_id"].unique().tolist() == ["CA_1"]
    assert filtered_prices["item_id"].tolist() == ["FOODS_001", "HOUSEHOLD_001"]
    assert len(filtered_prices) == 2
    assert_frame_equal(prices, original_prices)


def test_filter_subset_preserves_complete_calendar() -> None:
    """El calendario conserva todas sus filas y se devuelve como copia independiente."""
    calendar = build_calendar()
    original_calendar = calendar.copy(deep=True)

    _, _, filtered_calendar = filter_subset(build_sales(), build_prices(), calendar)

    assert_frame_equal(filtered_calendar, calendar)
    filtered_calendar.loc[0, "event_name_1"] = "Evento de prueba"
    assert_frame_equal(calendar, original_calendar)
