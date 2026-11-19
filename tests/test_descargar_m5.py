"""Pruebas de la descarga y el filtrado de M5 sin acceder a Kaggle."""

import logging
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from data.descargar_m5 import SOURCE_FILES, download_files, filter_files, filter_subset


def build_sales() -> pd.DataFrame:
    """Crea ventas con varias tiendas y categorías para probar el filtro."""
    return pd.DataFrame(
        {
            "id": ["FOODS_CA1", "HOUSEHOLD_CA1", "HOBBIES_CA1", "OTHER_CA1", "FOODS_CA2"],
            "item_id": ["FOODS_001", "HOUSEHOLD_001", "HOBBIES_001", "OTHER_001", "FOODS_001"],
            "store_id": ["CA_1", "CA_1", "CA_1", "CA_1", "CA_2"],
            "cat_id": ["FOODS", "HOUSEHOLD", "HOBBIES", "OTHER", "FOODS"],
            "d_1": [1, 2, 3, 4, 5],
            "d_2": [6, 7, 8, 9, 10],
        }
    )


def build_prices() -> pd.DataFrame:
    """Crea precios de otra tienda y de un producto con categoría excluida."""
    return pd.DataFrame(
        {
            "store_id": ["CA_1", "CA_2", "CA_1", "CA_1"],
            "item_id": ["FOODS_001", "FOODS_001", "HOUSEHOLD_001", "OTHER_001"],
            "wm_yr_wk": [11101, 11101, 11101, 11101],
            "sell_price": [1.5, 1.7, 3.0, 4.0],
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


def test_filter_subset_filters_prices_by_store_and_selected_items() -> None:
    """Los precios excluyen otras tiendas y productos fuera de las categorías aprobadas."""
    prices = build_prices()
    original_prices = prices.copy(deep=True)

    _, filtered_prices, _ = filter_subset(build_sales(), prices, build_calendar())

    assert filtered_prices["store_id"].unique().tolist() == ["CA_1"]
    assert filtered_prices["item_id"].tolist() == ["FOODS_001", "HOUSEHOLD_001"]
    assert "OTHER_001" not in filtered_prices["item_id"].tolist()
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


def test_download_files_skips_authentication_when_all_files_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Una repetición completa registra las omisiones sin inicializar Kaggle."""
    for filename in SOURCE_FILES:
        (tmp_path / filename).touch()

    def fail_if_kaggle_is_initialized() -> None:
        raise AssertionError("No se debe inicializar Kaggle cuando no hay descargas pendientes.")

    monkeypatch.setattr("data.descargar_m5.KaggleApi", fail_if_kaggle_is_initialized)

    with caplog.at_level(logging.INFO):
        download_files(tmp_path)

    for filename in SOURCE_FILES:
        assert f"Se omite {filename}: el archivo original ya existe." in caplog.text


def test_filter_files_reports_missing_source_files(tmp_path: Path) -> None:
    """La falta de un original informa del archivo y del paso necesario."""
    for filename in SOURCE_FILES:
        if filename != "sell_prices.csv":
            (tmp_path / filename).touch()

    with pytest.raises(FileNotFoundError) as exc_info:
        filter_files(tmp_path)

    assert str(exc_info.value) == (
        "Faltan los archivos originales: sell_prices.csv. "
        "Ejecuta primero el paso de descarga."
    )
