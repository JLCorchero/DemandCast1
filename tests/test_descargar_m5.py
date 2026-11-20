"""Pruebas de la descarga y el filtrado de M5 sin acceder a Kaggle."""

import logging
import sys
import types
from pathlib import Path

import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

from data.descargar_m5 import (
    DEFAULT_INTERIM_DIR,
    SOURCE_FILES,
    SUBSET_PRICES_FILE,
    SUBSET_SALES_FILE,
    create_kaggle_api,
    download_files,
    filter_files,
    filter_subset,
)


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


class FakeKaggleApi:
    """Sustituye al cliente de Kaggle y apunta qué archivos se piden."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def competition_download_file(self, **kwargs) -> None:
        self.calls.append(kwargs)
        (Path(kwargs["path"]) / kwargs["file_name"]).touch()


@pytest.fixture
def fake_api(monkeypatch: pytest.MonkeyPatch) -> FakeKaggleApi:
    """Inyecta el cliente falso para probar la descarga sin red ni token."""
    api = FakeKaggleApi()
    monkeypatch.setattr("data.descargar_m5.create_kaggle_api", lambda: api)
    return api


def test_filter_subset_keeps_only_ca1_sales_from_target_categories() -> None:
    """Solo deben quedar las series de CA_1 de las categorías aprobadas."""
    sales = build_sales()
    original_sales = sales.copy(deep=True)

    filtered_sales, _ = filter_subset(sales, build_prices())

    assert filtered_sales["id"].tolist() == ["FOODS_CA1", "HOUSEHOLD_CA1", "HOBBIES_CA1"]
    assert_frame_equal(sales, original_sales)


def test_filter_subset_filters_prices_by_store_and_selected_items() -> None:
    """Los precios excluyen otras tiendas y productos fuera de las categorías aprobadas."""
    prices = build_prices()
    original_prices = prices.copy(deep=True)

    _, filtered_prices = filter_subset(build_sales(), prices)

    assert filtered_prices["store_id"].unique().tolist() == ["CA_1"]
    assert filtered_prices["item_id"].tolist() == ["FOODS_001", "HOUSEHOLD_001"]
    assert_frame_equal(prices, original_prices)


def test_download_files_skips_authentication_when_all_files_exist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Una repetición completa registra las omisiones sin crear el cliente de Kaggle."""
    for filename in SOURCE_FILES:
        (tmp_path / filename).touch()

    def fail_if_kaggle_is_created() -> None:
        raise AssertionError("No se debe crear el cliente de Kaggle sin descargas pendientes.")

    monkeypatch.setattr("data.descargar_m5.create_kaggle_api", fail_if_kaggle_is_created)

    with caplog.at_level(logging.INFO):
        download_files(tmp_path)

    for filename in SOURCE_FILES:
        assert f"Se omite {filename}: el archivo original ya existe." in caplog.text


def test_download_files_only_requests_missing_files(
    tmp_path: Path, fake_api: FakeKaggleApi
) -> None:
    """Si falta un único original, solo se descarga ese archivo."""
    sales_file, prices_file, calendar_file = SOURCE_FILES
    (tmp_path / sales_file).touch()
    (tmp_path / calendar_file).touch()

    download_files(tmp_path)

    assert [call["file_name"] for call in fake_api.calls] == [prices_file]


def test_download_files_with_force_requests_every_file(
    tmp_path: Path, fake_api: FakeKaggleApi
) -> None:
    """Con force=True se vuelven a descargar todos aunque ya existan."""
    for filename in SOURCE_FILES:
        (tmp_path / filename).touch()

    download_files(tmp_path, force=True)

    assert [call["file_name"] for call in fake_api.calls] == list(SOURCE_FILES)
    assert all(call["force"] for call in fake_api.calls)


def test_filter_files_writes_subset_to_interim(tmp_path: Path) -> None:
    """El subconjunto se escribe en interim/ y raw/ queda solo con los originales."""
    raw_dir, interim_dir = tmp_path / "raw", tmp_path / "interim"
    raw_dir.mkdir()
    sales_file, prices_file, calendar_file = SOURCE_FILES
    build_sales().to_csv(raw_dir / sales_file, index=False)
    build_prices().to_csv(raw_dir / prices_file, index=False)
    pd.DataFrame({"d": ["d_1", "d_2"]}).to_csv(raw_dir / calendar_file, index=False)

    filter_files(raw_dir, interim_dir)

    assert sorted(path.name for path in interim_dir.iterdir()) == sorted(
        [SUBSET_SALES_FILE, SUBSET_PRICES_FILE]
    )
    assert sorted(path.name for path in raw_dir.iterdir()) == sorted(SOURCE_FILES)
    assert len(pd.read_csv(interim_dir / SUBSET_SALES_FILE)) == 3


def test_filter_files_reports_missing_source_files(tmp_path: Path) -> None:
    """La falta de un original informa del archivo y del paso necesario."""
    for filename in SOURCE_FILES:
        if filename != "sell_prices.csv":
            (tmp_path / filename).touch()

    with pytest.raises(FileNotFoundError) as exc_info:
        filter_files(tmp_path, tmp_path / "interim")

    assert str(exc_info.value) == (
        "Faltan los archivos originales: sell_prices.csv. Ejecuta primero el paso de descarga."
    )


SUBSET_SALES_PATH = DEFAULT_INTERIM_DIR / SUBSET_SALES_FILE
SUBSET_PRICES_PATH = DEFAULT_INTERIM_DIR / SUBSET_PRICES_FILE


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not (SUBSET_SALES_PATH.is_file() and SUBSET_PRICES_PATH.is_file()),
    reason="Subconjunto real no generado: ejecuta data/descargar_m5.py.",
)
def test_real_subset_has_expected_shape() -> None:
    """Blinda las cifras del subconjunto real frente a cambios accidentales del filtro."""
    sales = pd.read_csv(SUBSET_SALES_PATH)
    prices = pd.read_csv(SUBSET_PRICES_PATH, usecols=["store_id", "item_id"])
    day_columns = [column for column in sales.columns if column.startswith("d_")]

    assert len(sales) == 3049
    assert sales["cat_id"].value_counts().to_dict() == {
        "FOODS": 1437,
        "HOUSEHOLD": 1047,
        "HOBBIES": 565,
    }
    assert (day_columns[0], day_columns[-1], len(day_columns)) == ("d_1", "d_1941", 1941)
    assert set(prices["store_id"]) == {"CA_1"}
    assert set(prices["item_id"]) == set(sales["item_id"])


def test_failed_authentication_becomes_runtime_error(monkeypatch) -> None:
    """Sin credenciales, kaggle llama a exit(1): el script debe dar un error claro, no salir."""

    class FakeKaggleApi:
        def authenticate(self) -> None:
            raise SystemExit(1)

    # Módulos falsos: el test no necesita el extra [datos] ni toca la cuenta real de Kaggle.
    fake_extended = types.ModuleType("kaggle.api.kaggle_api_extended")
    fake_extended.KaggleApi = FakeKaggleApi
    monkeypatch.setitem(sys.modules, "kaggle", types.ModuleType("kaggle"))
    monkeypatch.setitem(sys.modules, "kaggle.api", types.ModuleType("kaggle.api"))
    monkeypatch.setitem(sys.modules, "kaggle.api.kaggle_api_extended", fake_extended)

    with pytest.raises(RuntimeError, match="kaggle auth login"):
        create_kaggle_api()
