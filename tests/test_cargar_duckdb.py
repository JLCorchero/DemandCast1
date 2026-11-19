"""Pruebas del pipeline SQL de DuckDB con un mini-dataset sintético."""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, SourcePaths, run_pipeline

# Dos semanas Walmart de dos días cada una: d_1-d_2 en 11101 y d_3-d_4 en 11102.
CALENDAR = pd.DataFrame(
    {
        "date": ["2011-01-29", "2011-01-30", "2011-01-31", "2011-02-01"],
        "wm_yr_wk": [11101, 11101, 11102, 11102],
        "weekday": ["Saturday", "Sunday", "Monday", "Tuesday"],
        "wday": [1, 2, 3, 4],
        "month": [1, 1, 1, 2],
        "year": [2011, 2011, 2011, 2011],
        "d": ["d_1", "d_2", "d_3", "d_4"],
        "event_name_1": [None, "SuperBowl", None, None],
        "event_type_1": [None, "Sporting", None, None],
        "event_name_2": [None, None, None, None],
        "event_type_2": [None, None, None, None],
        "snap_CA": [0, 0, 1, 1],
        "snap_TX": [0, 1, 0, 1],
        "snap_WI": [1, 0, 1, 0],
    }
)

# FOODS_1_001 se vende desde la primera semana; HOBBIES_1_001 se lanza en la semana 11102,
# así que sus ceros de d_1 y d_2 deben desaparecer con el recorte.
SALES = pd.DataFrame(
    {
        "id": ["FOODS_1_001_CA_1_evaluation", "HOBBIES_1_001_CA_1_evaluation"],
        "item_id": ["FOODS_1_001", "HOBBIES_1_001"],
        "dept_id": ["FOODS_1", "HOBBIES_1"],
        "cat_id": ["FOODS", "HOBBIES"],
        "store_id": ["CA_1", "CA_1"],
        "state_id": ["CA", "CA"],
        "d_1": [3, 0],
        "d_2": [0, 0],
        "d_3": [5, 2],
        "d_4": [1, 4],
    }
)

PRICES = pd.DataFrame(
    {
        "store_id": ["CA_1", "CA_1", "CA_1"],
        "item_id": ["FOODS_1_001", "FOODS_1_001", "HOBBIES_1_001"],
        "wm_yr_wk": [11101, 11102, 11102],
        "sell_price": [2.0, 1.5, 9.99],
    }
)


@pytest.fixture
def sources(tmp_path: Path) -> SourcePaths:
    """Escribe los CSV sintéticos y devuelve sus rutas."""
    paths = SourcePaths(
        sales=tmp_path / "ventas.csv",
        prices=tmp_path / "precios.csv",
        calendar=tmp_path / "calendario.csv",
    )
    SALES.to_csv(paths.sales, index=False)
    PRICES.to_csv(paths.prices, index=False)
    CALENDAR.to_csv(paths.calendar, index=False)
    return paths


@pytest.fixture
def con(sources: SourcePaths) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ya ejecutado."""
    connection = duckdb.connect()
    run_pipeline(connection, sources)
    yield connection
    connection.close()


def daily(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.sql("SELECT * FROM sales_daily ORDER BY id, date").df()


def test_sales_long_has_one_row_per_series_and_day(con: duckdb.DuckDBPyConnection) -> None:
    """El unpivot convierte 2 series x 4 días en 8 filas con las ventas correctas."""
    sales_long = con.sql("SELECT id, d, sales FROM sales_long ORDER BY id, d").df()

    assert len(sales_long) == 8
    foods = sales_long[sales_long["id"].str.startswith("FOODS")]
    assert foods["sales"].tolist() == [3, 0, 5, 1]


def test_sales_daily_trims_days_before_first_price(con: duckdb.DuckDBPyConnection) -> None:
    """La serie lanzada en la semana 11102 empieza en d_3; la otra conserva sus 4 días."""
    result = daily(con)
    rows_per_item = result.groupby("item_id")["d"].apply(list).to_dict()

    assert rows_per_item == {
        "FOODS_1_001": ["d_1", "d_2", "d_3", "d_4"],
        "HOBBIES_1_001": ["d_3", "d_4"],
    }


def test_sales_daily_keeps_real_zero_sales_after_launch(con: duckdb.DuckDBPyConnection) -> None:
    """Un cero con producto a la venta es demanda real y no se elimina."""
    result = daily(con)
    foods_d2 = result[(result["item_id"] == "FOODS_1_001") & (result["d"] == "d_2")]

    assert foods_d2["sales"].tolist() == [0]


def test_sales_daily_joins_weekly_price_and_calendar(con: duckdb.DuckDBPyConnection) -> None:
    """Cada día recibe el precio de su semana, su fecha, su evento y el SNAP de California."""
    result = daily(con)
    foods = result[result["item_id"] == "FOODS_1_001"]

    assert foods["sell_price"].tolist() == [2.0, 2.0, 1.5, 1.5]
    assert foods["date"].dt.date.tolist()[0] == date(2011, 1, 29)
    assert foods["event_name_1"].tolist()[1] == "SuperBowl"
    assert foods["snap_ca"].tolist() == [0, 0, 1, 1]
    assert result["sell_price"].notna().all()


def test_sales_daily_drops_other_states_snap_columns(con: duckdb.DuckDBPyConnection) -> None:
    """Solo se conserva el SNAP de California: los de TX y WI no aplican a CA_1."""
    columns = set(daily(con).columns)

    assert "snap_ca" in columns
    assert not {"snap_TX", "snap_WI", "state_id"} & columns


def test_run_pipeline_is_idempotent(con: duckdb.DuckDBPyConnection, sources: SourcePaths) -> None:
    """Ejecutar el pipeline dos veces deja exactamente las mismas tablas."""
    before = daily(con)

    run_pipeline(con, sources)

    pd.testing.assert_frame_equal(daily(con), before)


def test_run_pipeline_reports_missing_inputs(tmp_path: Path) -> None:
    """Sin CSV de entrada falla con un mensaje que indica el paso previo."""
    missing = SourcePaths(
        sales=tmp_path / "no.csv", prices=tmp_path / "no2.csv", calendar=tmp_path / "no3.csv"
    )

    with pytest.raises(FileNotFoundError, match="data/descargar_m5.py"):
        run_pipeline(duckdb.connect(), missing)


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_database_is_consistent() -> None:
    """Blinda las cifras de la base real: tamaño, rango de fechas, sin duplicados ni nulos."""
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        [(rows, series, first_date, last_date, null_prices)] = real.sql(
            """
            SELECT COUNT(*), COUNT(DISTINCT id), MIN(date), MAX(date),
                   COUNT(*) FILTER (WHERE sell_price IS NULL)
            FROM sales_daily
            """
        ).fetchall()
        [(duplicates,)] = real.sql(
            "SELECT COUNT(*) FROM "
            "(SELECT id, date FROM sales_daily GROUP BY ALL HAVING COUNT(*) > 1)"
        ).fetchall()

    assert (rows, series) == (4_788_267, 3049)
    assert (first_date, last_date) == (date(2011, 1, 29), date(2016, 5, 22))
    assert (null_prices, duplicates) == (0, 0)
