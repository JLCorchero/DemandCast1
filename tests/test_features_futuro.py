"""Pruebas de las features del futuro (tarea 5.1): future_days y future_features (sql/05 y
sql/06), build_future_dataset (sql/21 con la vista target_days) y la ausencia de fugas temporales.

Mini-dataset de `mini_dataset.py`: ventas hasta d_1941 (2016-05-22), calendario y precios hasta
d_1969. Cifras a mano (d_1942 = 2016-05-23 lunes; d_1941 = domingo):
- Semana Walmart 11378 = d_1940 (sábado) a d_1946; la 11379 empieza en d_1947 (sábado).
- FOODS_1_001: precio 2,0 hasta la semana 11378 y 1,5 desde la 11379 (-25 %).
- HOUSEHOLD_1_001: 2,0 y luego 2,5 (+25 %). FOODS_2_001 (lanzada d_1842): 5,0 siempre.
- d_1950: evento "FutureEvent" y SNAP.
Ventas de FOODS_1_001 en esta batería: 2 cada día, salvo d_1935 = 7, d_1938 = 0 y d_1941 = 5.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from mini_dataset import (
    CALENDAR_DAYS,
    FIRST_DAY,
    N_DAYS,
    build_calendar,
    build_prices,
    build_sales,
    write_mini_dataset,
)
from pandas.testing import assert_frame_equal

from demandcast.features.cargar_duckdb import SourcePaths, run_pipeline
from demandcast.features.features_origen import (
    build_future_dataset,
    build_origin_dataset,
    training_origins,
)

FOODS = "FOODS_1_001_CA_1_evaluation"
HOUSEHOLD = "HOUSEHOLD_1_001_CA_1_evaluation"
LATE = "FOODS_2_001_CA_1_evaluation"
ORIGIN = pd.Timestamp("2016-05-22")  # d_1941
FIRST_FUTURE = pd.Timestamp("2016-05-23")  # d_1942
LAST_FUTURE = pd.Timestamp("2016-06-19")  # d_1969
SALES_COLUMNS = [
    "last_sales",
    "mean_7",
    "mean_28",
    "mean_56",
    "std_28",
    "zero_share_28",
    "days_since_last_sale",
    "history_days",
    "same_wday_last",
    "same_wday_mean_4",
]


def d_date(n: int) -> pd.Timestamp:
    """Fecha del día M5 d_n."""
    return pd.Timestamp(FIRST_DAY) + pd.Timedelta(days=n - 1)


def write_sources(
    tmp_path: Path, *, extra_sales: int | None = None, truncate: bool = False
) -> SourcePaths:
    """Mini-dataset con las ventas de FOODS_1_001 de esta batería.

    extra_sales: añade ventas (ese valor) en d_1942..d_1969 a todas las series (fuga a propósito).
    truncate: recorta calendario y precios a d_1941 (el mini-dataset de antes de la 5.1).
    """
    sources = write_mini_dataset(tmp_path)
    sales = build_sales()
    row = sales["id"] == FOODS
    sales.loc[row, "d_1935"] = 7
    sales.loc[row, "d_1938"] = 0
    sales.loc[row, "d_1941"] = 5
    if extra_sales is not None:
        for n in range(N_DAYS + 1, CALENDAR_DAYS + 1):
            sales[f"d_{n}"] = extra_sales
    sales.to_csv(sources.sales, index=False)
    if truncate:
        build_calendar().iloc[:N_DAYS].to_csv(sources.calendar, index=False)
        prices = build_prices()
        last_week = int(build_calendar().iloc[N_DAYS - 1]["wm_yr_wk"])
        prices[prices["wm_yr_wk"] <= last_week].to_csv(sources.prices, index=False)
    return sources


def build_db(tmp_path: Path, **kwargs) -> duckdb.DuckDBPyConnection:
    tmp_path.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    run_pipeline(con, write_sources(tmp_path, **kwargs))
    return con


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory):
    connection = build_db(tmp_path_factory.mktemp("futuro"))
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def future(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.sql("SELECT * FROM future_features ORDER BY id, date").df()


@pytest.fixture(scope="module")
def dataset(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return build_future_dataset(con)


def at(frame: pd.DataFrame, series_id: str, day: pd.Timestamp, column: str = "date"):
    rows = frame[(frame["id"] == series_id) & (frame[column] == day)]
    assert len(rows) == 1, f"{series_id} {day}: {len(rows)} filas"
    return rows.iloc[0]


# --- future_features --------------------------------------------------------------------------


def test_future_features_has_28_days_per_launched_series(future: pd.DataFrame) -> None:
    """3 series lanzadas x 28 días = 84 filas, d_1942-d_1969, sin duplicados."""
    assert len(future) == 3 * 28
    assert not future.duplicated(["id", "date"]).any()
    assert future["date"].min() == FIRST_FUTURE
    assert future["date"].max() == LAST_FUTURE
    assert future.groupby("id")["date"].nunique().eq(28).all()


def test_future_features_has_no_sales_no_closed_store_and_no_null_price(
    future: pd.DataFrame,
) -> None:
    assert future["sales"].isna().all()
    assert not future["store_closed"].any()
    assert future["sell_price"].notna().all()


def test_price_change_in_the_first_full_future_week(future: pd.DataFrame) -> None:
    """d_1947 abre la semana 11379: FOODS 1,5 frente a 2,0 = -25 %; HOUSEHOLD 2,5 frente a 2,0 =
    +25 %; la tardía sigue en 5,0 (0 %). Los días de la semana 11378 (d_1942-d_1946) no cambian."""
    assert at(future, FOODS, d_date(1947))["price_change_pct"] == pytest.approx(-25.0)
    assert at(future, HOUSEHOLD, d_date(1947))["price_change_pct"] == pytest.approx(25.0)
    assert at(future, LATE, d_date(1947))["price_change_pct"] == pytest.approx(0.0)
    assert at(future, FOODS, d_date(1942))["price_change_pct"] == pytest.approx(0.0)
    assert at(future, FOODS, d_date(1946))["price_change_pct"] == pytest.approx(0.0)
    # El cambio dura toda la semana 11379 (d_1947-d_1953) y la 11380 (d_1954) ya no cambia.
    assert at(future, FOODS, d_date(1953))["price_change_pct"] == pytest.approx(-25.0)
    assert at(future, FOODS, d_date(1954))["price_change_pct"] == pytest.approx(0.0)


def test_price_rel_max_includes_the_history(future: pd.DataFrame) -> None:
    """El máximo de FOODS hasta d_1947 sigue siendo 2,0 (de la historia): 1,5 / 2,0 = 0,75, y
    d_1942 = 1,0. HOUSEHOLD sube a 2,5 y es su propio máximo: 1,0."""
    assert at(future, FOODS, d_date(1942))["price_rel_max"] == pytest.approx(1.0)
    assert at(future, FOODS, d_date(1947))["price_rel_max"] == pytest.approx(0.75)
    assert at(future, HOUSEHOLD, d_date(1947))["price_rel_max"] == pytest.approx(1.0)
    assert at(future, HOUSEHOLD, d_date(1942))["price_rel_max"] == pytest.approx(1.0)


def test_days_since_launch_continues_the_series_count(future: pd.DataFrame) -> None:
    """d_1 es el día 0: d_1942 = 1941 días. La tardía se lanza en d_1842: d_1942 = 100."""
    assert at(future, FOODS, d_date(1942))["days_since_launch"] == 1941
    assert at(future, FOODS, d_date(1969))["days_since_launch"] == 1968
    assert at(future, LATE, d_date(1942))["days_since_launch"] == 100


def test_snap_and_event_of_a_future_day(future: pd.DataFrame) -> None:
    marked = at(future, FOODS, d_date(1950))
    assert marked["snap_ca"] == 1
    assert marked["event_name_1"] == "FutureEvent"
    assert marked["event_type_1"] == "Cultural"
    assert marked["is_event"]
    other = at(future, FOODS, d_date(1949))
    assert other["snap_ca"] == 0
    assert pd.isna(other["event_name_1"])
    assert not other["is_event"]
    # d_1950 = 2016-05-31 (martes, wday 4 con sábado = 1): calendario derivado de la fecha.
    assert marked["wday"] == (1950 - 1) % 7 + 1
    assert (marked["month"], marked["day_of_month"]) == (5, 31)


def test_features_daily_does_not_change_when_the_calendar_is_extended(tmp_path: Path) -> None:
    """features_daily con calendario y precios hasta d_1969 es idéntica (EXCEPT en los dos
    sentidos y mismas filas) a la del mini-dataset recortado a d_1941; sin fechas > d_1941."""
    with (
        build_db(tmp_path / "ampliado") as extended,
        build_db(tmp_path / "recortado", truncate=True) as cut,
    ):
        [(extended_rows, last_date)] = extended.sql(
            "SELECT COUNT(*), MAX(date) FROM features_daily"
        ).fetchall()
        [(cut_rows, cut_future)] = cut.sql(
            "SELECT COUNT(*), (SELECT COUNT(*) FROM future_features) FROM features_daily"
        ).fetchall()
        cut_frame = cut.sql("SELECT * FROM features_daily ORDER BY id, date").df()
        extended_frame = extended.sql("SELECT * FROM features_daily ORDER BY id, date").df()

    assert extended_rows == cut_rows == 2 * N_DAYS + (N_DAYS - 1841)
    assert pd.Timestamp(last_date) == ORIGIN
    assert cut_future == 0  # sin calendario futuro no hay filas futuras
    assert_frame_equal(extended_frame, cut_frame)


# --- build_future_dataset ---------------------------------------------------------------------


def test_future_dataset_has_the_same_columns_and_dtypes_as_the_origin_dataset(
    con: duckdb.DuckDBPyConnection, dataset: pd.DataFrame
) -> None:
    reference = build_origin_dataset(con, [date(2016, 4, 24)])
    assert list(dataset.columns) == list(reference.columns)
    assert {c: str(t) for c, t in dataset.dtypes.items()} == {
        c: str(t) for c, t in reference.dtypes.items()
    }


def test_future_dataset_origin_horizon_and_empty_sales(dataset: pd.DataFrame) -> None:
    assert len(dataset) == 3 * 28
    assert (dataset["origin"] == ORIGIN).all()  # leído de sales_daily
    assert sorted(dataset["h"].unique()) == list(range(1, 29))
    assert (dataset["date"] == dataset["origin"] + pd.to_timedelta(dataset["h"], unit="D")).all()
    assert dataset["sales"].isna().all()
    assert not dataset["store_closed"].any()
    # Sin nulos en covariables ni en features de ventas (las series tienen historia).
    covariates = ["sell_price", "price_change_pct", "price_rel_max", "days_since_launch", "wday"]
    assert dataset[covariates + SALES_COLUMNS[:2]].notna().all().all()


def test_future_dataset_sales_features_by_hand(dataset: pd.DataFrame) -> None:
    """FOODS_1_001: d_1935 = 7, d_1938 = 0, d_1941 = 5, el resto 2. Ventana de 7 días
    (d_1935-d_1941): 7+2+2+0+2+2+5 = 20 -> 20/7; ventana de 28: 56 + 5 + 3 - 2 = 62 -> 62/28."""
    first = at(dataset, FOODS, d_date(1942))  # h = 1: ancla d_1935
    assert first["h"] == 1
    assert first["last_sales"] == 5
    assert first["mean_7"] == pytest.approx(20 / 7)
    assert first["mean_28"] == pytest.approx(62 / 28)
    assert first["zero_share_28"] == pytest.approx(1 / 28)
    assert first["days_since_last_sale"] == 0
    assert first["history_days"] == 1941
    assert first["same_wday_last"] == 7
    assert first["same_wday_mean_4"] == pytest.approx((7 + 2 + 2 + 2) / 4)
    # h = 8: la misma ancla (d_1935 = origen - 6) -> mismo valor del naive estacional.
    assert at(dataset, FOODS, d_date(1949))["same_wday_last"] == 7
    # h = 2: ancla d_1936 = 2; h = 5: ancla d_1939 = 2; h = 7: ancla d_1941 = 5.
    assert at(dataset, FOODS, d_date(1943))["same_wday_last"] == 2
    assert at(dataset, FOODS, d_date(1948))["same_wday_last"] == 5
    # Covariables del día objetivo, de future_features.
    assert at(dataset, FOODS, d_date(1947))["sell_price"] == pytest.approx(1.5)
    assert at(dataset, FOODS, d_date(1947))["price_change_pct"] == pytest.approx(-25.0, rel=1e-5)


def test_future_dataset_accepts_a_subset_of_series(con: duckdb.DuckDBPyConnection) -> None:
    subset = build_future_dataset(con, ids=[HOUSEHOLD])
    assert subset["id"].unique().tolist() == [HOUSEHOLD]
    assert len(subset) == 28
    with pytest.raises(ValueError, match="vacío"):
        build_future_dataset(con, ids=[])
    with pytest.raises(ValueError, match="duplicadas"):
        build_future_dataset(con, ids=[FOODS, FOODS])


def test_future_dataset_requires_future_features() -> None:
    with duckdb.connect() as empty:
        empty.execute("CREATE TABLE sales_daily AS SELECT 1 AS x")
        empty.execute("CREATE TABLE features_daily AS SELECT 1 AS x")
        with pytest.raises(ValueError, match="future_features"):
            build_future_dataset(empty)


def test_origin_dataset_is_unchanged_for_backtesting_origins(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """build_origin_dataset sigue sin ver future_features: con el origen d_1941 devuelve 0
    filas (sus objetivos no están en features_daily) y con orígenes anteriores, 28 por serie."""
    assert build_origin_dataset(con, [ORIGIN]).empty
    frame = build_origin_dataset(con, [date(2016, 4, 24)])
    assert len(frame) == 3 * 28
    assert frame["date"].max() == ORIGIN


# --- No-fuga ----------------------------------------------------------------------------------


def test_sales_after_the_origin_never_change_the_features(tmp_path: Path) -> None:
    """Pipeline completo con ventas 999 en d_1942-d_1969 de todas las series (fuga a propósito):
    - features_daily hasta d_1941 es idéntica a la limpia (lags y medias solo miran atrás);
    - build_origin_dataset con orígenes de entrenamiento (varios a la vez) no cambia;
    - con origen d_1941, las features de ventas y las covariables coinciden con las de
      build_future_dataset en la base limpia (solo `sales`, el objetivo, difiere)."""
    with (
        build_db(tmp_path / "limpia") as clean,
        build_db(tmp_path / "sucia", extra_sales=999) as dirty,
    ):
        clean_daily = clean.sql("SELECT * FROM features_daily ORDER BY id, date").df()
        dirty_daily = dirty.sql(
            "SELECT * FROM features_daily WHERE date <= '2016-05-22' ORDER BY id, date"
        ).df()
        assert_frame_equal(dirty_daily, clean_daily)

        origins = training_origins(ORIGIN, n_origins=4)  # d_1913 hacia atrás, semanales
        assert_frame_equal(
            build_origin_dataset(dirty, origins), build_origin_dataset(clean, origins)
        )

        dirty_at_origin = build_origin_dataset(dirty, [ORIGIN])
        clean_future = build_future_dataset(clean)
        assert len(dirty_at_origin) == len(clean_future) == 3 * 28
        assert (dirty_at_origin["sales"] == 999).all()
        assert_frame_equal(
            dirty_at_origin.drop(columns="sales").reset_index(drop=True),
            clean_future.drop(columns="sales").reset_index(drop=True),
            check_categorical=False,
        )


def test_future_rows_in_features_daily_are_not_used(con: duckdb.DuckDBPyConnection) -> None:
    """Si features_daily trajera filas de después del origen (sales = 999), build_future_dataset
    no cambia: ni las usa como objetivo (no duplica filas) ni entran en las features de ventas."""
    expected = build_future_dataset(con)
    con.execute("CREATE OR REPLACE TABLE backup_features AS SELECT * FROM features_daily")
    try:
        con.execute(
            """
            INSERT INTO features_daily BY NAME
            SELECT * EXCLUDE (sales), 999 AS sales FROM future_features
            """
        )
        contaminated = build_future_dataset(con)
    finally:
        con.execute("CREATE OR REPLACE TABLE features_daily AS SELECT * FROM backup_features")
        con.execute("DROP TABLE backup_features")
    assert_frame_equal(contaminated, expected)
