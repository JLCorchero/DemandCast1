"""Pruebas de la tabla sales_eda y de las 10 consultas de análisis con un mini-dataset.

El mini-dataset tiene 28 días (2011-01-29 a 2011-02-25) y el corte de la EDA en el día 21
(2011-02-18). Los días 22-28 llevan valores exagerados para detectar fugas tras el corte.

- FOODS_1_001: vende 2 cada día. Precio 1,0 las semanas 1-2 y 0,5 desde la 3 (bajada del 50 %).
- HOUSEHOLD_1_001: vende 3 cada tres días (días 1, 4, 7, ...). Precio fijo de 4,0.
- HOBBIES_1_001: se lanza en la semana 2 (día 8). Vende 1 el día 8 y 7 el día 20. Precio
  10,0 → 12,0 en la semana 3 (subida del 20 %) → 15,0 en la semana 4 (tras el corte).
- Día 15 (2011-02-12, Navidad en el calendario): ninguna serie vende → tienda cerrada.
"""

from datetime import date, timedelta

import duckdb
import pandas as pd
import pytest

from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, SourcePaths, run_pipeline
from demandcast.features.consultas_analisis import list_analysis_queries, run_analysis_query

N_DAYS = 28
FIRST_DAY = date(2011, 1, 29)  # Sábado: wday 1 en M5.
TEST_CUTOFF = date(2011, 2, 18)  # Día 21.
CLOSED_DAY = 15
WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]


def build_calendar() -> pd.DataFrame:
    days = range(1, N_DAYS + 1)
    dates = [FIRST_DAY + timedelta(days=n - 1) for n in days]
    events = {2: ("SuperBowl", "Sporting"), CLOSED_DAY: ("Christmas", "National")}
    return pd.DataFrame(
        {
            "date": [d.isoformat() for d in dates],
            "wm_yr_wk": [11101 + (n - 1) // 7 for n in days],
            "weekday": [WEEKDAYS[(n - 1) % 7] for n in days],
            "wday": [(n - 1) % 7 + 1 for n in days],
            "month": [d.month for d in dates],
            "year": [d.year for d in dates],
            "d": [f"d_{n}" for n in days],
            "event_name_1": [events.get(n, (None, None))[0] for n in days],
            "event_type_1": [events.get(n, (None, None))[1] for n in days],
            "event_name_2": [None] * N_DAYS,
            "event_type_2": [None] * N_DAYS,
            "snap_CA": [1 if n <= 10 else 0 for n in days],
            "snap_TX": [0] * N_DAYS,
            "snap_WI": [0] * N_DAYS,
        }
    )


def daily_sales(day: int, item: str) -> int:
    if day > 21:
        return 100  # Tras el corte: si aparece en algún resultado, hay fuga.
    if day == CLOSED_DAY:
        return 0
    if item == "FOODS_1_001":
        return 2
    if item == "HOUSEHOLD_1_001":
        return 3 if day % 3 == 1 else 0
    return {8: 1, 20: 7}.get(day, 0)  # HOBBIES_1_001


ITEMS = {"FOODS_1_001": "FOODS", "HOUSEHOLD_1_001": "HOUSEHOLD", "HOBBIES_1_001": "HOBBIES"}


def build_sales() -> pd.DataFrame:
    rows = []
    for item, cat in ITEMS.items():
        row = {
            "id": f"{item}_CA_1_evaluation",
            "item_id": item,
            "dept_id": f"{cat}_1",
            "cat_id": cat,
            "store_id": "CA_1",
            "state_id": "CA",
        }
        row.update({f"d_{n}": daily_sales(n, item) for n in range(1, N_DAYS + 1)})
        rows.append(row)
    return pd.DataFrame(rows)


PRICES = pd.DataFrame(
    [
        ("FOODS_1_001", 11101, 1.0),
        ("FOODS_1_001", 11102, 1.0),
        ("FOODS_1_001", 11103, 0.5),
        ("FOODS_1_001", 11104, 0.5),
        ("HOUSEHOLD_1_001", 11101, 4.0),
        ("HOUSEHOLD_1_001", 11102, 4.0),
        ("HOUSEHOLD_1_001", 11103, 4.0),
        ("HOUSEHOLD_1_001", 11104, 4.0),
        ("HOBBIES_1_001", 11102, 10.0),
        ("HOBBIES_1_001", 11103, 12.0),
        ("HOBBIES_1_001", 11104, 15.0),
    ],
    columns=["item_id", "wm_yr_wk", "sell_price"],
).assign(store_id="CA_1")


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ejecutado sobre el mini-dataset."""
    tmp = tmp_path_factory.mktemp("mini_m5")
    sources = SourcePaths(
        sales=tmp / "ventas.csv", prices=tmp / "precios.csv", calendar=tmp / "calendario.csv"
    )
    build_sales().to_csv(sources.sales, index=False)
    PRICES.to_csv(sources.prices, index=False)
    build_calendar().to_csv(sources.calendar, index=False)

    connection = duckdb.connect()
    run_pipeline(connection, sources, eda_cutoff=TEST_CUTOFF)
    yield connection
    connection.close()


def query(con: duckdb.DuckDBPyConnection, prefix: str) -> pd.DataFrame:
    """Ejecuta la consulta de análisis cuyo nombre empieza por el número dado."""
    [path] = [p for p in list_analysis_queries() if p.name.startswith(prefix)]
    return run_analysis_query(con, path)


def by(df: pd.DataFrame, **filters: object) -> pd.Series:
    """Devuelve la única fila que cumple los filtros."""
    mask = pd.Series(True, index=df.index)
    for column, value in filters.items():
        mask &= df[column] == value
    [row] = df[mask].to_dict("records")
    return pd.Series(row)


# --- sales_eda -----------------------------------------------------------------------------


def test_sales_eda_stops_at_cutoff(con: duckdb.DuckDBPyConnection) -> None:
    """Solo entran los días hasta el corte: 21 + 21 + 14 filas (HOBBIES empieza el día 8)."""
    [(rows, last_date, max_sales)] = con.sql(
        "SELECT COUNT(*), MAX(date), MAX(sales) FROM sales_eda"
    ).fetchall()

    assert (rows, last_date) == (56, TEST_CUTOFF)
    assert max_sales < 100


def test_sales_eda_flags_closed_store_days(con: duckdb.DuckDBPyConnection) -> None:
    """Un día sin ventas en ninguna serie se marca como tienda cerrada; los demás, no."""
    closed = con.sql("SELECT DISTINCT date FROM sales_eda WHERE store_closed").fetchall()

    assert closed == [(FIRST_DAY + timedelta(days=CLOSED_DAY - 1),)]


def test_there_are_ten_analysis_queries() -> None:
    """Las consultas de análisis son exactamente sql/10_* a sql/19_*."""
    names = [p.name[:2] for p in list_analysis_queries()]

    assert names == [str(n) for n in range(10, 20)]


# --- Consultas 10 a 19 ---------------------------------------------------------------------


def test_10_units_and_revenue_by_category(con: duckdb.DuckDBPyConnection) -> None:
    """FOODS: 40 uds y 34 €. HOUSEHOLD: 21 uds y 84 €. HOBBIES: 8 uds y 94 € (1×10 + 7×12)."""
    result = query(con, "10").set_index("cat_id")

    assert result.loc[["FOODS", "HOUSEHOLD", "HOBBIES"], "units"].tolist() == [40, 21, 8]
    assert result.loc[["FOODS", "HOUSEHOLD", "HOBBIES"], "revenue"].tolist() == [34, 84, 94]
    assert result["revenue_share_pct"].sum() == pytest.approx(100, abs=0.05)


def test_11_pareto_counts_items_needed_for_80pct(con: duckdb.DuckDBPyConnection) -> None:
    """Ingresos 94, 84 y 34 de 212: los dos primeros suman el 84 %, así que hacen falta 2."""
    result = query(con, "11")
    total = by(result, scope="TOTAL")

    assert (total["n_items"], total["items_for_80pct"]) == (3, 2)
    assert result["scope"].tolist()[-1] == "TOTAL"


def test_12_monthly_trend_marks_partial_months(con: duckdb.DuckDBPyConnection) -> None:
    """Enero de 2011 solo tiene 3 días, los días cerrados no cuentan y sin año anterior no
    hay variación interanual."""
    result = query(con, "12")
    foods_jan = by(result, cat_id="FOODS", year=2011, month=1)

    assert (foods_jan["n_days"], foods_jan["units"]) == (3, 6)
    # Febrero: días 4-21 (18), menos el día cerrado → 17 días abiertos y 34 unidades.
    foods_feb = by(result, cat_id="FOODS", year=2011, month=2)
    assert (foods_feb["n_days"], foods_feb["units_per_day"]) == (17, 2.0)
    assert result["units_per_day_yoy_pct"].isna().all()


def test_13_weekday_excludes_closed_days(con: duckdb.DuckDBPyConnection) -> None:
    """Sábados de FOODS: días 1 y 8 (el 15 está cerrado), media 2 e índice 1."""
    result = query(con, "13")
    foods_sat = by(result, cat_id="FOODS", weekday="Saturday")
    household_sat = by(result, cat_id="HOUSEHOLD", weekday="Saturday")

    assert (foods_sat["n_days"], foods_sat["avg_units"], foods_sat["index"]) == (2, 2.0, 1.0)
    # HOUSEHOLD: sábados 3 y 0 → 1,5; media de 20 días abiertos 21/20 = 1,05 → índice 1,429.
    assert household_sat["index"] == pytest.approx(1.429)


def test_14_events_and_closed_store(con: duckdb.DuckDBPyConnection) -> None:
    """El día cerrado prevalece sobre su evento (Navidad) y el SuperBowl cuenta como Sporting."""
    result = query(con, "14")
    foods = result[result["cat_id"] == "FOODS"].set_index("day_type")

    assert foods["n_days"].to_dict() == {"Sin evento": 19, "Sporting": 1, "Tienda cerrada": 1}
    assert foods.loc["Tienda cerrada", "index"] == 0
    assert "National" not in set(result["day_type"])


def test_14_index_is_relative_to_days_without_event(con: duckdb.DuckDBPyConnection) -> None:
    """FOODS vende 2 todos los días abiertos: el índice del SuperBowl es 1."""
    result = query(con, "14")

    assert by(result, cat_id="FOODS", day_type="Sporting")["index"] == 1.0


def test_15_snap_uplift_by_category(con: duckdb.DuckDBPyConnection) -> None:
    """HOUSEHOLD: 12/10 = 1,2 con SNAP y 9/10 = 0,9 sin él → +33,33 %. FOODS: sin efecto."""
    result = query(con, "15").set_index("cat_id")

    assert result.loc["HOUSEHOLD", "snap_uplift_pct"] == pytest.approx(33.33)
    assert result.loc["FOODS", "snap_uplift_pct"] == 0
    assert result.loc["FOODS", ["snap_days", "no_snap_days"]].tolist() == [10, 10]


def test_16_adi_cv2_classification(con: duckdb.DuckDBPyConnection) -> None:
    """FOODS: ADI 1,05, CV² 0 → smooth. HOUSEHOLD: ADI 3, CV² 0 → intermittent.
    HOBBIES: ADI 7, ventas 1 y 7 → CV² = (3/4)² = 0,5625 → lumpy."""
    result = query(con, "16")
    classes = dict(zip(result["cat_id"], result["demand_class"], strict=True))

    assert classes == {"FOODS": "smooth", "HOUSEHOLD": "intermittent", "HOBBIES": "lumpy"}


def test_17_zero_runs_with_gaps_and_islands(con: duckdb.DuckDBPyConnection) -> None:
    """HOBBIES: días 9-19 sin ventas (racha de 11) y el 21 sin ventas (racha final de 1)."""
    result = query(con, "17").set_index("cat_id")

    assert result["longest_zero_run"].to_dict() == {"FOODS": 1, "HOBBIES": 11, "HOUSEHOLD": 2}
    assert result["longest_trailing_zero_run"].to_dict() == {
        "FOODS": 0,
        "HOBBIES": 1,
        "HOUSEHOLD": 2,
    }


def test_18_price_changes_ignore_weeks_after_cutoff(con: duckdb.DuckDBPyConnection) -> None:
    """Bajada del 50 % en FOODS y subida del 20 % en HOBBIES; la de la semana 4 queda fuera."""
    result = query(con, "18").set_index("cat_id")

    assert result["n_changes"].to_dict() == {"FOODS": 1, "HOBBIES": 1, "HOUSEHOLD": 0}
    assert result.loc["FOODS", ["n_decreases", "median_abs_pct_change"]].tolist() == [1, 50.0]
    assert result.loc["HOBBIES", ["n_increases", "median_abs_pct_change"]].tolist() == [1, 20.0]
    assert result.loc["HOUSEHOLD", "pct_series_with_change"] == 0


def test_19_launches_and_history(con: duckdb.DuckDBPyConnection) -> None:
    """HOBBIES se lanza el 2011-02-05 con 14 días de historia; las demás, desde el primer día."""
    result = query(con, "19").set_index("cat_id")

    assert result["launched_later"].to_dict() == {"FOODS": 0, "HOBBIES": 1, "HOUSEHOLD": 0}
    assert result.loc["HOBBIES", "last_launch"].date() == date(2011, 2, 5)
    assert result.loc["HOBBIES", "min_history_days"] == 14


# --- Base real -----------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_analysis_queries_run_and_respect_cutoff() -> None:
    """Las 10 consultas corren sobre la base real y sales_eda acaba el 2016-01-31."""
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        [(rows, last_date, closed_days)] = real.sql(
            "SELECT COUNT(*), MAX(date), COUNT(DISTINCT date) FILTER (WHERE store_closed) "
            "FROM sales_eda"
        ).fetchall()
        results = [run_analysis_query(real, path) for path in list_analysis_queries()]

    assert (rows, last_date, closed_days) == (4_446_791, date(2016, 1, 31), 5)
    assert all(len(result) > 0 for result in results)
