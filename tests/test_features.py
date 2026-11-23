"""Pruebas de la tabla features_daily (sql/05_features.sql) con series sintéticas.

Cada test construye una sales_daily mínima a mano y aplica el SQL real sobre ella. Las series
están pensadas para calcular las cifras con lápiz y papel:
- A: a la venta del día 1 al 120, con ventas = número de día (1, 2, ..., 120), salvo el día 40
  (tienda cerrada, ventas 0). Precio 2,0 salvo la semana 3 (2,5).
- B: acompaña a A. Vende 1 cada día salvo el día 40: el día 40 la tienda entera vende 0, así que
  es el único día store_closed.
- C: lanzada el día 10, ventas = 100 + día (0 el día 40), y SIN fila el día 50 (un hueco).
Día 1 = 2011-01-29, como d_1 de M5.
"""

from collections.abc import Callable
from datetime import date, timedelta
from math import sqrt
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from mini_dataset import write_mini_dataset

from demandcast.features.cargar_duckdb import (
    DEFAULT_DB_PATH,
    DEFAULT_SQL_DIR,
    PIPELINE_QUERIES,
    run_pipeline,
)

START = date(2011, 1, 29)
N_DAYS = 120
CLOSED_DAY = 40
FIRST_WEEK = 11101
SALES_FEATURES = [
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_49",
    "lag_56",
    "rmean_7_lag28",
    "rmean_28_lag28",
    "rmean_56_lag28",
    "rstd_28_lag28",
]


def day(n: int) -> date:
    """Fecha del día número n (1 = 2011-01-29)."""
    return START + timedelta(days=n - 1)


def week_index(n: int) -> int:
    """Semana Walmart (1, 2, ...) a la que pertenece el día n: bloques de 7 días."""
    return (n - 1) // 7 + 1


def make_row(
    series_id: str,
    n: int,
    sales: int,
    price: float = 2.0,
    wm_yr_wk: int | None = None,
    event_name_1: str | None = None,
    event_name_2: str | None = None,
) -> dict:
    """Una fila de sales_daily con todas sus columnas."""
    current = day(n)
    return {
        "id": series_id,
        "item_id": series_id,
        "dept_id": "DEPT",
        "cat_id": "CAT",
        "store_id": "CA_1",
        "date": pd.Timestamp(current),
        "d": f"d_{n}",
        "wm_yr_wk": wm_yr_wk if wm_yr_wk is not None else FIRST_WEEK + week_index(n) - 1,
        "weekday": current.strftime("%A"),
        "wday": (n - 1) % 7 + 1,
        "month": current.month,
        "year": current.year,
        "event_name_1": event_name_1,
        "event_type_1": "Cultural" if event_name_1 else None,
        "event_name_2": event_name_2,
        "event_type_2": "Religious" if event_name_2 else None,
        "snap_ca": n % 2,
        "sell_price": price,
        "sales": sales,
    }


def build_rows(a_sales: Callable[[int], int] | None = None) -> list[dict]:
    """Filas de las series A, B y C; a_sales sustituye las ventas de A (para los tests de fuga)."""
    a_sales = a_sales or (lambda n: 0 if n == CLOSED_DAY else n)
    rows = []
    for n in range(1, N_DAYS + 1):
        price_a = 2.5 if week_index(n) == 3 else 2.0
        event_1, event_2 = (
            ("Holiday", None) if n == 5 else (None, "Easter") if n == 6 else (None, None)
        )
        rows.append(
            make_row("A", n, a_sales(n), price_a, event_name_1=event_1, event_name_2=event_2)
        )
        rows.append(make_row("B", n, 0 if n == CLOSED_DAY else 1))
        if n >= 10 and n != 50:
            rows.append(make_row("C", n, 0 if n == CLOSED_DAY else 100 + n))
    return rows


def create_sales_daily(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    """Crea sales_daily con los tipos de la tabla real."""
    con.register("sales_frame", pd.DataFrame(rows))
    con.execute(
        """
        CREATE OR REPLACE TABLE sales_daily AS
        SELECT id, item_id, dept_id, cat_id, store_id, date::DATE AS date, d,
               wm_yr_wk::INTEGER AS wm_yr_wk, weekday, wday::TINYINT AS wday,
               month::TINYINT AS month, year::SMALLINT AS year, event_name_1, event_type_1,
               event_name_2, event_type_2, snap_ca::TINYINT AS snap_ca,
               sell_price::DOUBLE AS sell_price, sales::INTEGER AS sales
        FROM sales_frame
        """
    )
    con.unregister("sales_frame")
    # sql/05 reparte sales_daily + future_days; sin días futuros, future_days va vacía.
    con.execute(
        """
        CREATE OR REPLACE TABLE future_days AS
        SELECT id, item_id, dept_id, cat_id, store_id, date, d, wm_yr_wk, wday, month, year,
               event_name_1, event_type_1, event_name_2, event_type_2, snap_ca, sell_price
        FROM sales_daily
        WHERE FALSE
        """
    )


def build_features(rows: list[dict]) -> pd.DataFrame:
    """Aplica sql/05_features.sql sobre las filas dadas y devuelve features_daily."""
    with duckdb.connect() as con:
        create_sales_daily(con, rows)
        con.execute((DEFAULT_SQL_DIR / "05_features.sql").read_text(encoding="utf-8"))
        return con.sql("SELECT * FROM features_daily ORDER BY id, date").df()


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    """features_daily de las series A, B y C."""
    return build_features(build_rows())


def at(frame: pd.DataFrame, series_id: str, n: int) -> pd.Series:
    """La fila de la serie en el día n."""
    selected = frame[(frame["id"] == series_id) & (frame["date"] == pd.Timestamp(day(n)))]
    assert len(selected) == 1, f"{series_id} debe tener una fila el día {n}"
    return selected.iloc[0]


# --- Lags y medias ---------------------------------------------------------------------------


def test_lags_and_rolling_features_by_hand(features: pd.DataFrame) -> None:
    """Serie A el día 100 (ventas = número de día). Las ventanas acaban en el día 72 (= 100 − 28):
    - lag_28 = A[72] = 72 · lag_35 = A[65] · lag_42 = A[58] · lag_49 = A[51] · lag_56 = A[44].
    - rmean_7_lag28 = media de los días 66..72 = (66 + 72) / 2 = 69.
    - rmean_28_lag28 = media de los días 45..72 = (45 + 72) / 2 = 58,5.
    - rstd_28_lag28 = desviación muestral de 28 enteros consecutivos: n(n + 1)/12 = 28·29/12
      de varianza → sqrt(67,6667) ≈ 8,2260."""
    row = at(features, "A", 100)

    assert [row[f"lag_{n}"] for n in (28, 35, 42, 49, 56)] == [72, 65, 58, 51, 44]
    assert row["rmean_7_lag28"] == pytest.approx(69.0)
    assert row["rmean_28_lag28"] == pytest.approx(58.5)
    assert row["rstd_28_lag28"] == pytest.approx(sqrt(28 * 29 / 12))


def test_start_of_series_has_null_or_partial_windows(features: pd.DataFrame) -> None:
    """Serie A el día 30 (ventas = número de día):
    - lag_28 = A[2] = 2 y lag_35 = NULL (el día −5 no existe).
    - rmean_7_lag28 mira los días −4..2: solo existen 1 y 2, media (1 + 2) / 2 = 1,5.
    - rstd_28_lag28 con solo 2 valores (1 y 2): desviación muestral = sqrt(0,5).
    El día 20 no tiene ningún dato 28 días atrás (el día −8): lag, media y desviación son NULL."""
    row = at(features, "A", 30)
    assert row["lag_28"] == 2
    assert pd.isna(row["lag_35"])
    assert row["rmean_7_lag28"] == pytest.approx(1.5)
    assert row["rstd_28_lag28"] == pytest.approx(sqrt(0.5))

    early = at(features, "A", 20)
    assert pd.isna(early["lag_28"]) and pd.isna(early["rmean_7_lag28"])
    assert pd.isna(early["rstd_28_lag28"])


def test_one_value_window_has_no_standard_deviation(features: pd.DataFrame) -> None:
    """El día 29, la ventana de 28 días acaba en el día 1: un solo valor → media 1, sin
    desviación muestral (hace falta al menos 2)."""
    row = at(features, "A", 29)

    assert row["rmean_28_lag28"] == pytest.approx(1.0)
    assert pd.isna(row["rstd_28_lag28"])


def test_lags_are_defined_by_date_not_by_row_position(features: pd.DataFrame) -> None:
    """La serie C no tiene fila el día 50 (ventas = 100 + día). Por fecha:
    - el día 78 (78 − 28 = 50) → lag_28 NULL: ese día no existe. Con un LAG por filas daría
      C[49] = 149, desplazado por el hueco.
    - el día 79 → lag_28 = C[51] = 151.
    - rmean_7_lag28 el día 78 mira los días 44..50: existen 44..49, media (144 + 149)/2 = 146,5."""
    assert pd.isna(at(features, "C", 78)["lag_28"])
    assert at(features, "C", 79)["lag_28"] == 151
    assert at(features, "C", 78)["rmean_7_lag28"] == pytest.approx(146.5)


# --- Tienda cerrada --------------------------------------------------------------------------


def test_store_closed_marks_only_days_with_zero_store_sales(features: pd.DataFrame) -> None:
    """El día 40 todas las series venden 0 → store_closed. Los demás días no. La fila se conserva
    con sus ventas (0)."""
    closed = features[features["store_closed"]]

    assert set(pd.to_datetime(closed["date"])) == {pd.Timestamp(day(CLOSED_DAY))}
    assert set(closed["id"]) == {"A", "B", "C"}
    assert at(features, "A", CLOSED_DAY)["sales"] == 0


def test_closed_days_count_as_null_in_lags_and_means(features: pd.DataFrame) -> None:
    """El día de tienda cerrada (40) cuenta como NULL, no como un 0 de demanda:
    - lag_28 del día 68 (68 − 28 = 40) → NULL; lag_35 del día 75 → NULL.
    - rmean_56_lag28 del día 100 mira los días 17..72, que incluyen el 40. Suma de 17..72 =
      (17 + 72)·56/2 = 2492; el día 40 vale 40 si fuera normal pero está cerrado (0), así que
      la suma de los 55 días abiertos es 2492 − 40 = 2452 y la media 2452/55 ≈ 44,582
      (contar el cero daría 2452/56 ≈ 43,786)."""
    assert pd.isna(at(features, "A", 68)["lag_28"])
    assert pd.isna(at(features, "A", 75)["lag_35"])
    assert at(features, "A", 100)["rmean_56_lag28"] == pytest.approx(2452 / 55)


# --- Sin fuga temporal -----------------------------------------------------------------------


@pytest.mark.parametrize("t", [60, 100, 120])
def test_future_sales_never_change_the_sales_features(features: pd.DataFrame, t: int) -> None:
    """Se cambian las ventas de A en todas las fechas posteriores a t − 28 (a 999) y las features
    de ventas de la fila t no se alteran. Como prueba de que el cambio sí es visible, la fila
    t + 28 (cuyo lag_28 es A[t]) sí cambia cuando cabe en los datos."""
    altered = build_features(
        build_rows(lambda n: 999 if n > t - 28 else (0 if n == CLOSED_DAY else n))
    )

    before = at(features, "A", t)[SALES_FEATURES]
    after = at(altered, "A", t)[SALES_FEATURES]
    pd.testing.assert_series_equal(before, after, check_names=False)

    if t + 28 <= N_DAYS:
        assert at(altered, "A", t + 28)["lag_28"] == 999


# --- Precio, calendario y antigüedad ---------------------------------------------------------


def test_price_change_and_relative_max_by_hand(features: pd.DataFrame) -> None:
    """Precios de A por semana: 2,0 · 2,0 · 2,5 · 2,0 · 2,0...
    - Primera semana (día 3): price_change_pct NULL y price_rel_max 1,0.
    - Semana 2 (día 10): sin cambio (2,0 → 2,0) → 0 %.
    - Semana 3 (día 17): 2,5 / 2,0 − 1 = +25 % y price_rel_max 2,5/2,5 = 1,0.
    - Semana 4 (día 24): 2,0 / 2,5 − 1 = −20 % y price_rel_max 2,0/2,5 = 0,8."""
    assert pd.isna(at(features, "A", 3)["price_change_pct"])
    assert at(features, "A", 3)["price_rel_max"] == pytest.approx(1.0)
    assert at(features, "A", 10)["price_change_pct"] == pytest.approx(0.0)
    assert at(features, "A", 17)["price_change_pct"] == pytest.approx(25.0)
    assert at(features, "A", 17)["price_rel_max"] == pytest.approx(1.0)
    assert at(features, "A", 24)["price_change_pct"] == pytest.approx(-20.0)
    assert at(features, "A", 24)["price_rel_max"] == pytest.approx(0.8)
    assert at(features, "A", 24)["sell_price"] == pytest.approx(2.0)


def test_price_change_compares_with_previous_week_across_a_walmart_year_change() -> None:
    """Las semanas Walmart cambian de año con un salto (11152 → 11201). El cambio se mide frente a
    la semana anterior que existe en la serie, no frente a wm_yr_wk − 1 (11200, que no existe):
    precios 2,0 · 2,0 · 3,0 → en la semana 11201 el cambio es 3/2 − 1 = +50 %, no NULL."""
    rows = [
        make_row("Y", n, 1, price, wm_yr_wk=week)
        for n, price, week in [(1, 2.0, 11151), (8, 2.0, 11152), (15, 3.0, 11201)]
    ]

    result = build_features(rows)

    assert pd.isna(at(result, "Y", 1)["price_change_pct"])
    assert at(result, "Y", 8)["price_change_pct"] == pytest.approx(0.0)
    assert at(result, "Y", 15)["price_change_pct"] == pytest.approx(50.0)


def test_days_since_launch(features: pd.DataFrame) -> None:
    """A se lanza el día 1: el día 100 lleva 99 días. C se lanza el día 10 (0 ese día) y el día
    20 lleva 10."""
    assert at(features, "A", 1)["days_since_launch"] == 0
    assert at(features, "A", 100)["days_since_launch"] == 99
    assert at(features, "C", 10)["days_since_launch"] == 0
    assert at(features, "C", 20)["days_since_launch"] == 10


def test_calendar_columns(features: pd.DataFrame) -> None:
    """Día 1 = sábado 2011-01-29 (semana ISO 4); día 3 = lunes 31-ene (semana ISO 5) y día 4 =
    1-feb. is_event: evento 1 el día 5, solo evento 2 el día 6 y ninguno el día 7."""
    assert at(features, "A", 1)["week_of_year"] == 4
    assert at(features, "A", 3)["week_of_year"] == 5
    assert at(features, "A", 3)["day_of_month"] == 31
    assert at(features, "A", 4)["day_of_month"] == 1
    assert at(features, "A", 5)["is_event"]
    assert at(features, "A", 5)["event_name_1"] == "Holiday"
    assert at(features, "A", 6)["is_event"]
    assert not at(features, "A", 7)["is_event"]
    assert at(features, "A", 2)["snap_ca"] == 0 and at(features, "A", 3)["snap_ca"] == 1


# --- Estructura ------------------------------------------------------------------------------


def test_one_row_per_series_and_day_with_the_same_rows_as_sales_daily(
    features: pd.DataFrame,
) -> None:
    """Mismas filas que sales_daily (A y B: 120 días; C: 111 días desde el 10 menos el 50 = 110)
    y sin claves (id, date) duplicadas."""
    assert len(features) == 120 + 120 + 110
    assert not features.duplicated(["id", "date"]).any()


def test_pipeline_builds_features_daily_after_sales_daily(tmp_path: Path) -> None:
    """features_daily forma parte del pipeline de carga y, sobre el mini-dataset, tiene una fila
    por cada fila de sales_daily."""
    assert PIPELINE_QUERIES[-1] == "05_features.sql"

    with duckdb.connect() as con:
        run_pipeline(con, write_mini_dataset(tmp_path))
        [(daily_rows, feature_rows, duplicates)] = con.sql(
            """
            SELECT (SELECT COUNT(*) FROM sales_daily), (SELECT COUNT(*) FROM features_daily),
                   (SELECT COUNT(*) FROM (SELECT id, date FROM features_daily GROUP BY ALL
                                          HAVING COUNT(*) > 1))
            """
        ).fetchall()

    assert feature_rows == daily_rows
    assert duplicates == 0


# --- Base real -------------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_features_daily_is_consistent() -> None:
    """Con los datos reales: mismas filas que sales_daily, sin duplicados, como mucho 5 días de
    tienda cerrada por serie (los 25/12 de 2011-2015) y lag_28 = ventas de 28 días antes."""
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        tables = {name for (name,) in real.sql("SELECT table_name FROM duckdb_tables()").fetchall()}
        if "features_daily" not in tables:
            pytest.skip(
                "features_daily no construida: ejecuta python -m demandcast.features.cargar_duckdb."
            )
        [(rows, daily_rows, duplicates, max_closed)] = real.sql(
            """
            SELECT (SELECT COUNT(*) FROM features_daily),
                   (SELECT COUNT(*) FROM sales_daily),
                   (SELECT COUNT(*) FROM (SELECT id, date FROM features_daily GROUP BY ALL
                                          HAVING COUNT(*) > 1)),
                   (SELECT MAX(closed) FROM (SELECT COUNT(*) FILTER (WHERE store_closed) AS closed
                                             FROM features_daily GROUP BY id))
            """
        ).fetchall()
        # Cada lag_28 debe ser la venta de hace 28 días de la misma serie (NULL si ese día no
        # existe o era de tienda cerrada).
        [(mismatches,)] = real.sql(
            """
            SELECT COUNT(*)
            FROM features_daily AS f
            LEFT JOIN features_daily AS past
                ON past.id = f.id AND past.date = f.date - INTERVAL 28 DAYS
            WHERE f.lag_28 IS DISTINCT FROM
                CASE WHEN past.store_closed THEN NULL ELSE past.sales END
            """
        ).fetchall()

    assert rows == daily_rows == 4_788_267
    assert duplicates == 0
    assert max_closed <= 5
    assert mismatches == 0
