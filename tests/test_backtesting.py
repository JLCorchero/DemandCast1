"""Pruebas de los splits temporales del backtesting con un mini-dataset sintético.

El calendario replica al real: d_1 = 2011-01-29 y 1.941 días consecutivos, así que
las ventanas d_1829..d_1941 caen en las mismas fechas verificadas de M5 y los tests
blindan el aviso de MEMORY (d_1829 es el 2016-01-31, no el 2016-02-28 de la
propuesta errónea).

Series del mini-dataset:
- FOODS_1_001 y HOUSEHOLD_1_001: a la venta desde d_1. FOODS_1_001 lleva además tres
  días a 0 tras su lanzamiento (ZERO_DAYS), porque en M5 más de la mitad de las filas
  son ceros y el split tiene que dejarlas pasar sin filtrarlas ni tocarlas.
- FOODS_2_001: se lanza la semana del d_1842 (2016-02-13), dentro del horizonte de W1.
  Antes de su lanzamiento tiene ventas anotadas pero ningún precio: el recorte del
  pipeline elimina esas filas lleven las ventas que lleven. Reproduce el caso real de
  la única serie nueva tras el corte (FOODS_3_595, también de FOODS y también con 16
  días de reales en W1).
"""

from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demandcast.evaluation.backtesting import (
    BACKTEST_WINDOWS,
    HORIZON_DAYS,
    BacktestWindow,
    WindowDates,
    resolve_window_dates,
    split_by_origin,
    split_window,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, SourcePaths, run_pipeline

N_DAYS = 1941  # d_1..d_1941, como las ventas reales.
FIRST_DAY = date(2011, 1, 29)  # d_1 en M5: sábado.
FIRST_WEEK = 11101  # Semana Walmart de d_1, numeración tipo M5.
WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
ALWAYS_ON_ITEMS = ("FOODS_1_001_CA_1_evaluation", "HOUSEHOLD_1_001_CA_1_evaluation")
LATE_ITEM = "FOODS_2_001_CA_1_evaluation"
LATE_LAUNCH_D = 1842  # Sábado 2016-02-13: primera semana con precio de la serie tardía.
# Serie con días de ventas 0 POST-lanzamiento (no confundir con los pre-precio, que
# recorta el pipeline): uno en historia profunda y los dos extremos del horizonte de W1.
ZERO_ITEM = "FOODS_1_001_CA_1_evaluation"
ZERO_DAYS = (100, 1830, 1857)

# Fechas verificadas contra raw_calendar de la base real (decisión del 2026-11-20).
VERIFIED_DATES = {
    "W1": WindowDates(date(2016, 1, 31), date(2016, 2, 1), date(2016, 2, 28)),
    "W2": WindowDates(date(2016, 2, 28), date(2016, 2, 29), date(2016, 3, 27)),
    "W3": WindowDates(date(2016, 3, 27), date(2016, 3, 28), date(2016, 4, 24)),
    "W4": WindowDates(date(2016, 4, 24), date(2016, 4, 25), date(2016, 5, 22)),
}


def week_of(day_number: int) -> int:
    """Semana Walmart que contiene el día d dado."""
    return FIRST_WEEK + (day_number - 1) // 7


def build_calendar() -> pd.DataFrame:
    """Calendario diario de d_1 a d_1941 con la fecha de inicio real de M5."""
    days = range(1, N_DAYS + 1)
    dates = [FIRST_DAY + timedelta(days=n - 1) for n in days]
    return pd.DataFrame(
        {
            "date": [d.isoformat() for d in dates],
            "wm_yr_wk": [week_of(n) for n in days],
            "weekday": [WEEKDAYS[(n - 1) % 7] for n in days],
            "wday": [(n - 1) % 7 + 1 for n in days],
            "month": [d.month for d in dates],
            "year": [d.year for d in dates],
            "d": [f"d_{n}" for n in days],
            "event_name_1": [None] * N_DAYS,
            "event_type_1": [None] * N_DAYS,
            "event_name_2": [None] * N_DAYS,
            "event_type_2": [None] * N_DAYS,
            "snap_CA": [0] * N_DAYS,
            "snap_TX": [0] * N_DAYS,
            "snap_WI": [0] * N_DAYS,
        }
    )


def build_sales() -> pd.DataFrame:
    """Ventas en ancho: una fila por serie y una columna d_n por día.

    FOODS_1_001 lleva algunos días a 0 tras su lanzamiento (ZERO_DAYS) para probar
    que el split deja pasar los ceros post-lanzamiento tal cual. FOODS_2_001 anota
    ventas desde d_1 aunque no tenga precio hasta la semana del d_1842: que sus
    filas previas lleven ventas (y no ceros) demuestra que el recorte del pipeline
    elimina filas por falta de precio, no por valor de ventas.
    """
    units = {"FOODS_1_001": 2, "HOUSEHOLD_1_001": 3, "FOODS_2_001": 1}
    rows = []
    for item, daily_units in units.items():
        cat = item.split("_")[0]
        row = {
            "id": f"{item}_CA_1_evaluation",
            "item_id": item,
            "dept_id": f"{cat}_1",
            "cat_id": cat,
            "store_id": "CA_1",
            "state_id": "CA",
        }
        sales_by_day = {f"d_{n}": daily_units for n in range(1, N_DAYS + 1)}
        if item == "FOODS_1_001":
            sales_by_day.update({f"d_{n}": 0 for n in ZERO_DAYS})
        row.update(sales_by_day)
        rows.append(row)
    return pd.DataFrame(rows)


def build_prices() -> pd.DataFrame:
    """Precios semanales: completas desde la semana 1; la tardía, desde su lanzamiento."""
    last_week = week_of(N_DAYS)
    rows = [
        (item, week, 2.0)
        for item in ("FOODS_1_001", "HOUSEHOLD_1_001")
        for week in range(FIRST_WEEK, last_week + 1)
    ]
    rows += [("FOODS_2_001", week, 5.0) for week in range(week_of(LATE_LAUNCH_D), last_week + 1)]
    return pd.DataFrame(rows, columns=["item_id", "wm_yr_wk", "sell_price"]).assign(store_id="CA_1")


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ejecutado sobre el mini-dataset."""
    tmp = tmp_path_factory.mktemp("mini_backtest")
    sources = SourcePaths(
        sales=tmp / "ventas.csv", prices=tmp / "precios.csv", calendar=tmp / "calendario.csv"
    )
    build_sales().to_csv(sources.sales, index=False)
    build_prices().to_csv(sources.prices, index=False)
    build_calendar().to_csv(sources.calendar, index=False)

    connection = duckdb.connect()
    run_pipeline(connection, sources)
    yield connection
    connection.close()


def d_number(d_value: str) -> int:
    """Parte numérica de un día d de M5: 'd_1829' -> 1829."""
    return int(d_value.removeprefix("d_"))


def day_series(df: pd.DataFrame) -> pd.Series:
    """Columna date como date de Python (DuckDB la devuelve como datetime64 de pandas)."""
    return df["date"].dt.date


def keys_of(df: pd.DataFrame) -> set[tuple[str, date]]:
    """Pares (id, fecha) de un DataFrame: la identidad de cada fila para comparar splits."""
    return set(zip(df["id"], day_series(df), strict=True))


# --- Constantes de las ventanas -------------------------------------------------------------


def test_windows_are_consecutive_and_do_not_overlap() -> None:
    """Cada horizonte son 28 días que empiezan el día siguiente a su origen y el origen
    siguiente es el fin del horizonte anterior: sin solapes ni huecos."""
    for window in BACKTEST_WINDOWS:
        assert d_number(window.horizon_start_d) == d_number(window.origin_d) + 1
        assert d_number(window.horizon_end_d) == d_number(window.origin_d) + HORIZON_DAYS

    for previous, current in pairwise(BACKTEST_WINDOWS):
        assert current.origin_d == previous.horizon_end_d

    # Juntas cubren los 112 días posteriores al corte de la EDA (d_1830..d_1941).
    first = d_number(BACKTEST_WINDOWS[0].horizon_start_d)
    last = d_number(BACKTEST_WINDOWS[-1].horizon_end_d)
    assert last - first + 1 == 4 * HORIZON_DAYS


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_resolved_dates_match_the_verified_m5_calendar(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """Las fechas resueltas contra el calendario son las verificadas de la decisión aprobada."""
    assert resolve_window_dates(con, window) == VERIFIED_DATES[window.name]


# --- Split por ventana ----------------------------------------------------------------------


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_history_never_reaches_the_predicted_days(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """No-fuga: la historia acaba en el origen y ninguna fila alcanza el primer día predicho."""
    dates = resolve_window_dates(con, window)
    history, actuals = split_window(con, window)

    assert day_series(history).max() == dates.origin
    assert (day_series(history) < day_series(actuals).min()).all()
    assert (day_series(actuals) > dates.origin).all()
    assert (day_series(actuals) <= dates.horizon_end).all()


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_actuals_are_28_days_starting_after_origin(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """Los reales son 28 días consecutivos desde el día siguiente al origen, y las series a la
    venta durante todo el horizonte tienen sus 28 filas (la serie tardía se prueba aparte)."""
    dates = resolve_window_dates(con, window)
    _, actuals = split_window(con, window)
    expected_days = [dates.origin + timedelta(days=n) for n in range(1, HORIZON_DAYS + 1)]

    assert sorted(day_series(actuals).unique()) == expected_days
    days_per_series = actuals.groupby("id")["date"].nunique()
    assert (days_per_series[list(ALWAYS_ON_ITEMS)] == HORIZON_DAYS).all()


def test_history_is_expansive_between_windows(con: duckdb.DuckDBPyConnection) -> None:
    """Historia expansiva: la historia de cada ventana es la anterior más los 28 días que
    acaba de predecir (el origen se mueva, la historia solo crece)."""
    for previous, current in pairwise(BACKTEST_WINDOWS):
        history_prev, actuals_prev = split_window(con, previous)
        history_curr, _ = split_window(con, current)

        assert len(history_curr) == len(history_prev) + len(actuals_prev)
        assert keys_of(history_curr) == keys_of(history_prev) | keys_of(actuals_prev)


def test_late_launch_series_is_not_in_history_but_is_in_actuals(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """La serie lanzada dentro del horizonte de W1 no está en su historia pero sí en sus
    reales, con 16 filas (del 2016-02-13 al 2016-02-28), como la serie FOODS nueva de
    la base real. El split no la rellena ni la filtra: el fallback es de los baselines."""
    history_w1, actuals_w1 = split_window(con, BACKTEST_WINDOWS[0])

    assert LATE_ITEM not in set(history_w1["id"])
    late = actuals_w1[actuals_w1["id"] == LATE_ITEM]
    assert day_series(late).tolist() == [date(2016, 2, 13) + timedelta(days=n) for n in range(16)]

    # En W2 ya tiene historia: sus 16 días del horizonte de W1 ya son pasado.
    history_w2, _ = split_window(con, BACKTEST_WINDOWS[1])
    assert len(history_w2[history_w2["id"] == LATE_ITEM]) == 16


def test_post_launch_zero_sales_days_pass_through_the_split(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Los días con sales=0 tras el lanzamiento atraviesan el split tal cual: sin
    filtrarse (la fila está) ni transformarse (sales sigue en 0), en historia o en
    reales según su fecha. Decidir qué hacer con los ceros es cosa de los baselines,
    no del split."""
    zero_dates = {FIRST_DAY + timedelta(days=n - 1) for n in ZERO_DAYS}
    deep_zero = FIRST_DAY + timedelta(days=ZERO_DAYS[0] - 1)  # d_100: historia profunda.
    horizon_zeros = zero_dates - {deep_zero}  # d_1830 y d_1857: extremos del horizonte de W1.

    history_w1, actuals_w1 = split_window(con, BACKTEST_WINDOWS[0])
    item_history = history_w1[history_w1["id"] == ZERO_ITEM]
    item_actuals = actuals_w1[actuals_w1["id"] == ZERO_ITEM]

    # El cero de historia profunda está en la historia con su fecha y su 0.
    deep_rows = item_history[day_series(item_history) == deep_zero]
    assert deep_rows["sales"].tolist() == [0]

    # Los ceros del horizonte están en los reales, incluidos el primer y el último día.
    zeros_in_actuals = item_actuals[day_series(item_actuals).isin(horizon_zeros)]
    assert day_series(zeros_in_actuals).tolist() == sorted(horizon_zeros)
    assert (zeros_in_actuals["sales"] == 0).all()

    # En W2 esos mismos días ya son historia y siguen en 0: nada se filtró ni transformó.
    history_w2, _ = split_window(con, BACKTEST_WINDOWS[1])
    item_history_w2 = history_w2[history_w2["id"] == ZERO_ITEM]
    zeros_in_w2 = item_history_w2[day_series(item_history_w2).isin(zero_dates)]
    assert day_series(zeros_in_w2).tolist() == sorted(zero_dates)
    assert (zeros_in_w2["sales"] == 0).all()


def test_split_keeps_all_sales_daily_columns(con: duckdb.DuckDBPyConnection) -> None:
    """Historia y reales conservan todas las columnas de sales_daily: la interfaz que
    consumirán los baselines (id, date y sales como mínimo)."""
    sales_daily_columns = {
        row[0]
        for row in con.sql(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'sales_daily'"
        ).fetchall()
    }
    history, actuals = split_window(con, BACKTEST_WINDOWS[0])

    assert set(history.columns) == sales_daily_columns
    assert set(actuals.columns) == sales_daily_columns


# --- Split por origen y errores de resolución ------------------------------------------------


def test_split_by_origin_closes_the_horizon_28_days_after_origin(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """La función de nivel origen vale para cualquier fecha: cierra el horizonte en
    origen + 28 días exactos."""
    history, actuals = split_by_origin(con, date(2016, 3, 1))

    assert day_series(history).max() == date(2016, 3, 1)
    assert day_series(actuals).min() == date(2016, 3, 2)
    assert day_series(actuals).max() == date(2016, 3, 29)


def test_resolve_window_dates_fails_on_unknown_day(con: duckdb.DuckDBPyConnection) -> None:
    """Un día que no está en el calendario falla con error claro y no devuelve fechas a medias."""
    bogus = BacktestWindow(
        name="WX", origin_d="d_9999", horizon_start_d="d_10000", horizon_end_d="d_10027"
    )

    with pytest.raises(ValueError, match="d_9999"):
        resolve_window_dates(con, bogus)


def test_resolve_window_dates_rejects_a_gap_in_the_calendar(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Si el tramo de la ventana no fuera diario y consecutivo, el corte por fechas se
    desalinearía del horizonte aprobado: se rechaza."""
    gapped = BacktestWindow(
        name="GAP", origin_d="d_1829", horizon_start_d="d_1831", horizon_end_d="d_1858"
    )

    with pytest.raises(ValueError, match="consecutivas"):
        resolve_window_dates(con, gapped)


def test_resolve_window_dates_rejects_a_missing_interior_day(tmp_path: Path) -> None:
    """Borrar un día interior del calendario no puede pasar inadvertido: los tres
    anclas de W1 (d_1829, d_1830 y d_1857) siguen existiendo y sus distancias cuadran,
    así que solo la validación del tramo completo lo detecta. Va en una conexión propia
    para borrar el día sin ensuciar el calendario del fixture compartido."""
    sources = SourcePaths(
        sales=tmp_path / "ventas.csv",
        prices=tmp_path / "precios.csv",
        calendar=tmp_path / "calendario.csv",
    )
    build_sales().to_csv(sources.sales, index=False)
    build_prices().to_csv(sources.prices, index=False)
    build_calendar().to_csv(sources.calendar, index=False)

    with duckdb.connect() as isolated:
        run_pipeline(isolated, sources)
        isolated.execute("DELETE FROM raw_calendar WHERE d = ?", ["d_1840"])

        with pytest.raises(ValueError, match="d_1840"):
            resolve_window_dates(isolated, BACKTEST_WINDOWS[0])


# --- Base real -----------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_windows_resolve_to_verified_dates_and_expand() -> None:
    """Sobre la base real: las 4 ventanas caen en las fechas verificadas, cada ventana añade
    sus 28 días a la historia de la siguiente y W1 aporta una única serie nueva (FOODS, 16
    días), la que se lanza tras el corte de la EDA."""
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        for window in BACKTEST_WINDOWS:
            assert resolve_window_dates(real, window) == VERIFIED_DATES[window.name]

        # Recuentos a nivel SQL: volcar la historia de W1 (4,4 M de filas) a pandas es caro.
        # La historia de cada ventana debe ser la anterior más su horizonte (expansiva).
        expected_next_history = None
        for window in BACKTEST_WINDOWS:
            dates = VERIFIED_DATES[window.name]
            [(history_rows, history_series)] = real.execute(
                "SELECT COUNT(*), COUNT(DISTINCT id) FROM sales_daily WHERE date <= ?",
                [dates.origin],
            ).fetchall()
            [(actual_rows, actual_series, actual_days)] = real.execute(
                "SELECT COUNT(*), COUNT(DISTINCT id), COUNT(DISTINCT date) FROM sales_daily "
                "WHERE date > ? AND date <= ?",
                [dates.origin, dates.horizon_end],
            ).fetchall()

            assert (actual_days, actual_series) == (HORIZON_DAYS, 3049)
            if expected_next_history is not None:
                assert history_rows == expected_next_history
            expected_next_history = history_rows + actual_rows

        # Las 4 ventanas reparten sales_daily sin dejar ningún día fuera.
        assert expected_next_history == 4_788_267

        # El origen de W1 es el corte de la EDA: su historia coincide con sales_eda (MEMORY).
        w1 = VERIFIED_DATES["W1"]
        [(first_history_rows, first_history_series)] = real.execute(
            "SELECT COUNT(*), COUNT(DISTINCT id) FROM sales_daily WHERE date <= ?", [w1.origin]
        ).fetchall()
        assert (first_history_rows, first_history_series) == (4_446_791, 3048)

        # La única serie nueva de W1: FOODS_3_595, lanzada tras el corte con 16 días de reales.
        new_series = real.execute(
            "SELECT id, ANY_VALUE(cat_id) AS cat_id, COUNT(DISTINCT date) AS days "
            "FROM sales_daily WHERE date > ? AND date <= ? "
            "AND id NOT IN (SELECT id FROM sales_daily WHERE date <= ?) GROUP BY id",
            [w1.origin, w1.horizon_end, w1.origin],
        ).fetchall()

    assert new_series == [("FOODS_3_595_CA_1_evaluation", "FOODS", 16)]
