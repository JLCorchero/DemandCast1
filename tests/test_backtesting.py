"""Pruebas de los splits temporales del backtesting con un mini-dataset sintético.

El calendario replica al real: d_1 = 2011-01-29 y 1.941 días consecutivos, así que
las ventanas d_1829..d_1941 caen en las mismas fechas verificadas de M5 y blindan
el aviso de MEMORY (d_1829 es el 2016-01-31, no el 2016-02-28 de la propuesta
errónea original).

Series del mini-dataset:
- FOODS_1_001 y HOUSEHOLD_1_001: a la venta desde d_1. FOODS_1_001 lleva además
  días a 0 tras su lanzamiento (ZERO_DAYS): el split tiene que dejar pasar los
  ceros sin filtrarlos ni tocarlos.
- FOODS_2_001: sin precio hasta la semana del d_1842 (2016-02-13), dentro del
  horizonte de W1; el recorte del pipeline elimina sus filas previas. Reproduce
  a la única serie nueva tras el corte de la EDA, con 16 días de reales en W1.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demandcast.evaluation.backtesting import (
    BACKTEST_WINDOWS,
    HORIZON_DAYS,
    MINIMUM_COLUMNS,
    BacktestWindow,
    WindowDates,
    _split_by_origin,
    resolve_window_dates,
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
# Días con ventas 0 POST-lanzamiento (no confundir con los pre-precio, que recorta
# el pipeline): uno en historia profunda y los dos extremos del horizonte de W1.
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

    FOODS_2_001 anota ventas desde d_1 aunque no tenga precio hasta la semana del
    d_1842: que sus filas previas lleven ventas (y no ceros) demuestra que el
    recorte del pipeline elimina filas por falta de precio, no por valor.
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


def write_mini_dataset(tmp_path: Path) -> SourcePaths:
    """Escribe el mini-dataset como CSV en tmp_path y devuelve sus rutas."""
    sources = SourcePaths(
        sales=tmp_path / "ventas.csv",
        prices=tmp_path / "precios.csv",
        calendar=tmp_path / "calendario.csv",
    )
    build_sales().to_csv(sources.sales, index=False)
    build_prices().to_csv(sources.prices, index=False)
    build_calendar().to_csv(sources.calendar, index=False)
    return sources


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ejecutado sobre el mini-dataset."""
    tmp = tmp_path_factory.mktemp("mini_backtest")
    connection = duckdb.connect()
    run_pipeline(connection, write_mini_dataset(tmp))
    yield connection
    connection.close()


@contextmanager
def isolated_db(tmp_path: Path) -> Iterator[duckdb.DuckDBPyConnection]:
    """Conexión propia con el mini-dataset, para corromper el calendario sin
    ensuciar la del fixture compartido."""
    with duckdb.connect() as connection:
        run_pipeline(connection, write_mini_dataset(tmp_path))
        yield connection


def d_number(d_value: str) -> int:
    """Parte numérica de un día d de M5: 'd_1829' -> 1829."""
    return int(d_value.removeprefix("d_"))


def ts(day: date) -> pd.Timestamp:
    """Un date como Timestamp: pandas 3 compara datetime64 con date de Python
    devolviendo False en silencio, así que los tests cruzan Timestamp con Timestamp."""
    return pd.Timestamp(day)


def keys_of(df: pd.DataFrame) -> set[tuple[str, pd.Timestamp]]:
    """Pares (id, fecha) de un DataFrame: la identidad de cada fila para comparar splits."""
    return set(zip(df["id"], df["date"], strict=True))


# --- Constantes de las ventanas ---------------------------------------------------------------


def test_windows_are_consecutive_and_do_not_overlap() -> None:
    """El primer origen es el corte de la EDA (d_1829), cada origen es el fin del
    horizonte anterior y juntas cubren d_1830..d_1941 (los 112 días post-corte)."""
    assert BACKTEST_WINDOWS[0].origin_d == "d_1829"

    for previous, current in pairwise(BACKTEST_WINDOWS):
        assert current.origin_d == previous.horizon_end_d

    first = d_number(BACKTEST_WINDOWS[0].horizon_start_d)
    last = d_number(BACKTEST_WINDOWS[-1].horizon_end_d)
    assert (first, last) == (1830, 1941)


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_resolved_dates_match_the_verified_m5_calendar(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """Las fechas resueltas contra el calendario son las verificadas de la decisión aprobada."""
    assert resolve_window_dates(con, window) == VERIFIED_DATES[window.name]


# --- Split por ventana ------------------------------------------------------------------------


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_split_date_column_is_always_datetime64(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """Contrato de tipos: date sale como datetime64[ns] en historia y reales,
    aunque DuckDB .df() devuelva otra resolución (datetime64[us] hoy). Un tipo
    único evita que el join de predicciones y reales se rompa o quede vacío."""
    history, actuals = split_window(con, window)

    assert history["date"].dtype == "datetime64[ns]"
    assert actuals["date"].dtype == "datetime64[ns]"


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_history_never_reaches_the_predicted_days(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """No-fuga: la historia acaba en el origen y ninguna fila alcanza el primer día predicho."""
    dates = resolve_window_dates(con, window)
    history, actuals = split_window(con, window)

    assert history["date"].max() == ts(dates.origin)
    assert (history["date"] < actuals["date"].min()).all()
    assert (actuals["date"] > ts(dates.origin)).all()
    assert (actuals["date"] <= ts(dates.horizon_end)).all()


@pytest.mark.parametrize("window", BACKTEST_WINDOWS, ids=lambda window: window.name)
def test_actuals_are_28_days_starting_after_origin(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> None:
    """Los reales son los 28 días consecutivos desde el día siguiente al origen;
    las series a la venta durante todo el horizonte tienen sus 28 filas."""
    dates = resolve_window_dates(con, window)
    _, actuals = split_window(con, window)
    expected = [ts(dates.origin) + pd.Timedelta(days=n) for n in range(1, HORIZON_DAYS + 1)]

    assert list(pd.DatetimeIndex(actuals["date"].unique()).sort_values()) == expected
    days_per_series = actuals.groupby("id")["date"].nunique()
    assert (days_per_series[list(ALWAYS_ON_ITEMS)] == HORIZON_DAYS).all()


def test_history_is_expansive_between_windows(con: duckdb.DuckDBPyConnection) -> None:
    """Historia expansiva: la de cada ventana es la anterior más los 28 días que
    acaba de predecir."""
    for previous, current in pairwise(BACKTEST_WINDOWS):
        history_prev, actuals_prev = split_window(con, previous)
        history_curr, _ = split_window(con, current)

        assert len(history_curr) == len(history_prev) + len(actuals_prev)
        assert keys_of(history_curr) == keys_of(history_prev) | keys_of(actuals_prev)


def test_late_launch_series_is_not_in_history_but_is_in_actuals(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """La serie lanzada dentro del horizonte de W1 no está en su historia pero sí
    en sus reales, con 16 filas (2016-02-13..28), como la serie FOODS nueva de la
    base real. El split no la rellena ni la filtra: el fallback es de los baselines."""
    history_w1, actuals_w1 = split_window(con, BACKTEST_WINDOWS[0])

    assert LATE_ITEM not in set(history_w1["id"])
    late = actuals_w1[actuals_w1["id"] == LATE_ITEM]
    first_late = ts(date(2016, 2, 13))
    assert late["date"].tolist() == [first_late + pd.Timedelta(days=n) for n in range(16)]

    # En W2 ya tiene historia: sus 16 días del horizonte de W1 ya son pasado.
    history_w2, _ = split_window(con, BACKTEST_WINDOWS[1])
    assert len(history_w2[history_w2["id"] == LATE_ITEM]) == 16


def test_post_launch_zero_sales_days_pass_through_the_split(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Los días con sales=0 tras el lanzamiento atraviesan el split tal cual: sin
    filtrarse ni transformarse, en historia o en reales según su fecha."""
    zero_dates = {ts(FIRST_DAY) + pd.Timedelta(days=n - 1) for n in ZERO_DAYS}
    deep_zero = ts(FIRST_DAY) + pd.Timedelta(days=ZERO_DAYS[0] - 1)  # d_100: historia profunda.
    horizon_zeros = zero_dates - {deep_zero}  # d_1830 y d_1857: extremos del horizonte de W1.

    history_w1, actuals_w1 = split_window(con, BACKTEST_WINDOWS[0])
    item_history = history_w1[history_w1["id"] == ZERO_ITEM]
    item_actuals = actuals_w1[actuals_w1["id"] == ZERO_ITEM]

    deep_rows = item_history[item_history["date"] == deep_zero]
    assert deep_rows["sales"].tolist() == [0]

    zeros_in_actuals = item_actuals[item_actuals["date"].isin(horizon_zeros)]
    assert zeros_in_actuals["date"].tolist() == sorted(horizon_zeros)
    assert (zeros_in_actuals["sales"] == 0).all()

    # En W2 esos días ya son historia y siguen en 0: nada se filtró ni transformó.
    history_w2, _ = split_window(con, BACKTEST_WINDOWS[1])
    item_history_w2 = history_w2[history_w2["id"] == ZERO_ITEM]
    zeros_in_w2 = item_history_w2[item_history_w2["date"].isin(zero_dates)]
    assert zeros_in_w2["date"].tolist() == sorted(zero_dates)
    assert (zeros_in_w2["sales"] == 0).all()


# --- Columnas del split ------------------------------------------------------------------------


def test_split_brings_the_minimum_columns_by_default(con: duckdb.DuckDBPyConnection) -> None:
    """Por defecto el split trae solo el mínimo: con la base real, la historia de
    W4 con las 19 columnas de sales_daily ocupa ~2,7 GB. cat_id y dept_id viajan
    en el mínimo porque metricas_por_grupo los lee de los reales."""
    history, actuals = split_window(con, BACKTEST_WINDOWS[0])

    assert list(history.columns) == list(MINIMUM_COLUMNS)
    assert list(actuals.columns) == list(MINIMUM_COLUMNS)


def test_split_brings_extra_columns_when_asked(con: duckdb.DuckDBPyConnection) -> None:
    """Se puede pedir más allá del mínimo (la fase 3 querrá precio y calendario):
    llegan exactamente las pedidas, en el orden pedido."""
    columns = (*MINIMUM_COLUMNS, "sell_price", "weekday")
    history, actuals = split_window(con, BACKTEST_WINDOWS[0], columns=columns)

    assert list(history.columns) == list(columns)
    assert list(actuals.columns) == list(columns)
    assert actuals["sell_price"].notna().all()


def test_columns_without_the_contract_keys_are_rejected(con: duckdb.DuckDBPyConnection) -> None:
    """Sin id, date o sales no hay evaluación posible: error claro, y también si
    columns viene vacío."""
    with pytest.raises(ValueError, match="contrato"):
        split_window(con, BACKTEST_WINDOWS[0], columns=("item_id", "date", "sales"))

    with pytest.raises(ValueError, match="contrato"):
        split_window(con, BACKTEST_WINDOWS[0], columns=())


# --- Split por origen y errores de resolución -------------------------------------------------


def test_split_by_origin_closes_the_horizon_28_days_after_origin(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """La primitiva privada sirve para cualquier origen (split_window la usa tras
    validar la ventana): cierra el horizonte en origen + 28 días exactos."""
    history, actuals = _split_by_origin(con, date(2016, 3, 1))

    assert history["date"].max() == pd.Timestamp("2016-03-01")
    assert actuals["date"].min() == pd.Timestamp("2016-03-02")
    assert actuals["date"].max() == pd.Timestamp("2016-03-29")


def test_resolve_window_dates_fails_on_unknown_day(con: duckdb.DuckDBPyConnection) -> None:
    """Un día que no está en el calendario falla con error claro, no con fechas a medias."""
    bogus = BacktestWindow(name="WX", origin_d="d_9999")

    with pytest.raises(ValueError, match="d_9999"):
        resolve_window_dates(con, bogus)


def test_resolve_window_dates_rejects_a_missing_interior_day(tmp_path: Path) -> None:
    """Borrar un día interior no puede pasar inadvertido: las tres anclas de W1
    siguen existiendo y sus distancias cuadran, así que solo la validación del
    tramo completo lo detecta, nombrando el día que falta."""
    with isolated_db(tmp_path) as isolated_con:
        isolated_con.execute("DELETE FROM raw_calendar WHERE d = ?", ["d_1840"])

        with pytest.raises(ValueError, match="d_1840"):
            resolve_window_dates(isolated_con, BACKTEST_WINDOWS[0])


def test_resolve_window_dates_rejects_a_horizon_not_starting_next_day(tmp_path: Path) -> None:
    """Con la fecha de d_1830 desplazada un día, el horizonte no empezaría el día
    siguiente al origen y el corte por fechas se desalinearía del tramo aprobado:
    error claro antes de devolver ninguna fecha."""
    with isolated_db(tmp_path) as isolated_con:
        isolated_con.execute("UPDATE raw_calendar SET date = date + 1 WHERE d = ?", ["d_1830"])

        with pytest.raises(ValueError, match="consecutivas"):
            resolve_window_dates(isolated_con, BACKTEST_WINDOWS[0])


# --- Base real ---------------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_windows_resolve_to_verified_dates_and_expand() -> None:
    """Sobre la base real: las 4 ventanas caen en las fechas verificadas, cada
    historia es la anterior más su horizonte (expansiva), la de W1 coincide con
    sales_eda y W1 aporta una única serie nueva (FOODS, 16 días)."""
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        w1_history = None
        expected_next_history = None
        for window in BACKTEST_WINDOWS:
            assert resolve_window_dates(real, window) == VERIFIED_DATES[window.name]
            dates = VERIFIED_DATES[window.name]

            # Recuentos a nivel SQL: volcar la historia de W1 (4,4 M de filas) a pandas es caro.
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
            if window.name == "W1":
                w1_history = (history_rows, history_series)
            expected_next_history = history_rows + actual_rows

        # Las 4 ventanas reparten sales_daily sin dejar ningún día fuera.
        assert expected_next_history == 4_788_267
        # El origen de W1 es el corte de la EDA: su historia coincide con sales_eda (MEMORY).
        assert w1_history == (4_446_791, 3048)

        # La única serie nueva de W1: FOODS_3_595, lanzada tras el corte con 16 días de reales.
        w1 = VERIFIED_DATES["W1"]
        new_series = real.execute(
            "SELECT id, ANY_VALUE(cat_id) AS cat_id, COUNT(DISTINCT date) AS days "
            "FROM sales_daily WHERE date > ? AND date <= ? "
            "AND id NOT IN (SELECT id FROM sales_daily WHERE date <= ?) GROUP BY id",
            [w1.origin, w1.horizon_end, w1.origin],
        ).fetchall()

    assert new_series == [("FOODS_3_595_CA_1_evaluation", "FOODS", 16)]
