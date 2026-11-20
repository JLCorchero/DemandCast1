"""Splits temporales del backtesting: historia y valores reales por ventana.

Diseño aprobado el 2026-11-20: 4 ventanas de 28 días con origen móvil e historia
expansiva (cada predicción ve TODA la historia hasta el origen, no una ventana
retrospectiva fija). Juntas cubren d_1830..d_1941, los 112 días posteriores al
corte de la EDA.

Las ventanas se definen por días d de M5 (la numeración nativa del dataset) y las
fechas se resuelven contra raw_calendar en cada uso. No se hardcodea ninguna fecha:
la propuesta original de las ventanas llevaba una fecha equivocada, y resolver
contra el calendario blinda ese error.

El split devuelve sales_daily tal cual: sin rellenar huecos ni filtrar series.
Las series que se lanzan dentro de un horizonte llegan sin historia previa y con
menos de 28 filas de reales; el fallback (media de los días disponibles, 0 si no
hay ninguno) es responsabilidad de los baselines (decisión D2).
"""

from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import pandas as pd

# Horizonte de predicción aprobado: 28 días por ventana.
HORIZON_DAYS = 28


@dataclass(frozen=True)
class BacktestWindow:
    """Una ventana de backtesting, definida por días d de M5.

    El origen es el último día de historia visible para el modelo y el horizonte
    son los 28 días siguientes que hay que predecir. Se usan días d y no fechas
    porque son la numeración estable del dataset; las fechas se derivan siempre
    del calendario.
    """

    name: str
    origin_d: str
    horizon_start_d: str
    horizon_end_d: str


# Las 4 ventanas aprobadas: orígenes d_1829, d_1857, d_1885 y d_1913. Cada horizonte
# empieza el día siguiente a su origen y el origen de cada ventana es el fin del
# horizonte anterior (lo validan los tests).
BACKTEST_WINDOWS: tuple[BacktestWindow, ...] = (
    BacktestWindow(name="W1", origin_d="d_1829", horizon_start_d="d_1830", horizon_end_d="d_1857"),
    BacktestWindow(name="W2", origin_d="d_1857", horizon_start_d="d_1858", horizon_end_d="d_1885"),
    BacktestWindow(name="W3", origin_d="d_1885", horizon_start_d="d_1886", horizon_end_d="d_1913"),
    BacktestWindow(name="W4", origin_d="d_1913", horizon_start_d="d_1914", horizon_end_d="d_1941"),
)


@dataclass(frozen=True)
class WindowDates:
    """Fechas de una ventana ya resueltas contra raw_calendar."""

    origin: date
    horizon_start: date
    horizon_end: date


def _calendar_date(con: duckdb.DuckDBPyConnection, d_value: str) -> date:
    """Traduce un día d de M5 a su fecha consultando raw_calendar.

    Falla con un error claro si el día no existe: mejor ruido aquí que un split
    silenciosamente vacío o desplazado.
    """
    rows = con.execute("SELECT date FROM raw_calendar WHERE d = ?", [d_value]).fetchall()
    if not rows:
        raise ValueError(f"El día {d_value} no existe en raw_calendar.")
    return rows[0][0]


def resolve_window_dates(con: duckdb.DuckDBPyConnection, window: BacktestWindow) -> WindowDates:
    """Resuelve las tres fechas de una ventana contra raw_calendar.

    Comprueba además que el calendario sea diario y consecutivo en el tramo de la
    ventana: si no lo fuera, el corte por fechas de split_by_origin se desalinearía
    del horizonte aprobado en días d.
    """
    dates = WindowDates(
        origin=_calendar_date(con, window.origin_d),
        horizon_start=_calendar_date(con, window.horizon_start_d),
        horizon_end=_calendar_date(con, window.horizon_end_d),
    )
    starts_next_day = (dates.horizon_start - dates.origin).days == 1
    spans_horizon = (dates.horizon_end - dates.horizon_start).days == HORIZON_DAYS - 1
    if not (starts_next_day and spans_horizon):
        raise ValueError(
            f"Las fechas de {window.name} no son consecutivas: origen {dates.origin}, "
            f"horizonte {dates.horizon_start} a {dates.horizon_end}."
        )
    return dates


def split_by_origin(
    con: duckdb.DuckDBPyConnection, origin: date
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide sales_daily en historia y valores reales para un origen dado.

    - Historia: TODAS las filas con date <= origen (historia expansiva). Llega tal
      cual, con todas las columnas de sales_daily y sin filtrar series.
    - Reales: filas con origen < date <= origen + 28 días. Las series lanzadas
      dentro del horizonte tienen menos de 28 filas; no se rellenan (decisión D2:
      el fallback es de los baselines).

    El horizonte se cierra con fecha aritmética porque resolve_window_dates ya
    valida que el calendario sea diario: origen + 28 días coincide exactamente con
    el día d de fin del horizonte aprobado.
    """
    horizon_end = origin + timedelta(days=HORIZON_DAYS)
    # Orden determinista (id, date) para inspeccionar y comparar splits.
    history = con.execute(
        "SELECT * FROM sales_daily WHERE date <= ? ORDER BY id, date", [origin]
    ).df()
    actuals = con.execute(
        "SELECT * FROM sales_daily WHERE date > ? AND date <= ? ORDER BY id, date",
        [origin, horizon_end],
    ).df()
    return history, actuals


def split_window(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historia y valores reales de una ventana de backtesting aprobada.

    Es el punto de entrada del backtesting: resuelve las fechas de la ventana
    contra el calendario y divide sales_daily en su origen.
    """
    return split_by_origin(con, resolve_window_dates(con, window).origin)
