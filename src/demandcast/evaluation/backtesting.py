"""Splits temporales del backtesting: historia y valores reales por ventana.

Diseño aprobado el 2026-11-20: 4 ventanas de 28 días con origen móvil e historia
expansiva (cada predicción ve TODA la historia hasta el origen, no una ventana
retrospectiva fija). Juntas cubren d_1830..d_1941, los 112 días posteriores al
corte de la EDA.

Las ventanas se definen por días d de M5 (la numeración estable del dataset) y las
fechas se resuelven contra raw_calendar en cada uso. No se hardcodea ninguna fecha:
la propuesta original de las ventanas llevaba una fecha equivocada, y resolver
contra el calendario blinda ese error.

Contrato de las salidas del split:
- La columna date sale SIEMPRE como datetime64[ns]. DuckDB .df() elige la
  resolución según su versión y pandas 3 rompe el merge entre tipos de fecha
  distintos; fijar uno solo elimina el problema en su raíz.
- Por defecto se traen solo las columnas mínimas (MINIMUM_COLUMNS), lo que basta
  para baselines y métricas; se puede pedir más con el parámetro columns.

El split devuelve las filas tal cual: sin rellenar huecos ni filtrar series.
Las series que se lanzan dentro de un horizonte llegan sin historia previa y con
menos de 28 filas de reales; el fallback (media de los días disponibles, 0 si no
hay ninguno) es responsabilidad de los baselines (decisión D2).
"""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, timedelta

import duckdb
import pandas as pd

# Horizonte de predicción aprobado: 28 días por ventana.
HORIZON_DAYS = 28

# Columnas que trae el split por defecto: las que necesitan los baselines
# (id, date, sales) y las métricas por grupo (cat_id y dept_id, que se leen de
# los reales). Con la base real, traer las 19 columnas de sales_daily hace que
# la historia de W4 ocupe ~2,7 GB y tarde ~27 s; el mínimo la deja en ~1 GB y
# ~10 s (medido el 2026-11-20, W4, base caliente).
MINIMUM_COLUMNS = ("id", "date", "sales", "cat_id", "dept_id")


def _d_number(d_value: str) -> int:
    """Parte numérica de un día d de M5: 'd_1829' -> 1829."""
    return int(d_value.removeprefix("d_"))


@dataclass(frozen=True)
class BacktestWindow:
    """Una ventana de backtesting, definida solo por su día d de origen.

    El origen es el último día de historia visible para el modelo y el horizonte
    son los 28 días siguientes. Los días del horizonte se derivan del origen (en
    M5 el número del día d avanza de uno en uno con la fecha), así que la ventana
    no puede desincronizarse: si el horizonte está mal, el origen ya lo estaba.
    """

    name: str
    origin_d: str

    @property
    def horizon_start_d(self) -> str:
        """Primer día predicho: el siguiente al origen."""
        return f"d_{_d_number(self.origin_d) + 1}"

    @property
    def horizon_end_d(self) -> str:
        """Último día predicho: a HORIZON_DAYS del origen."""
        return f"d_{_d_number(self.origin_d) + HORIZON_DAYS}"


# Las 4 ventanas aprobadas: orígenes d_1829, d_1857, d_1885 y d_1913. Cada
# horizonte empieza el día siguiente a su origen y el origen de cada ventana es
# el fin del horizonte anterior (lo validan los tests).
BACKTEST_WINDOWS: tuple[BacktestWindow, ...] = (
    BacktestWindow(name="W1", origin_d="d_1829"),
    BacktestWindow(name="W2", origin_d="d_1857"),
    BacktestWindow(name="W3", origin_d="d_1885"),
    BacktestWindow(name="W4", origin_d="d_1913"),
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


def _expected_stretch_days(window: BacktestWindow) -> list[str]:
    """Identificadores d que deben existir en el tramo origen..fin de una ventana.

    Son el origen más los 28 días del horizonte. En M5 el número del día d avanza
    de uno en uno con la fecha, así que el tramo completo se deriva del origen:
    d_1829, d_1830, ..., d_1857.
    """
    origin_number = _d_number(window.origin_d)
    return [f"d_{origin_number + offset}" for offset in range(HORIZON_DAYS + 1)]


def _check_stretch_is_complete(
    con: duckdb.DuckDBPyConnection, window: BacktestWindow, dates: WindowDates
) -> None:
    """Comprueba que el calendario tenga TODOS los días del tramo origen..fin.

    Con solo mirar las anclas, un día interior borrado pasa inadvertido: existen
    y sus distancias cuadran, pero el corte por fechas de _split_by_origin
    cubriría menos de 28 días sin fallar en ningún otro sitio. Se pide el tramo
    entero ordenado por fecha y se compara con los días d esperados.
    """
    rows = con.execute(
        "SELECT d FROM raw_calendar WHERE date BETWEEN ? AND ? ORDER BY date",
        [dates.origin, dates.horizon_end],
    ).fetchall()
    found = [row[0] for row in rows]
    expected = _expected_stretch_days(window)
    if found != expected:
        missing = [day for day in expected if day not in found]
        if missing:
            raise ValueError(
                f"El calendario no cubre el tramo de {window.name} sin huecos: "
                f"faltan {', '.join(missing)} entre {expected[0]} y {expected[-1]}."
            )
        raise ValueError(
            f"Los días d del calendario entre {expected[0]} y {expected[-1]} no coinciden "
            f"con el tramo de {window.name}: el calendario está desalineado."
        )


def resolve_window_dates(con: duckdb.DuckDBPyConnection, window: BacktestWindow) -> WindowDates:
    """Resuelve las tres fechas de una ventana contra raw_calendar.

    Dos comprobaciones, cada una con su garantía:
    - Anclas consecutivas: el horizonte debe ser exactamente los 28 días
      posteriores al origen. Un calendario desalineado (fechas desplazadas o
      duplicadas) lo rompería y el corte por fechas de _split_by_origin se
      desalinearía del horizonte aprobado en días d.
    - Tramo completo: el calendario debe tener los 29 días d (origen + 28 de
      horizonte) entre las anclas, sin huecos interiores.
    """
    dates = WindowDates(
        origin=_calendar_date(con, window.origin_d),
        horizon_start=_calendar_date(con, window.horizon_start_d),
        horizon_end=_calendar_date(con, window.horizon_end_d),
    )
    if not (
        dates.horizon_start == dates.origin + timedelta(days=1)
        and dates.horizon_end == dates.origin + timedelta(days=HORIZON_DAYS)
    ):
        raise ValueError(
            f"Las fechas de {window.name} no son consecutivas: origen {dates.origin}, "
            f"horizonte {dates.horizon_start} a {dates.horizon_end}."
        )
    _check_stretch_is_complete(con, window, dates)
    return dates


def _validate_columns(columns: Sequence[str]) -> tuple[str, ...]:
    """Valida las columnas pedidas para el split.

    - id, date y sales son el contrato del split: sin ellas las métricas no
      cruzan por (id, date) ni leen sales. El resto de columnas de sales_daily
      se pide explícitamente.
    - Se comprueba que sean identificadores válidos porque se interpolan en el
      SELECT (la única SQL dinámica del paquete): no puede colar comillas ni
      puntos y coma. Una columna que no exista en sales_daily la rechaza
      DuckDB con un error que la nombra: ruido claro sin consulta extra.
    """
    columnas = tuple(columns)
    faltan = [columna for columna in ("id", "date", "sales") if columna not in columnas]
    if faltan:
        raise ValueError(f"columns debe incluir {faltan}: son el contrato del split.")
    invalidas = [columna for columna in columnas if not columna.isidentifier()]
    if invalidas:
        raise ValueError(f"columns tiene nombres que no son identificadores: {invalidas}.")
    if len(set(columnas)) != len(columnas):
        raise ValueError(f"columns tiene nombres duplicados: {columnas}.")
    return columnas


def _dates_datetime64(df: pd.DataFrame) -> pd.DataFrame:
    """El DataFrame con date como datetime64[ns]: el tipo único de las salidas.

    DuckDB .df() devuelve datetime64[us] (según versión) y pandas 3 rompe el
    merge entre tipos de fecha distintos, así que la resolución se fija aquí.
    metricas normaliza igual antes de su join: la defensa sigue ahí por si un
    DataFrame llega de otra fuente.
    """
    return df.assign(date=pd.to_datetime(df["date"]).astype("datetime64[ns]"))


def _split_by_origin(
    con: duckdb.DuckDBPyConnection, origin: date, columns: Sequence[str] = MINIMUM_COLUMNS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Divide sales_daily en historia y reales para un origen dado.

    - Historia: TODAS las filas con date <= origen (historia expansiva), sin
      filtrar series.
    - Reales: filas con origen < date <= origen + 28 días. Las series lanzadas
      dentro del horizonte tienen menos de 28 filas; no se rellenan (D2: el
      fallback es de los baselines).

    Privada y SIN validación: con un origen cualquiera, un calendario corrupto
    desalinearía este corte por fechas. La entrada pública es split_window,
    que resuelve y valida la ventana antes de llegar aquí.
    """
    columnas = _validate_columns(columns)
    seleccion = ", ".join(columnas)
    horizon_end = origin + timedelta(days=HORIZON_DAYS)
    # Orden determinista (id, date) para inspeccionar y comparar splits.
    history = con.execute(
        f"SELECT {seleccion} FROM sales_daily WHERE date <= ? ORDER BY id, date", [origin]
    ).df()
    actuals = con.execute(
        f"SELECT {seleccion} FROM sales_daily WHERE date > ? AND date <= ? ORDER BY id, date",
        [origin, horizon_end],
    ).df()
    return _dates_datetime64(history), _dates_datetime64(actuals)


def split_window(
    con: duckdb.DuckDBPyConnection,
    window: BacktestWindow,
    columns: Sequence[str] = MINIMUM_COLUMNS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Historia y reales de una ventana de backtesting aprobada.

    Punto de entrada público del backtesting: resuelve las fechas de la ventana
    contra el calendario (validando anclas y tramo) y divide sales_daily en su
    origen. columns fija qué columnas se traen: el mínimo por defecto, o las
    que se pidan (siempre con id, date y sales incluidos).
    """
    return _split_by_origin(con, resolve_window_dates(con, window).origin, columns)
