"""Conjunto de datos del modelo directo: features de ventas calculadas desde el origen.

Uso:

    origins = training_origins(origin)            # orígenes de entrenamiento de una ventana
    dataset = build_origin_dataset(con, origins)  # una fila por (origen, serie, h)

La consulta (sql/21_features_origen.sql) devuelve una fila por (origen, serie, h = 1..28) con
el objetivo `sales` del día origin + h, features de ventas que SOLO usan ventas hasta el origen
(decisión aprobada el 2026-11-20, tras ver que con lags ≥ 28 el modelo perdía frente a la media
móvil 28) y las covariables conocidas del día objetivo (precio, calendario, eventos, SNAP).

El conjunto NO depende de ninguna ventana de backtesting: se pide con orígenes explícitos.
Para entrenar el modelo de un origen O, `training_origins(O)` da orígenes cuyos objetivos
(O + h, con h <= 28) nunca pasan de O.
"""

import logging
import time
from collections.abc import Iterable
from datetime import date, timedelta

import duckdb
import pandas as pd

from demandcast.features.cargar_duckdb import DEFAULT_SQL_DIR

# Consulta auxiliar (20+): no forma parte del pipeline de carga.
ORIGIN_QUERY = "21_features_origen.sql"
# Días del horizonte, igual que en el backtesting.
HORIZON_DAYS = 28

# Columnas numéricas que se devuelven en float32 para que el DataFrame ocupe la mitad.
# days_since_launch (nunca NULL) va en int32; h ya sale en int8 de DuckDB.
FLOAT32_COLUMNS = (
    "sales",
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
    "sell_price",
    "price_change_pct",
    "price_rel_max",
)
INT32_COLUMNS = ("days_since_launch",)
# Categóricas repetidas por fila: dtype category de pandas, lo que además espera LightGBM.
CATEGORY_COLUMNS = ("item_id", "dept_id", "cat_id", "event_name_1", "event_type_1")


def training_origins(
    origin: date | pd.Timestamp, n_origins: int = 52, step_days: int = 7
) -> list[date]:
    """Los orígenes de entrenamiento de una ventana: los n_origins anteriores a `origin`.

    El más reciente es `origin - 28 días`, de modo que su último objetivo (o + 28) no pasa del
    origen; los anteriores van restando step_days. Devueltos en orden cronológico (el más
    antiguo primero). Con los valores por defecto: 52 orígenes semanales, un año de datos.
    """
    if n_origins < 1:
        raise ValueError(f"n_origins debe ser positivo, no {n_origins}.")
    if step_days < 1:
        raise ValueError(f"step_days debe ser positivo, no {step_days}.")
    last = pd.Timestamp(origin).normalize().date() - timedelta(days=HORIZON_DAYS)
    return [last - timedelta(days=step_days * back) for back in range(n_origins - 1, -1, -1)]


def _as_dates(values: Iterable[date | pd.Timestamp], name: str) -> list[date]:
    """Fechas normalizadas a date, sin duplicados ni ausentes (un duplicado doblaría filas)."""
    dates = [pd.Timestamp(value).normalize().date() for value in values]
    if not dates:
        raise ValueError(f"{name} está vacío: no hay nada que construir.")
    if len(set(dates)) != len(dates):
        raise ValueError(f"{name} tiene fechas duplicadas: doblarían las filas del conjunto.")
    return dates


def _register_origins(
    con: duckdb.DuckDBPyConnection, origins: list[date], ids: list[str] | None
) -> None:
    """Crea las tablas temporales origins y origin_ids que lee sql/21.

    Son TEMPORALES: funcionan incluso en una conexión de solo lectura (no tocan el archivo).
    Con ids=None, origin_ids toma todas las series de features_daily.
    """
    con.execute(
        "CREATE OR REPLACE TEMP TABLE origins AS SELECT UNNEST(?::DATE[]) AS origin",
        [[origin.isoformat() for origin in origins]],
    )
    if ids is None:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE origin_ids AS SELECT DISTINCT id FROM features_daily"
        )
    else:
        con.execute(
            "CREATE OR REPLACE TEMP TABLE origin_ids AS SELECT UNNEST(?::VARCHAR[]) AS id",
            [ids],
        )


def _compact(frame: pd.DataFrame) -> pd.DataFrame:
    """Tipos compactos: float32 en las numéricas, category en las repetidas, fechas [ns]."""
    for column in FLOAT32_COLUMNS:
        frame[column] = frame[column].astype("float32")
    for column in INT32_COLUMNS:
        frame[column] = frame[column].astype("int32")
    for column in CATEGORY_COLUMNS:
        frame[column] = frame[column].astype("category")
    # El contrato de fechas del proyecto: datetime64[ns] de punta a punta.
    frame["origin"] = pd.to_datetime(frame["origin"]).astype("datetime64[ns]")
    frame["date"] = pd.to_datetime(frame["date"]).astype("datetime64[ns]")
    return frame


def build_origin_dataset(
    con: duckdb.DuckDBPyConnection,
    origins: Iterable[date | pd.Timestamp],
    ids: Iterable[str] | None = None,
) -> pd.DataFrame:
    """Construye el conjunto de datos del modelo directo para una lista de orígenes.

    Una fila por (origen, serie, h = 1..28) cuyo día objetivo existe en features_daily
    (las series lanzadas después del origen solo aparecen a partir de su lanzamiento, y sus
    features de ventas son NULL). Con ids=None se incluyen todas las series.

    Devuelve un DataFrame con tipos compactos: numéricas en float32, categóricas como
    dtype category, fechas datetime64[ns].
    """
    origin_dates = _as_dates(origins, "origins")
    id_list = None
    if ids is not None:
        id_list = list(ids)
        if not id_list:
            raise ValueError("ids está vacío: pásalo como None para incluir todas las series.")
        if len(set(id_list)) != len(id_list):
            raise ValueError("ids tiene series duplicadas: doblarían las filas del conjunto.")

    tables = {name for (name, *_) in con.sql("SELECT table_name FROM duckdb_tables()").fetchall()}
    if "features_daily" not in tables:
        raise ValueError(
            "No existe la tabla features_daily. Ejecuta antes "
            "python -m demandcast.features.cargar_duckdb."
        )

    _register_origins(con, origin_dates, id_list)
    started = time.perf_counter()
    frame = con.execute((DEFAULT_SQL_DIR / ORIGIN_QUERY).read_text(encoding="utf-8")).df()
    logging.debug(
        "Conjunto desde el origen: %d filas en %.1f s.", len(frame), time.perf_counter() - started
    )
    return _compact(frame)
