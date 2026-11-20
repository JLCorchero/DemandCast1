"""Baselines de previsión: naive, naive estacional de 7 días y media móvil de 28.

Interfaz común (la reutilizará LightGBM en la fase 3):

    predict(history, ids, origin, horizon=HORIZON_DAYS) -> [id, date, forecast, is_fallback]

Devuelve una fila por cada id de `ids` y cada día de origen+1 .. origen+horizon.
Ningún baseline necesita más de los últimos 28 días, así que se filtra la historia
a esa ventana (vectorizado) antes de calcular nada.

Fallback (decisión D2): una serie con menos historia de la que el baseline necesita
(1 día el naive, 7 el estacional, 28 la media móvil) se predice con la media de los
días disponibles, o 0 si no tiene ninguno, y queda marcada con is_fallback=True.
Los ids de `ids` que no aparecen en la historia son series sin historia.
"""

from collections.abc import Iterable
from datetime import date
from typing import Protocol, runtime_checkable

import numpy as np
import pandas as pd

from demandcast.evaluation.backtesting import HORIZON_DAYS
from demandcast.evaluation.fechas import normalize_dates

# Días de historia que miran como máximo los baselines.
LOOKBACK_DAYS = 28
SEASON_DAYS = 7
REQUIRED_COLUMNS = ("id", "date", "sales")
OUTPUT_COLUMNS = ["id", "date", "forecast", "is_fallback"]


@runtime_checkable
class Forecaster(Protocol):
    """Interfaz común de los modelos de previsión."""

    name: str

    def predict(
        self,
        history: pd.DataFrame,
        ids: Iterable[str],
        origin: pd.Timestamp | date,
        horizon: int = HORIZON_DAYS,
    ) -> pd.DataFrame:
        """Previsión de origen+1 .. origen+horizon para cada id de ids."""
        ...


def _recent_matrix(
    history: pd.DataFrame, ids: list[str], origin: pd.Timestamp, horizon: int
) -> np.ndarray:
    """Matriz (series × LOOKBACK_DAYS) con las ventas de los últimos 28 días.

    La columna k es el día origen-k (k=0 es el origen). NaN = día sin dato.
    Valida las entradas; las filas siguen el orden de ids.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in history.columns]
    if missing:
        raise ValueError(f"A la historia le faltan columnas: {missing}.")
    if horizon < 1:
        raise ValueError(f"El horizonte debe ser positivo, no {horizon}.")

    dated = normalize_dates(history[list(REQUIRED_COLUMNS)])
    if (dated["date"] > origin).any():
        last = dated["date"].max().date()
        raise ValueError(
            f"Fuga temporal: la historia llega a {last}, posterior al origen {origin.date()}."
        )
    if dated.duplicated(["id", "date"]).any():
        raise ValueError("La historia tiene (id, date) duplicados.")

    start = origin - pd.Timedelta(days=LOOKBACK_DAYS)
    recent = dated[dated["date"] > start]
    recent = recent[recent["id"].isin(ids)]

    matrix = np.full((len(ids), LOOKBACK_DAYS), np.nan)
    rows = pd.Index(ids).get_indexer(recent["id"])
    days_back = (origin - recent["date"]).dt.days.to_numpy()
    matrix[rows, days_back] = recent["sales"].to_numpy(dtype=float)
    return matrix


def _build_output(
    ids: list[str],
    origin: pd.Timestamp,
    horizon: int,
    values: np.ndarray,
    is_fallback: np.ndarray,
) -> pd.DataFrame:
    """Rejilla id × día con values (series × horizonte) y la marca de fallback."""
    dates = origin + pd.to_timedelta(np.arange(1, horizon + 1), unit="D")
    return pd.DataFrame(
        {
            "id": np.repeat(np.asarray(ids, dtype=object), horizon),
            "date": np.tile(dates.to_numpy().astype("datetime64[ns]"), len(ids)),
            "forecast": values.reshape(-1).astype(float),
            "is_fallback": np.repeat(is_fallback, horizon),
        }
    )[OUTPUT_COLUMNS]


def _mean_of_available(matrix: np.ndarray) -> np.ndarray:
    """Media de los días disponibles de cada serie; 0 si no tiene ninguno."""
    count = np.sum(~np.isnan(matrix), axis=1)
    total = np.nansum(matrix, axis=1)
    return np.divide(total, count, out=np.zeros(len(matrix)), where=count > 0)


def _predict_with(
    model: "_Baseline",
    history: pd.DataFrame,
    ids: Iterable[str],
    origin: pd.Timestamp | date,
    horizon: int,
) -> pd.DataFrame:
    """Flujo común: validar, matriz de 28 días, calcular y montar la salida."""
    id_list = list(dict.fromkeys(ids))
    origin_ts = pd.Timestamp(origin).normalize()
    matrix = _recent_matrix(history, id_list, origin_ts, horizon)
    available = np.sum(~np.isnan(matrix), axis=1)
    values = model.compute(matrix, horizon)
    return _build_output(id_list, origin_ts, horizon, values, available < model.required_days)


class _Baseline:
    """Base mínima: cada baseline define name, required_days y compute."""

    name: str
    required_days: int

    def compute(self, matrix: np.ndarray, horizon: int) -> np.ndarray:
        """Previsión (series × horizonte) a partir de la matriz de 28 días."""
        raise NotImplementedError

    def predict(
        self,
        history: pd.DataFrame,
        ids: Iterable[str],
        origin: pd.Timestamp | date,
        horizon: int = HORIZON_DAYS,
    ) -> pd.DataFrame:
        """Previsión de origen+1 .. origen+horizon para cada id de ids."""
        return _predict_with(self, history, ids, origin, horizon)


class Naive(_Baseline):
    """Repite el último valor observado."""

    name = "naive"
    required_days = 1

    def compute(self, matrix: np.ndarray, horizon: int) -> np.ndarray:
        observed = ~np.isnan(matrix)
        first_valid = observed.argmax(axis=1)  # k más pequeño = dato más reciente
        last = matrix[np.arange(len(matrix)), first_valid]
        last = np.where(observed.any(axis=1), last, 0.0)
        return np.repeat(last[:, None], horizon, axis=1)


class SeasonalNaive7(_Baseline):
    """Repite la última semana: origen+h toma el valor del mismo día de la semana."""

    name = "seasonal_naive_7"
    required_days = SEASON_DAYS

    def compute(self, matrix: np.ndarray, horizon: int) -> np.ndarray:
        # El día origen+h cae k = 7*ceil(h/7) - h días antes del origen (k en 0..6).
        steps = np.arange(1, horizon + 1)
        days_back = SEASON_DAYS * np.ceil(steps / SEASON_DAYS).astype(int) - steps
        values = matrix[:, days_back]
        # Sin esa semana completa (o con hueco), media de los días disponibles (D2).
        fallback = _mean_of_available(matrix[:, :LOOKBACK_DAYS])
        incomplete = np.sum(~np.isnan(matrix[:, :SEASON_DAYS]), axis=1) < SEASON_DAYS
        return np.where(incomplete[:, None] | np.isnan(values), fallback[:, None], values)


class MovingAverage28(_Baseline):
    """Media de los últimos 28 días, constante en el horizonte."""

    name = "moving_average_28"
    required_days = LOOKBACK_DAYS

    def compute(self, matrix: np.ndarray, horizon: int) -> np.ndarray:
        return np.repeat(_mean_of_available(matrix)[:, None], horizon, axis=1)


BASELINES: tuple[Forecaster, ...] = (Naive(), SeasonalNaive7(), MovingAverage28())
