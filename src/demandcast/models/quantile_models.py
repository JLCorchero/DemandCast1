"""Modelos cuantílicos de la tarea 4.3: LightGBM cuantílico y baseline de cuantil empírico.

Interfaz común (valores BRUTOS, sin posproceso; el recorte, la reordenación, el redondeo y la
calibración conformal viven en `evaluation.intervalos`):

    predict_quantiles(history, ids, origin, quantiles, horizon=28)
        -> [id, date, quantile, value, is_fallback]

Una fila por (id, día de origen+1 .. origen+horizon, cuantil).

- `LightGBMQuantileForecaster`: las mismas features, orígenes de entrenamiento (52) y reentreno por
  origen que `lightgbm_direct`, con los mismos hiperparámetros salvo `objective="quantile"` y
  `alpha=τ`. El conjunto de entrenamiento se construye UNA vez por origen y se entrena un booster
  por cuantil sobre él.
- `EmpiricalQuantileBaseline`: cuantil empírico (método `"higher"`) de los últimos 56 días con
  real de cada serie antes del origen, igual para todo el horizonte. Los días de tienda cerrada
  (ventas totales 0 en la historia, como en `sql/06`, D3) y los días sin real no cuentan. Una serie
  sin ningún día con real se prevé 0 y queda marcada como fallback.
"""

import time
from collections.abc import Iterable, Sequence
from datetime import date

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from demandcast.evaluation.backtesting import HORIZON_DAYS
from demandcast.evaluation.fechas import normalize_dates
from demandcast.features.features_origen import build_origin_dataset
from demandcast.models.baselines import LOOKBACK_DAYS
from demandcast.models.lightgbm_direct import (
    CATEGORICAL_COLUMNS,
    N_TRAINING_ORIGINS,
    LightGBMDirectForecaster,
    _feature_matrix,
)
from demandcast.models.lightgbm_model import (
    DEFAULT_PARAMS,
    NUM_BOOST_ROUND,
    TrainingSummary,
    _fill_pre_launch,
    _prediction_grid,
)

QUANTILE_OUTPUT_COLUMNS = ["id", "date", "quantile", "value", "is_fallback"]
EMPIRICAL_WINDOW_DAYS = 56
# Margen de días para encontrar 56 días con real aunque haya algún día de tienda cerrada.
_EMPIRICAL_LOOKBACK_DAYS = 120


def _check_inputs(
    history: pd.DataFrame, origin: pd.Timestamp, horizon: int, quantiles: Sequence[float]
) -> None:
    """Validaciones comunes: horizonte, cuantiles en (0, 1) y no-fuga de la historia."""
    if horizon < 1 or horizon > HORIZON_DAYS:
        raise ValueError(f"El horizonte debe estar entre 1 y {HORIZON_DAYS}, no {horizon}.")
    if not len(quantiles) or any(not 0.0 < q < 1.0 for q in quantiles):
        raise ValueError(f"Los cuantiles deben estar en (0, 1): {list(quantiles)}.")
    if len(set(quantiles)) != len(quantiles):
        raise ValueError(f"Cuantiles duplicados: {list(quantiles)}.")
    if "date" not in history.columns:
        raise ValueError("A la historia le falta la columna date.")
    if len(history) and pd.to_datetime(history["date"]).max() > origin:
        last = pd.to_datetime(history["date"]).max().date()
        raise ValueError(
            f"Fuga temporal: la historia llega a {last}, posterior al origen {origin.date()}."
        )


def _long_output(
    grid: pd.DataFrame, values: dict[float, np.ndarray], is_fallback: np.ndarray
) -> pd.DataFrame:
    """Une las columnas (una por cuantil, alineadas con `grid`) en formato largo."""
    frames = [
        pd.DataFrame(
            {
                "id": grid["id"].to_numpy(),
                "date": grid["date"].to_numpy(),
                "quantile": float(quantile),
                "value": np.asarray(column, dtype=float),
                "is_fallback": is_fallback,
            }
        )
        for quantile, column in values.items()
    ]
    return pd.concat(frames, ignore_index=True)[QUANTILE_OUTPUT_COLUMNS]


class LightGBMQuantileForecaster:
    """LightGBM cuantílico: un booster por cuantil sobre el mismo conjunto de entrenamiento."""

    name = "lightgbm_quantile"

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        n_training_origins: int = N_TRAINING_ORIGINS,
        params: dict[str, object] | None = None,
        num_boost_round: int = NUM_BOOST_ROUND,
    ) -> None:
        self.con = con
        self.n_training_origins = n_training_origins
        # Los mismos hiperparámetros que lightgbm_direct salvo el objetivo (alpha va por cuantil).
        base = {k: v for k, v in DEFAULT_PARAMS.items() if k != "tweedie_variance_power"}
        self.params = {**base, "objective": "quantile", **(params or {})}
        self.num_boost_round = num_boost_round
        self.last_training: TrainingSummary | None = None
        self.booster_seconds: dict[float, float] = {}
        self._direct = LightGBMDirectForecaster(con, n_training_origins)

    def _training_dataset(self, origin: pd.Timestamp) -> pd.DataFrame:
        """Mismo conjunto que lightgbm_direct (orígenes con o + 28 <= origen, sin cerrados)."""
        return self._direct._training_dataset(origin)

    def fit(
        self, origin: pd.Timestamp, quantiles: Sequence[float]
    ) -> tuple[dict[float, lgb.Booster], dict[str, pd.Index]]:
        """Entrena un booster por cuantil sobre el conjunto del origen y guarda el resumen.

        Devuelve ({cuantil: booster}, categorías de las features categóricas). El conjunto de
        entrenamiento se construye UNA vez por origen y cada booster se entrena con alpha = τ.
        """
        quantiles = [float(q) for q in quantiles]
        if not quantiles:
            raise ValueError("No hay cuantiles que entrenar.")
        started = time.perf_counter()
        training = self._training_dataset(origin)
        if training.empty:
            raise ValueError(f"No hay filas de entrenamiento hasta el origen {origin.date()}.")
        target = training["sales"].to_numpy(dtype="float32")
        features, categories = _feature_matrix(training, None)
        n_rows = len(training)
        del training
        loaded = time.perf_counter()

        dataset = lgb.Dataset(features, label=target, categorical_feature=list(CATEGORICAL_COLUMNS))
        boosters: dict[float, lgb.Booster] = {}
        self.booster_seconds = {}
        for quantile in quantiles:
            fit_started = time.perf_counter()
            boosters[quantile] = lgb.train(
                {**self.params, "alpha": quantile}, dataset, num_boost_round=self.num_boost_round
            )
            self.booster_seconds[quantile] = time.perf_counter() - fit_started
        finished = time.perf_counter()

        self.last_training = TrainingSummary(
            params={**self.params, "quantiles": ",".join(str(q) for q in quantiles)},
            num_boost_round=self.num_boost_round,
            n_rows=n_rows,
            load_seconds=loaded - started,
            train_seconds=finished - loaded,
            feature_importance={},
        )
        return boosters, categories

    def predict_quantiles(
        self,
        history: pd.DataFrame,
        ids: Iterable[str],
        origin: pd.Timestamp | date,
        quantiles: Sequence[float],
        horizon: int = HORIZON_DAYS,
    ) -> pd.DataFrame:
        """Cuantiles brutos de origen+1 .. origen+horizon (history solo valida la no-fuga)."""
        origin_ts = pd.Timestamp(origin).normalize()
        quantiles = [float(q) for q in quantiles]
        _check_inputs(history, origin_ts, horizon, quantiles)
        id_list = list(dict.fromkeys(ids))

        boosters, categories = self.fit(origin_ts, quantiles)
        grid = _prediction_grid(id_list, origin_ts, horizon)
        rows = build_origin_dataset(self.con, [origin_ts], id_list)
        rows = rows[rows["h"] <= horizon]
        rows = normalize_dates(rows.reset_index(drop=True))
        prediction_features = _feature_matrix(rows, categories)[0] if len(rows) else None

        values: dict[float, np.ndarray] = {}
        for quantile in quantiles:
            booster = boosters[quantile]
            if prediction_features is None:  # _fill_pre_launch informa de la rejilla sin filas
                rows["forecast"] = pd.Series(dtype="float64")
            else:
                rows["forecast"] = booster.predict(prediction_features)
            filled = _fill_pre_launch(grid, rows)
            if filled["forecast"].isna().any():
                raise ValueError("El modelo produjo cuantiles NaN.")
            values[quantile] = filled["forecast"].to_numpy()

        history_days = rows.groupby("id")["history_days"].min()
        fallback = (grid["id"].map(history_days).fillna(0) < LOOKBACK_DAYS).to_numpy(dtype=bool)
        return _long_output(grid, values, fallback)


class EmpiricalQuantileBaseline:
    """Cuantil empírico de los últimos 56 días con real, igual para todo el horizonte."""

    name = "empirical_quantile"

    def predict_quantiles(
        self,
        history: pd.DataFrame,
        ids: Iterable[str],
        origin: pd.Timestamp | date,
        quantiles: Sequence[float],
        horizon: int = HORIZON_DAYS,
    ) -> pd.DataFrame:
        """Cuantiles brutos de origen+1 .. origen+horizon."""
        origin_ts = pd.Timestamp(origin).normalize()
        quantiles = [float(q) for q in quantiles]
        _check_inputs(history, origin_ts, horizon, quantiles)
        missing = [column for column in ("id", "sales") if column not in history.columns]
        if missing:
            raise ValueError(f"A la historia le faltan columnas: {missing}.")
        id_list = list(dict.fromkeys(ids))

        dated = normalize_dates(history[["id", "date", "sales"]])
        if dated.duplicated(["id", "date"]).any():
            raise ValueError("La historia tiene (id, date) duplicados.")
        recent = dated[dated["date"] > origin_ts - pd.Timedelta(days=_EMPIRICAL_LOOKBACK_DAYS)]
        # Tienda cerrada (D3): día con ventas totales 0 en la historia; no cuenta como real.
        totals = recent.groupby("date")["sales"].sum(min_count=1)
        closed_dates = totals.index[totals == 0]
        usable = recent[recent["sales"].notna() & ~recent["date"].isin(closed_dates)]
        usable = usable[usable["id"].isin(id_list)].sort_values(["id", "date"])
        rank_from_end = usable.groupby("id").cumcount(ascending=False)
        usable = usable[rank_from_end < EMPIRICAL_WINDOW_DAYS]

        matrix = np.full((len(id_list), EMPIRICAL_WINDOW_DAYS), np.nan)
        rows = pd.Index(id_list).get_indexer(usable["id"])
        columns = usable.groupby("id").cumcount().to_numpy()
        matrix[rows, columns] = usable["sales"].to_numpy(dtype=float)
        available = np.sum(~np.isnan(matrix), axis=1)
        has_history = available > 0

        grid = _prediction_grid(id_list, origin_ts, horizon)
        values: dict[float, np.ndarray] = {}
        for quantile in quantiles:
            per_series = np.zeros(len(id_list))
            if has_history.any():
                per_series[has_history] = np.nanquantile(
                    matrix[has_history], quantile, axis=1, method="higher"
                )
            values[quantile] = np.repeat(per_series, horizon)
        fallback = np.repeat(~has_history, horizon)
        return _long_output(grid, values, fallback)
