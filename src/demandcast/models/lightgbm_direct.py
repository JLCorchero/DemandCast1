"""Modelo LightGBM directo con features de ventas calculadas desde el origen.

Uso (la 3.5 lo conectará al runner):

    model = LightGBMDirectForecaster(con)       # con: conexión DuckDB con features_daily
    model.predict(history, ids, origin)         # -> [id, date, forecast, is_fallback]

Cómo funciona:
- Un único modelo global y directo (sin recursión) que se REENTRENA en cada predict con el
  conjunto de `build_origin_dataset(con, training_origins(origin, n))`: una fila por (origen
  pasado, serie, h = 1..28). Los orígenes de entrenamiento cumplen `o + 28 <= origen`, así que
  ningún objetivo de entrenamiento pasa del origen del pedido.
- Las features de ventas (última venta, medias, desviación, días a cero, anclas por día de
  semana...) se calculan con ventas hasta el origen, y el día del horizonte `h` es una feature
  más. En predicción se construyen igual con el propio origen del pedido, y las covariables del
  día objetivo (precio, calendario, eventos, SNAP) se conocen de antemano.
- `history` solo se usa para validar la no-fuga (como los baselines): las features salen de la base.
- Los días de tienda cerrada no entran en el entrenamiento (D3). `sales` y `store_closed` no son
  features: el primero es el objetivo y el segundo usa información del propio día.
- Hiperparámetros fijos: los mismos de lightgbm_model (Tweedie, 500 rondas), sin ajuste.

Días previos al lanzamiento: como en lightgbm_model, los días de una serie anteriores a su primer
día con precio no tienen fila y se devuelven con previsión 0; cualquier otra fila ausente es un
ValueError.
"""

import time
from collections.abc import Iterable
from datetime import date

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from demandcast.evaluation.backtesting import HORIZON_DAYS
from demandcast.evaluation.fechas import normalize_dates
from demandcast.features.features_origen import build_origin_dataset, training_origins
from demandcast.models.baselines import LOOKBACK_DAYS, OUTPUT_COLUMNS
from demandcast.models.lightgbm_model import (
    DEFAULT_PARAMS,
    NUM_BOOST_ROUND,
    TrainingSummary,
    _fill_pre_launch,
    _prediction_grid,
)

N_TRAINING_ORIGINS = 52
CATEGORICAL_COLUMNS = ("item_id", "dept_id", "cat_id", "event_name_1", "event_type_1")
NUMERIC_COLUMNS = (
    "h",
    # Ventas hasta el origen.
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
    # Covariables del día objetivo.
    "wday",
    "month",
    "day_of_month",
    "week_of_year",
    "snap_ca",
    "is_event",
    "sell_price",
    "price_change_pct",
    "price_rel_max",
    "days_since_launch",
)
# Lista explícita: nunca sales (objetivo), store_closed (usa el propio día), origin, id ni date.
DIRECT_FEATURE_COLUMNS = (*NUMERIC_COLUMNS, *CATEGORICAL_COLUMNS)


def _feature_matrix(
    rows: pd.DataFrame, categories: dict[str, pd.Index] | None
) -> tuple[pd.DataFrame, dict[str, pd.Index]]:
    """Matriz de features: categóricas con dtype category y el resto en float32.

    Con categories=None (entrenamiento) se toman las de los datos; con las del entrenamiento
    (predicción) un valor no visto pasa a NaN, que LightGBM trata como perdido.
    """
    found: dict[str, pd.Index] = {}
    columns: dict[str, pd.Series] = {}
    for name in DIRECT_FEATURE_COLUMNS:
        if name in CATEGORICAL_COLUMNS:
            column = rows[name].astype("category")
            if categories is not None:
                column = column.cat.set_categories(categories[name])
            found[name] = column.cat.categories
            columns[name] = column
        else:
            columns[name] = rows[name].astype("float32")
    return pd.DataFrame(columns), found


class LightGBMDirectForecaster:
    """LightGBM directo (features desde el origen, h como feature), reentrenado en cada predict."""

    name = "lightgbm_direct"

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        n_training_origins: int = N_TRAINING_ORIGINS,
        params: dict[str, object] | None = None,
        num_boost_round: int = NUM_BOOST_ROUND,
    ) -> None:
        self.con = con
        self.n_training_origins = n_training_origins
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.last_training: TrainingSummary | None = None

    def _training_dataset(self, origin: pd.Timestamp) -> pd.DataFrame:
        """Entrenamiento: orígenes con o + 28 <= origen, sin tienda cerrada y con ventas."""
        origins = training_origins(origin, self.n_training_origins)
        dataset = build_origin_dataset(self.con, origins)
        return dataset[~dataset["store_closed"] & dataset["sales"].notna()]

    def fit(self, origin: pd.Timestamp) -> tuple[lgb.Booster, dict[str, pd.Index]]:
        """Entrena con el pasado del origen y guarda el resumen en last_training.

        Devuelve (booster, categorías de las features categóricas) para que el llamador pueda
        predecir alineando las categóricas del objetivo con `_feature_matrix` (aviso de la 5.1).
        """
        started = time.perf_counter()
        rows = self._training_dataset(origin)
        if rows.empty:
            raise ValueError(f"No hay filas de entrenamiento hasta el origen {origin.date()}.")
        target = rows["sales"].to_numpy(dtype="float32")
        features, categories = _feature_matrix(rows, None)
        n_rows = len(rows)
        del rows
        loaded = time.perf_counter()

        dataset = lgb.Dataset(features, label=target, categorical_feature=list(CATEGORICAL_COLUMNS))
        booster = lgb.train(self.params, dataset, num_boost_round=self.num_boost_round)
        finished = time.perf_counter()

        importance = booster.feature_importance(importance_type="gain")
        self.last_training = TrainingSummary(
            params=dict(self.params),
            num_boost_round=self.num_boost_round,
            n_rows=n_rows,
            load_seconds=loaded - started,
            train_seconds=finished - loaded,
            feature_importance=dict(
                zip(booster.feature_name(), map(float, importance), strict=True)
            ),
        )
        return booster, categories

    def predict(
        self,
        history: pd.DataFrame,
        ids: Iterable[str],
        origin: pd.Timestamp | date,
        horizon: int = HORIZON_DAYS,
    ) -> pd.DataFrame:
        """Previsión de origen+1 .. origen+horizon para cada id de ids.

        history solo se usa para comprobar que no llega más allá del origen.
        """
        if horizon < 1 or horizon > HORIZON_DAYS:
            raise ValueError(f"El horizonte debe estar entre 1 y {HORIZON_DAYS}, no {horizon}.")
        if "date" not in history.columns:
            raise ValueError("A la historia le falta la columna date.")
        origin_ts = pd.Timestamp(origin).normalize()
        if len(history) and pd.to_datetime(history["date"]).max() > origin_ts:
            last = pd.to_datetime(history["date"]).max().date()
            raise ValueError(
                f"Fuga temporal: la historia llega a {last}, "
                f"posterior al origen {origin_ts.date()}."
            )
        id_list = list(dict.fromkeys(ids))

        booster, categories = self.fit(origin_ts)
        grid = _prediction_grid(id_list, origin_ts, horizon)
        rows = build_origin_dataset(self.con, [origin_ts], id_list)
        rows = rows[rows["h"] <= horizon]
        rows = normalize_dates(rows.reset_index(drop=True))
        if rows.empty:  # LightGBM no predice sobre una matriz vacía; _fill_pre_launch lo reporta.
            rows["forecast"] = pd.Series(dtype="float64")
        else:
            features, _ = _feature_matrix(rows, categories)
            rows["forecast"] = np.clip(booster.predict(features), 0.0, None)

        result = _fill_pre_launch(grid, rows)
        # history_days es constante por serie en un origen; NaN (serie sin historia) = fallback.
        history_days = rows.groupby("id")["history_days"].min()
        fallback = result["id"].map(history_days).fillna(0) < LOOKBACK_DAYS
        result["is_fallback"] = fallback.astype(bool)
        if result["forecast"].isna().any():
            raise ValueError("El modelo produjo previsiones NaN.")
        return result[OUTPUT_COLUMNS]
