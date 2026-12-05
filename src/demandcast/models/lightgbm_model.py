"""Modelo LightGBM global con la interfaz común de previsión.

Uso (la 3.3 lo conectará al runner):

    model = LightGBMForecaster(con)             # con: conexión DuckDB con features_daily
    model.predict(history, ids, origin)         # -> [id, date, forecast, is_fallback]

Cómo funciona:
- Un modelo global (todas las series juntas) que se REENTRENA en cada predict con las filas de
  features_daily anteriores o iguales al origen. Así cada origen solo ve su pasado.
- Predice los 28 días del horizonte de una vez, sin recursión: todas las features de ventas son
  lags >= 28 días (sql/06_features.sql), así que existen en el origen. Las covariables del día
  predicho (precio, calendario, eventos, SNAP) se conocen de antemano.
- `history` solo se usa para validar la no-fuga (como los baselines): el modelo lee sus features de
  la base, porque la historia del split no las trae.
- Los días de tienda cerrada no entran en el entrenamiento (D3: no son demanda). `sales` y
  `store_closed` no son features: el primero es el objetivo y el segundo usa información del
  propio día.

Días previos al lanzamiento: features_daily no tiene filas de una serie antes de su primer día con
precio (recorte de sql/03), así que una serie lanzada dentro del horizonte no tiene features para
sus días previos. Esos días se devuelven con previsión 0 (el producto aún no estaba a la venta, como
hacen los baselines con series sin historia) y las métricas los ignoran porque no hay real (D6).
Cualquier otra fila ausente (un hueco tras el lanzamiento, o una serie sin ninguna fila) es un
ValueError: evaluar solo los días con fila escondería sus errores.
"""

import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from demandcast.evaluation.backtesting import HORIZON_DAYS
from demandcast.evaluation.fechas import normalize_dates
from demandcast.models.baselines import LOOKBACK_DAYS, OUTPUT_COLUMNS

# Categóricas (dtype category con las mismas categorías en entrenamiento y predicción).
CATEGORICAL_COLUMNS = ("item_id", "dept_id", "cat_id", "event_name_1", "event_type_1")
NUMERIC_COLUMNS = (
    "wday",
    "month",
    "year",
    "day_of_month",
    "week_of_year",
    "snap_ca",
    "is_event",
    "sell_price",
    "price_change_pct",
    "price_rel_max",
    "days_since_launch",
    "lag_28",
    "lag_35",
    "lag_42",
    "lag_49",
    "lag_56",
    "rmean_7_lag28",
    "rmean_28_lag28",
    "rmean_56_lag28",
    "rstd_28_lag28",
)
# Lista explícita: nunca sales (objetivo), store_closed (usa el propio día), id, date ni d.
FEATURE_COLUMNS = (*CATEGORICAL_COLUMNS, *NUMERIC_COLUMNS)

# Hiperparámetros fijos y razonables, sin ajuste sobre las ventanas de backtesting (fase 3).
# Tweedie con power 1,1: demanda no negativa con muchos ceros. Sin early stopping: no hay
# validación separada.
DEFAULT_PARAMS: dict[str, object] = {
    "objective": "tweedie",
    "tweedie_variance_power": 1.1,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 0.1,
    "seed": 42,
    "deterministic": True,
    "verbose": -1,
}
NUM_BOOST_ROUND = 500

_FEATURE_LIST = ", ".join(FEATURE_COLUMNS)
# date y store_closed no son features: se leen para poder comprobar las reglas del conjunto.
# Sin ORDER BY: DuckDB preserva el orden de inserción (id, date) de features_daily, y mantener el
# mismo orden de filas hace determinista el entrenamiento (el bagging elige filas por posición).
TRAINING_QUERY = f"""
SELECT date, store_closed, sales, {_FEATURE_LIST}
FROM features_daily
WHERE date <= ? AND NOT store_closed AND sales IS NOT NULL
"""
PREDICTION_QUERY = f"""
SELECT id, date, {_FEATURE_LIST}
FROM features_daily
WHERE date > ? AND date <= ? AND id IN (SELECT UNNEST(?))
"""
# Días con fila de cada serie en la ventana de LOOKBACK_DAYS que acaba en el origen.
OBSERVED_QUERY = """
SELECT id, COUNT(*) AS observed
FROM features_daily
WHERE date > ? AND date <= ? AND id IN (SELECT UNNEST(?))
GROUP BY id
"""


@dataclass(frozen=True)
class TrainingSummary:
    """Lo que se guarda de cada entrenamiento y la 3.3 registrará en MLflow."""

    params: dict[str, object]
    num_boost_round: int
    n_rows: int
    load_seconds: float
    train_seconds: float
    feature_importance: dict[str, float]  # ganancia (gain) por feature


def _training_rows(con: duckdb.DuckDBPyConnection, origin: pd.Timestamp) -> pd.DataFrame:
    """Filas de entrenamiento: date <= origen, sin tienda cerrada y con ventas.

    Es la regla de no-fuga del modelo: ninguna fila posterior al origen. Devuelve también
    date y store_closed (que no son features) para poder comprobarlo en los tests.
    """
    return con.execute(TRAINING_QUERY, [origin.date()]).df()


def _feature_matrix(
    rows: pd.DataFrame, categories: dict[str, pd.Index] | None
) -> tuple[pd.DataFrame, dict[str, pd.Index]]:
    """Matriz de features: categóricas con dtype category y el resto en float32.

    Con categories=None (entrenamiento) se toman las de los datos; con las categorías del
    entrenamiento (predicción) un valor no visto pasa a NaN, que LightGBM trata como perdido.
    Los números van en float32 para que la matriz de ~4,7 M filas ocupe la mitad.
    """
    found: dict[str, pd.Index] = {}
    columns: dict[str, pd.Series] = {}
    for name in FEATURE_COLUMNS:
        if name in CATEGORICAL_COLUMNS:
            column = rows[name].astype("category")
            if categories is not None:
                column = column.cat.set_categories(categories[name])
            found[name] = column.cat.categories
            columns[name] = column
        else:
            columns[name] = rows[name].astype("float32")
    return pd.DataFrame(columns), found


class LightGBMForecaster:
    """LightGBM global que cumple la interfaz Forecaster y se reentrena en cada predict."""

    name = "lightgbm_lag28"

    def __init__(
        self,
        con: duckdb.DuckDBPyConnection,
        params: dict[str, object] | None = None,
        num_boost_round: int = NUM_BOOST_ROUND,
    ) -> None:
        self.con = con
        self.params = {**DEFAULT_PARAMS, **(params or {})}
        self.num_boost_round = num_boost_round
        self.last_training: TrainingSummary | None = None

    def _fit(self, origin: pd.Timestamp) -> tuple[lgb.Booster, dict[str, pd.Index]]:
        """Entrena con el pasado del origen y guarda el resumen en last_training."""
        started = time.perf_counter()
        rows = _training_rows(self.con, origin)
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

    def _is_fallback(self, ids: list[str], origin: pd.Timestamp) -> dict[str, bool]:
        """True si la serie tiene menos de 28 días con datos hasta el origen (como la MA 28)."""
        start = (origin - pd.Timedelta(days=LOOKBACK_DAYS)).date()
        observed = self.con.execute(OBSERVED_QUERY, [start, origin.date(), ids]).fetchall()
        counts = dict(observed)
        return {series_id: counts.get(series_id, 0) < LOOKBACK_DAYS for series_id in ids}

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
        if horizon < 1:
            raise ValueError(f"El horizonte debe ser positivo, no {horizon}.")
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

        booster, categories = self._fit(origin_ts)
        grid = _prediction_grid(id_list, origin_ts, horizon)
        rows = self.con.execute(
            PREDICTION_QUERY,
            [origin_ts.date(), (origin_ts + pd.Timedelta(days=horizon)).date(), id_list],
        ).df()
        rows = normalize_dates(rows)
        if rows.empty:  # LightGBM no predice sobre una matriz vacía; _fill_pre_launch lo reporta.
            rows["forecast"] = pd.Series(dtype="float64")
        else:
            features, _ = _feature_matrix(rows, categories)
            rows["forecast"] = np.clip(booster.predict(features), 0.0, None)

        result = _fill_pre_launch(grid, rows)
        fallback = self._is_fallback(id_list, origin_ts)
        result["is_fallback"] = result["id"].map(fallback).astype(bool)
        if result["forecast"].isna().any():
            raise ValueError("El modelo produjo previsiones NaN.")
        return result[OUTPUT_COLUMNS]


def _prediction_grid(ids: list[str], origin: pd.Timestamp, horizon: int) -> pd.DataFrame:
    """Rejilla id × día (origen+1 .. origen+horizon), con date datetime64[ns]."""
    dates = origin + pd.to_timedelta(np.arange(1, horizon + 1), unit="D")
    return pd.DataFrame(
        {
            "id": np.repeat(np.asarray(ids, dtype=object), horizon),
            "date": np.tile(dates.to_numpy().astype("datetime64[ns]"), len(ids)),
        }
    )


def _fill_pre_launch(grid: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Une la rejilla con las previsiones; los días previos al lanzamiento valen 0.

    El lanzamiento de cada serie se deduce de sus propias filas (date − days_since_launch). Un
    (id, date) sin fila a partir de esa fecha, o un id sin ninguna fila, es un ValueError.
    """
    launch = (
        (rows["date"] - pd.to_timedelta(rows["days_since_launch"], unit="D"))
        .groupby(rows["id"])
        .min()
    )
    merged = grid.merge(
        rows[["id", "date", "forecast"]],
        on=["id", "date"],
        how="left",
        indicator=True,
        validate="1:1",
    )
    missing = merged["_merge"] == "left_only"
    merged = merged.drop(columns="_merge")
    if not missing.any():
        return merged

    first_day = merged["id"].map(launch)
    unexplained = missing & ~(first_day.notna() & (merged["date"] < first_day))
    if unexplained.any():
        examples = merged.loc[unexplained, ["id", "date"]].head(3)
        shown = ", ".join(f"({row.id}, {row.date:%Y-%m-%d})" for row in examples.itertuples())
        raise ValueError(
            f"{int(unexplained.sum())} (id, date) pedidos no tienen fila en features_daily "
            f"(p. ej. {shown}) y no son días previos al lanzamiento."
        )
    merged.loc[missing, "forecast"] = 0.0
    return merged
