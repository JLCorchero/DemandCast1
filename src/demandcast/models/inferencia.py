"""Inferencia pura con los artefactos del entrenamiento final (tarea 5.2).

Sin la base DuckDB ni MLflow: la API (5.4) carga los artefactos con `load_artifacts` y predice
por petición con `predict_from_artifacts`. Los artefactos los escribe
`demandcast.models.entrenamiento_final` y viven fuera de Git (`artifacts/forecast/`).

La salida de `predict_from_artifacts` por fila es:

    id, date, h, mean, lo_80, hi_80, order_qty

con `mean` (media, recortada a ≥ 0), `lo_80`/`hi_80` (intervalo del 80 % continuo y calibrado
con CQR por categoría) y `order_qty` (pedido por cuantil τ_c calibrado y redondeado, entero).
El posproceso es el mismo de la 4.3 (I1-I4): recorte, reordenación de los 7 cuantiles, CQR con
los Q̂ guardados y regla de redondeo `nearest`.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np
import pandas as pd

from demandcast.evaluation.fechas import normalize_dates
from demandcast.evaluation.intervalos import (
    INTERVAL_LEVELS,
    apply_interval_offsets,
    apply_order_offsets,
    rearrange,
    round_order,
)
from demandcast.models.lightgbm_direct import CATEGORICAL_COLUMNS, _feature_matrix

# Nivel del intervalo que devuelve la API (I2: el 80 % es el principal).
INTERVAL_LEVEL = 0.80
LOW_QUANTILE, HIGH_QUANTILE = INTERVAL_LEVELS[INTERVAL_LEVEL]

OUTPUT_COLUMNS = ["id", "date", "h", "mean", "lo_80", "hi_80", "order_qty"]

# Nombres de los archivos de artefactos (una sola definición, compartida con entrenamiento_final).
MEAN_MODEL_FILE = "mean_model.txt"
QUANTILE_MODEL_PREFIX = "quantile_model_"
FUTURE_FEATURES_FILE = "future_features.parquet"
RECENT_HISTORY_FILE = "recent_history.parquet"
METADATA_FILE = "metadata.json"
REFERENCE_FORECAST_FILE = "reference_forecast.parquet"


def quantile_filename(quantile: float) -> str:
    """Nombre del archivo del booster de un cuantil: `quantile_model_<q>.txt`."""
    return f"{QUANTILE_MODEL_PREFIX}{quantile}.txt"


@dataclass
class ForecastArtifacts:
    """Todo lo que `predict_from_artifacts` necesita para prever el futuro sin la base."""

    mean_booster: lgb.Booster
    quantile_boosters: dict[float, lgb.Booster]
    categories: dict[str, pd.Index]  # categorías de cada columna categórica (del entrenamiento)
    future_rows: pd.DataFrame  # [id, date, h, cat_id] + DIRECT_FEATURE_COLUMNS
    recent_history: pd.DataFrame  # [id, date, sales]
    metadata: dict
    interval_offsets: dict[str, float]  # Q̂ del intervalo 80 % por categoría
    order_offsets: dict[str, float]  # Q̂ del pedido por categoría
    tau_by_category: dict[str, float]
    rounding_rule: str


def _read_parquet(path: Path) -> pd.DataFrame:
    """Lee un parquet con DuckDB en memoria (D5), como el resto del proyecto."""
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        return con.execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()


def load_artifacts(directory: str | Path) -> ForecastArtifacts:
    """Carga los artefactos de un directorio (los escribe `entrenamiento_final`)."""
    directory = Path(directory)
    metadata = json.loads((directory / METADATA_FILE).read_text(encoding="utf-8"))

    mean_booster = lgb.Booster(model_file=str(directory / MEAN_MODEL_FILE))
    quantile_boosters = {
        float(quantile): lgb.Booster(model_file=str(directory / quantile_filename(float(quantile))))
        for quantile in metadata["quantiles"]
    }
    future_rows = normalize_dates(_read_parquet(directory / FUTURE_FEATURES_FILE))
    future_rows["h"] = future_rows["h"].astype("int32")
    recent_history = normalize_dates(_read_parquet(directory / RECENT_HISTORY_FILE))

    categories = {
        column: pd.Index(metadata["categories"][column]) for column in CATEGORICAL_COLUMNS
    }
    interval_offsets = {
        str(category): float(info["q_hat"])
        for category, info in metadata["interval_offsets_80"].items()
    }
    order_offsets = {
        str(category): float(info["q_hat"]) for category, info in metadata["order_offsets"].items()
    }
    tau_by_category = {
        str(category): float(tau) for category, tau in metadata["tau_by_category"].items()
    }
    return ForecastArtifacts(
        mean_booster=mean_booster,
        quantile_boosters=quantile_boosters,
        categories=categories,
        future_rows=future_rows,
        recent_history=recent_history,
        metadata=metadata,
        interval_offsets=interval_offsets,
        order_offsets=order_offsets,
        tau_by_category=tau_by_category,
        rounding_rule=metadata["rounding_rule"],
    )


def order_quantile_column(
    ordered: pd.DataFrame, cat_id: pd.Series, tau_by_category: Mapping[str, float]
) -> np.ndarray:
    """Pedido continuo por fila: el cuantil τ_c de la categoría de cada fila (I4).

    `ordered`: tabla ancha con una columna por cuantil, alineada con `cat_id` por filas. Una
    categoría sin τ_c → `ValueError` (nunca se dejan filas sin valor).
    """
    categories = cat_id.to_numpy()
    unknown = sorted(set(categories) - set(tau_by_category))
    if unknown:
        raise ValueError(f"Categorías sin cuantil de pedido τ_c: {unknown}.")
    order_cont = np.full(len(categories), np.nan)
    for category, tau in tau_by_category.items():
        mask = categories == category
        order_cont[mask] = ordered[tau].to_numpy()[mask]
    return order_cont


def apply_quantile_postprocess(
    ordered: pd.DataFrame,
    cat_id: pd.Series,
    interval_offsets: Mapping[str, float],
    order_offsets: Mapping[str, float],
    tau_by_category: Mapping[str, float],
    rounding_rule: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """De los cuantiles ya reordenados a (lo_80, hi_80, order_qty) por fila.

    `ordered`: tabla ancha con una columna por cuantil (ya recortada y reordenada por
    `rearrange`), alineada con `cat_id` por filas. Devuelve el intervalo 80 % calibrado
    (continuo) y el pedido redondeado (entero), aplicando los Q̂ guardados por categoría.
    """
    interval_target = pd.DataFrame(
        {
            "cat_id": cat_id.to_numpy(),
            "lo": ordered[LOW_QUANTILE].to_numpy(),
            "hi": ordered[HIGH_QUANTILE].to_numpy(),
        }
    )
    calibrated, _ = apply_interval_offsets(interval_target, interval_offsets)

    order_cont = order_quantile_column(ordered, cat_id, tau_by_category)
    order_target = pd.DataFrame({"cat_id": cat_id.to_numpy(), "order": order_cont})
    order_cal = apply_order_offsets(order_target, order_offsets)
    order_qty = round_order(order_cal, rounding_rule).astype("int64")

    return calibrated["lo"].to_numpy(), calibrated["hi"].to_numpy(), order_qty


def predict_from_artifacts(
    artifacts: ForecastArtifacts, ids: Iterable[str] | None = None
) -> pd.DataFrame:
    """Previsión del futuro (media, intervalo 80 % y pedido) para `ids` (None = todas).

    Devuelve `[id, date, h, mean, lo_80, hi_80, order_qty]` ordenado por id y date. `ids` acepta
    el `id` completo; un id desconocido → `ValueError` (la 5.4 lo convertirá en 404).
    """
    rows = artifacts.future_rows
    if ids is not None:
        id_list = list(dict.fromkeys(ids))
        if not id_list:
            raise ValueError("ids está vacío: pásalo como None para predecir todas las series.")
        unknown = sorted(set(id_list) - set(rows["id"]))
        if unknown:
            raise ValueError(f"Series desconocidas: {', '.join(unknown)}.")
        rows = rows[rows["id"].isin(id_list)]

    features, _ = _feature_matrix(rows, artifacts.categories)
    mean = np.clip(artifacts.mean_booster.predict(features), 0.0, None)

    # Cuantiles brutos -> recorte y reordenación (I1, igual que en la 4.3).
    quantiles = sorted(artifacts.quantile_boosters)
    raw = {
        quantile: artifacts.quantile_boosters[quantile].predict(features) for quantile in quantiles
    }
    ordered = rearrange(pd.DataFrame(raw, index=rows.index)[quantiles])

    lo_80, hi_80, order_qty = apply_quantile_postprocess(
        ordered,
        rows["cat_id"],
        artifacts.interval_offsets,
        artifacts.order_offsets,
        artifacts.tau_by_category,
        artifacts.rounding_rule,
    )

    result = pd.DataFrame(
        {
            "id": rows["id"].to_numpy(),
            "date": rows["date"].to_numpy(),
            "h": rows["h"].to_numpy(),
            "mean": mean,
            "lo_80": lo_80,
            "hi_80": hi_80,
            "order_qty": order_qty,
        }
    )
    return result.sort_values(["id", "date"], kind="stable").reset_index(drop=True)[OUTPUT_COLUMNS]
