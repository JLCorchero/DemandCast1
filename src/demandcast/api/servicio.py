"""Funciones puras de la API (5.4): resolución de ids, aviso y construcción de respuestas.

Sin FastAPI, sin DuckDB, sin MLflow y sin shap: aquí vive la lógica que se puede probar aislada.
`app.py` solo orquesta (lifespan + rutas) y llama a estas funciones. Las respuestas son `dict` que
FastAPI serializa tal cual.
"""

from dataclasses import dataclass

import pandas as pd

from demandcast.evaluation.coste import OVERSTOCK_RATE, STOCKOUT_MARGIN
from demandcast.models.explicacion import phi_column
from demandcast.models.lightgbm_direct import DIRECT_FEATURE_COLUMNS

# Límite de ids por petición a /forecast (decisión del usuario, 2026-11-24).
MAX_IDS_PER_REQUEST = 100
# Umbral de días sin ventas a partir del cual se avisa (decisión del usuario, 2026-11-24).
STALE_SALES_DAYS = 28
# Nivel del intervalo que devuelve la API (el 80 % es el principal, I2).
INTERVAL_LEVEL = 0.80


class UnknownSeriesError(ValueError):
    """Ids (completos o `item_id`) que no corresponden a ninguna serie conocida."""

    def __init__(self, unknown: list[str]) -> None:
        self.unknown = sorted(set(unknown))
        super().__init__(f"Series desconocidas: {', '.join(self.unknown)}.")


@dataclass(frozen=True)
class SeriesMeta:
    """Metadatos de una serie que la respuesta de /forecast necesita (de `future_rows`)."""

    item_id: str
    cat_id: str
    days_since_last_sale: float


def build_indexes(
    future_rows: pd.DataFrame,
) -> tuple[dict[str, str], dict[str, str], dict[str, SeriesMeta]]:
    """Mapas `item_id → id`, `id → item_id` y metadatos por id, comprobando la correspondencia 1:1.

    Hay una sola tienda, así que cada `item_id` debe corresponder a un único `id`; si no, error.
    """
    pairs = future_rows[["id", "item_id"]].drop_duplicates()
    if pairs["item_id"].nunique() != len(pairs):
        raise ValueError(
            "La correspondencia item_id → id no es 1:1 (debería haber una sola tienda)."
        )
    item_to_id = dict(zip(pairs["item_id"], pairs["id"], strict=True))
    id_to_item = dict(zip(pairs["id"], pairs["item_id"], strict=True))

    h1 = future_rows[future_rows["h"] == 1][["id", "item_id", "cat_id", "days_since_last_sale"]]
    meta = {
        row.id: SeriesMeta(
            item_id=row.item_id,
            cat_id=row.cat_id,
            days_since_last_sale=float(row.days_since_last_sale),
        )
        for row in h1.itertuples()
    }
    return item_to_id, id_to_item, meta


def resolve_series_ids(
    ids: list[str], id_to_item: dict[str, str], item_to_id: dict[str, str]
) -> list[str]:
    """Resuelve cada elemento (id completo o `item_id`) a su `id`, sin duplicados y en orden.

    Si alguno es desconocido, lanza `UnknownSeriesError` con **todos** los desconocidos (ordenados);
    no se devuelve ninguna previsión.
    """
    resolved: list[str] = []
    unknown: list[str] = []
    for element in ids:
        if element in id_to_item:
            target = element
        elif element in item_to_id:
            target = item_to_id[element]
        else:
            unknown.append(element)
            continue
        if target not in resolved:
            resolved.append(target)
    if unknown:
        raise UnknownSeriesError(unknown)
    return resolved


def warning_for(days_since_last_sale: float | None) -> str | None:
    """Aviso informativo de serie sin ventas recientes (no cambia previsión ni pedido)."""
    if days_since_last_sale is None or pd.isna(days_since_last_sale):
        return None
    days = int(days_since_last_sale)
    if days < STALE_SALES_DAYS:
        return None
    return (
        f"Sin ventas en los últimos {days} días: posible rotura de stock o producto descatalogado. "
        "La previsión y el pedido no lo tienen en cuenta."
    )


def _date_text(value) -> str:
    """Fecha `datetime64[ns]` como texto `YYYY-MM-DD`."""
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def build_history_index(recent_history: pd.DataFrame) -> dict[str, list[dict[str, object]]]:
    """Pre-indexa la historia reciente por `id` ordenada por fecha (O(1) por petición)."""
    ordered = recent_history.sort_values(["id", "date"], kind="stable")
    index: dict[str, list[dict[str, object]]] = {}
    for series_id, group in ordered.groupby("id", sort=False):
        index[str(series_id)] = [
            {"date": _date_text(row.date), "sales": int(row.sales)} for row in group.itertuples()
        ]
    return index


def build_forecast_response(
    artifacts,
    resolved_ids: list[str],
    forecast: pd.DataFrame,
    meta: dict[str, SeriesMeta],
    include_history: bool,
    history_index: dict[str, list[dict[str, object]]] | None = None,
) -> dict:
    """Respuesta completa de `/forecast` a partir de la previsión ya calculada."""
    series = []
    for series_id in resolved_ids:
        info = meta[series_id]
        rows = forecast[forecast["id"] == series_id]
        forecast_list = [
            {
                "date": _date_text(row.date),
                "h": int(row.h),
                "mean": float(row.mean),
                "lo_80": float(row.lo_80),
                "hi_80": float(row.hi_80),
                "order_qty": int(row.order_qty),
            }
            for row in rows.itertuples()
        ]
        history = None
        if include_history:
            if history_index is not None:
                history = history_index.get(series_id, [])
            else:
                history_rows = artifacts.recent_history[
                    artifacts.recent_history["id"] == series_id
                ].sort_values("date", kind="stable")
                history = [
                    {"date": _date_text(row.date), "sales": int(row.sales)}
                    for row in history_rows.itertuples()
                ]
        series.append(
            {
                "id": series_id,
                "item_id": info.item_id,
                "cat_id": info.cat_id,
                "tau": artifacts.tau_by_category[info.cat_id],
                "days_since_last_sale": int(info.days_since_last_sale),
                "warning": warning_for(info.days_since_last_sale),
                "forecast": forecast_list,
                "history": history,
            }
        )
    return {
        "origin": artifacts.metadata["origin"],
        "model_version": artifacts.metadata["model_version"],
        "interval_level": INTERVAL_LEVEL,
        "rounding_rule": artifacts.rounding_rule,
        "series": series,
    }


def build_series_list_response(meta: dict[str, SeriesMeta]) -> dict:
    """Respuesta de `GET /series`: todas las series ordenadas por `id`, sin predecir nada.

    Es un listado a partir de los metadatos ya calculados al arrancar (`app.state.meta`): no llama
    a `predict_from_artifacts`. `days_since_last_sale` (entero) y `warning` deben coincidir con los
    que devuelve `/forecast` para la misma serie.
    """
    series = [
        {
            "id": series_id,
            "item_id": info.item_id,
            "cat_id": info.cat_id,
            "days_since_last_sale": int(info.days_since_last_sale),
            "warning": warning_for(info.days_since_last_sale),
        }
        for series_id, info in sorted(meta.items())
    ]
    return {"n_series": len(series), "series": series}


def build_explain_response(explanation) -> dict:
    """Respuesta de `/explain/{id}` a partir de una `ProductExplanation`."""
    daily = []
    for row in explanation.daily.itertuples(index=False):
        entry = {
            "date": _date_text(row.date),
            "h": int(row.h),
            "base_value": float(row.base_value),
            "raw_score": float(row.raw_score),
        }
        for feature in DIRECT_FEATURE_COLUMNS:
            entry[phi_column(feature)] = float(getattr(row, phi_column(feature)))
        daily.append(entry)

    summary = [
        {
            "feature": row.feature,
            "value": row.value,
            "mean_shap": float(row.mean_shap),
            "factor": float(row.factor),
            "mean_abs_shap": float(row.mean_abs_shap),
        }
        for row in explanation.summary.itertuples()
    ]
    return {
        "id": explanation.series_id,
        "base_value": float(explanation.base_value),
        "mean_forecast": float(explanation.mean_forecast),
        "summary": summary,
        "daily": daily,
    }


def build_overview_response(artifacts, meta: dict[str, SeriesMeta]) -> dict:
    """Resumen ejecutivo de la tienda CA_1: conteos por categoría, supuestos de coste y alertas."""
    by_category: dict[str, list[tuple[str, SeriesMeta]]] = {}
    warnings: list[dict] = []

    for series_id, info in sorted(meta.items()):
        by_category.setdefault(info.cat_id, []).append((series_id, info))
        msg = warning_for(info.days_since_last_sale)
        if msg is not None:
            warnings.append(
                {
                    "id": series_id,
                    "item_id": info.item_id,
                    "cat_id": info.cat_id,
                    "days_since_last_sale": int(info.days_since_last_sale),
                    "warning": msg,
                }
            )

    warnings.sort(key=lambda item: (-item["days_since_last_sale"], item["item_id"]))

    categories = []
    for cat_id in sorted(by_category):
        entries = by_category[cat_id]
        n_cat = len(entries)
        n_warn = sum(1 for _, info in entries if warning_for(info.days_since_last_sale) is not None)
        avg_days = sum(float(info.days_since_last_sale) for _, info in entries) / n_cat
        categories.append(
            {
                "cat_id": cat_id,
                "n_series": n_cat,
                "n_warnings": n_warn,
                "tau": float(artifacts.tau_by_category[cat_id]),
                "stockout_margin": float(STOCKOUT_MARGIN[cat_id]),
                "overstock_rate": float(OVERSTOCK_RATE[cat_id]),
                "avg_days_since_last_sale": round(avg_days, 2),
            }
        )

    metadata = artifacts.metadata
    return {
        "origin": metadata["origin"],
        "horizon": int(metadata["horizon"]),
        "model_version": metadata["model_version"],
        "n_series": len(meta),
        "n_warnings": len(warnings),
        "stale_sales_days": STALE_SALES_DAYS,
        "categories": categories,
        "warnings": warnings,
    }
