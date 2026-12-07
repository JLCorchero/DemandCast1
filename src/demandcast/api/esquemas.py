"""Modelos Pydantic de la API (peticiones y respuestas tipadas para OpenAPI/Swagger)."""

from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator

from demandcast.api.servicio import MAX_ID_LENGTH, MAX_IDS_PER_REQUEST


class ErrorResponse(BaseModel):
    """Cuerpo de los errores 404 (`detail` con el motivo en español)."""

    detail: str


class ForecastRequest(BaseModel):
    """Cuerpo de `POST /forecast`."""

    # Los límites solo se documentan en el OpenAPI; la validación real está en `_limitar_ids`.
    ids: Annotated[
        list[Annotated[str, Field(min_length=1, max_length=MAX_ID_LENGTH)]],
        Field(
            json_schema_extra={
                "minItems": 1,
                "maxItems": MAX_IDS_PER_REQUEST,
                "description": "Ids de serie (id completo o item_id); sin duplicados.",
            }
        ),
    ]
    include_history: bool = False

    @field_validator("ids")
    @classmethod
    def _limitar_ids(cls, value: list[str]) -> list[str]:
        # El límite se aplica a la lista enviada, antes de quitar duplicados.
        if not value:
            raise ValueError("La lista de ids no puede estar vacía.")
        if len(value) > MAX_IDS_PER_REQUEST:
            raise ValueError(
                f"Como máximo se admiten {MAX_IDS_PER_REQUEST} ids por petición; "
                f"se recibieron {len(value)}."
            )
        return value


class HealthResponse(BaseModel):
    """Respuesta de `GET /health`."""

    status: str
    model_version: str
    origin: str
    horizon: int
    n_series: int
    created_at: str


class SeriesListItem(BaseModel):
    """Elemento del catálogo devuelto por `GET /series`."""

    id: str
    item_id: str
    cat_id: str
    days_since_last_sale: int | None  # None: nunca vendió hasta el origen
    warning: str | None


class SeriesListResponse(BaseModel):
    """Respuesta de `GET /series`."""

    n_series: int
    series: list[SeriesListItem]


class ForecastPoint(BaseModel):
    """Un día previsto del horizonte (media, intervalo 80 % y pedido recomendado)."""

    date: str
    h: int
    mean: float
    lo_80: float
    hi_80: float
    order_qty: int


class HistoryPoint(BaseModel):
    """Un día de venta histórica reciente."""

    date: str
    sales: int


class ForecastSeriesItem(BaseModel):
    """Previsión completa e historia opcional de una serie."""

    id: str
    item_id: str
    cat_id: str
    tau: float
    days_since_last_sale: int | None  # None: nunca vendió hasta el origen
    warning: str | None
    forecast: list[ForecastPoint]
    history: list[HistoryPoint] | None


class ForecastResponse(BaseModel):
    """Respuesta de `POST /forecast`."""

    origin: str
    model_version: str
    interval_level: float
    rounding_rule: str
    series: list[ForecastSeriesItem]


class ShapSummaryItem(BaseModel):
    """Contribución SHAP agregada por feature en los 28 días."""

    feature: str
    value: str
    mean_shap: float
    factor: float
    mean_abs_shap: float


class ExplainResponse(BaseModel):
    """Respuesta de `GET /explain/{series_id}`."""

    id: str
    base_value: float
    mean_forecast: float
    summary: list[ShapSummaryItem]
    daily: list[dict[str, Any]]


class CategoryOverview(BaseModel):
    """Resumen por categoría para la vista ejecutiva."""

    cat_id: str
    n_series: int
    n_warnings: int
    tau: float
    stockout_margin: float
    overstock_rate: float
    avg_days_since_last_sale: float | None  # None: ninguna serie de la categoría vendió


class OverviewResponse(BaseModel):
    """Respuesta de `GET /overview`: métricas ejecutivas y alertas de la tienda."""

    origin: str
    horizon: int
    model_version: str
    n_series: int
    n_warnings: int
    stale_sales_days: int
    categories: list[CategoryOverview]
    warnings: list[SeriesListItem]
