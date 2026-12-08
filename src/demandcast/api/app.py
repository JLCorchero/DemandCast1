"""API FastAPI de DemandCast: health, overview, series, forecast, explain y summary.

Arranque:

    uv run --extra api uvicorn demandcast.api.app:app

`create_app()` no carga nada: los artefactos se cargan una sola vez en el `lifespan` y se guardan
en `app.state` (junto con el mapa `item_id → id`, comprobando que es 1:1, y el índice de historia
reciente). La carpeta sale de `artifacts_dir`, o de `DEMANDCAST_ARTIFACTS_DIR`, o de
`artifacts/forecast`.

Sin DuckDB en consulta, MLflow ni shap: cada petición llama a las funciones puras que ya existen
(`predict_from_artifacts`, `explain_from_artifacts`) y a `demandcast.api.servicio`.
"""

import json
import logging
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from fastapi import Path as PathParam
from fastapi.middleware.cors import CORSMiddleware

from demandcast.api import esquemas, servicio
from demandcast.api.descarga import ensure_artifacts
from demandcast.models.explicacion import explain_from_artifacts
from demandcast.models.inferencia import (
    MEAN_MODEL_FILE,
    METADATA_FILE,
    load_artifacts,
    predict_from_artifacts,
)

DEFAULT_ARTIFACTS_DIR = Path("artifacts") / "forecast"
DEFAULT_SUMMARY_PATH = Path("docs") / "resultados" / "resumen_backtesting.json"
TRAINING_COMMAND = "uv run python -m demandcast.models.entrenamiento_final"
SUMMARY_COMMAND = "uv run python -m demandcast.evaluation.exportar_resumen"
_DESC_404_SERIES = "Series desconocidas: ningún id ni item_id coincide con el catálogo."


def _resolve_artifacts_dir(artifacts_dir: str | Path | None) -> Path:
    """Carpeta de artefactos: el argumento, si no la env, si no el valor por defecto."""
    if artifacts_dir is not None:
        return Path(artifacts_dir)
    return Path(os.environ.get("DEMANDCAST_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))


def _resolve_summary_path(summary_path: str | Path | None) -> Path:
    """Ruta del JSON de resumen del backtesting."""
    if summary_path is not None:
        return Path(summary_path)
    return Path(os.environ.get("DEMANDCAST_SUMMARY_PATH", str(DEFAULT_SUMMARY_PATH)))


# Sin `DEMANDCAST_CORS_ORIGINS`, solo el dashboard en local (Vite y compose).
DEFAULT_CORS_ORIGINS = ["http://localhost:5173", "http://localhost:8501"]


def _resolve_cors_origins() -> list[str]:
    """Orígenes CORS de `DEMANDCAST_CORS_ORIGINS`; si falta, los locales. `*` solo explícito."""
    origins = [
        origin.strip() for origin in os.environ.get("DEMANDCAST_CORS_ORIGINS", "").split(",")
    ]
    origins = [origin for origin in origins if origin]
    if not origins:
        return list(DEFAULT_CORS_ORIGINS)
    if "*" in origins:
        return ["*"]
    return origins


def _load_artifacts(directory: Path):
    """Carga los artefactos o falla con un error en español que incluye la ruta y el comando."""
    missing = [
        name for name in (MEAN_MODEL_FILE, METADATA_FILE) if not (directory / name).is_file()
    ]
    if missing:
        raise RuntimeError(
            f"No se encuentran los artefactos en {directory} (faltan: {', '.join(missing)}). "
            f"Ejecuta antes `{TRAINING_COMMAND}`."
        )
    try:
        return load_artifacts(directory)
    except Exception as error:
        raise RuntimeError(
            f"No se pudieron cargar los artefactos de {directory}: {error}. "
            f"Ejecuta antes `{TRAINING_COMMAND}`."
        ) from error


def _load_summary(path: Path) -> dict | None:
    """Carga el JSON de resumen del backtesting si existe; si no, devuelve `None`."""
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve(state, ids: list[str]) -> list[str]:
    """Ids resueltos con `servicio.resolve_series_ids`; si hay desconocidos, 404."""
    try:
        return servicio.resolve_series_ids(ids, state.meta, state.item_to_id)
    except servicio.UnknownSeriesError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error


PETICIONES_LOGGER = "demandcast.api.peticiones"


def _configurar_logger_peticiones() -> logging.Logger:
    """Logger de peticiones en INFO con un único `StreamHandler` a stdout (sin duplicar)."""
    logger = logging.getLogger(PETICIONES_LOGGER)
    logger.setLevel(logging.INFO)
    if not any(type(handler) is logging.StreamHandler for handler in logger.handlers):
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
    return logger


def create_app(
    artifacts_dir: str | Path | None = None,
    summary_path: str | Path | None = None,
) -> FastAPI:
    """Crea la app FastAPI; los artefactos se cargan en el `lifespan`, no aquí."""
    logger_peticiones = _configurar_logger_peticiones()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = _resolve_artifacts_dir(artifacts_dir)
        repo_id = os.environ.get("DEMANDCAST_ARTIFACTS_REPO")
        if repo_id:
            revision = os.environ.get("DEMANDCAST_ARTIFACTS_REVISION", "main")
            token = os.environ.get("HF_TOKEN")
            ensure_artifacts(directory, repo_id, revision, token)
        artifacts = _load_artifacts(directory)
        item_to_id, meta = servicio.build_indexes(artifacts.future_rows)
        app.state.artifacts = artifacts
        app.state.item_to_id = item_to_id
        app.state.meta = meta
        app.state.history_index = servicio.build_history_index(artifacts.recent_history)
        app.state.overview = servicio.build_overview_response(artifacts, meta)
        app.state.summary = _load_summary(_resolve_summary_path(summary_path))
        yield

    app = FastAPI(
        title="DemandCast API",
        description=(
            "Previsión de ventas diarias a 28 días para retail (M5 · tienda CA_1), "
            "intervalos conformales (CQR), política de pedido óptima por coste (τ_c) "
            "y explicabilidad TreeSHAP."
        ),
        version="0.2.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def registrar_peticion(request: Request, call_next):
        """Una línea JSON por petición: sin cuerpo, IP, cabeceras ni ids concretos."""
        inicio = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            artifacts = getattr(request.app.state, "artifacts", None)
            registro = {
                "event": "request",
                "method": request.method,
                "endpoint": route.path if route is not None else None,
                "status": status,
                "latency_ms": round((time.perf_counter() - inicio) * 1000, 1),
                "n_ids": getattr(request.state, "n_ids", None),
                "model_version": (
                    artifacts.metadata["model_version"] if artifacts is not None else None
                ),
            }
            logger_peticiones.info(json.dumps(registro, ensure_ascii=False))

    @app.get("/health", response_model=esquemas.HealthResponse, tags=["Estado"])
    def health(request: Request) -> dict:
        artifacts = request.app.state.artifacts
        metadata = artifacts.metadata
        return {
            "status": "ok",
            "model_version": metadata["model_version"],
            "origin": metadata["origin"],
            "horizon": metadata["horizon"],
            "n_series": len(request.app.state.meta),
            "created_at": metadata["created_at"],
        }

    @app.get("/overview", response_model=esquemas.OverviewResponse, tags=["Catálogo"])
    def overview(request: Request) -> dict:
        return request.app.state.overview

    @app.get("/series", response_model=esquemas.SeriesListResponse, tags=["Catálogo"])
    def series(request: Request) -> dict:
        return servicio.build_series_list_response(request.app.state.meta)

    @app.post(
        "/forecast",
        response_model=esquemas.ForecastResponse,
        tags=["Inferencia"],
        responses={404: {"model": esquemas.ErrorResponse, "description": _DESC_404_SERIES}},
    )
    def forecast(payload: esquemas.ForecastRequest, request: Request) -> dict:
        request.state.n_ids = len(payload.ids)
        state = request.app.state
        resolved = _resolve(state, payload.ids)

        prediction = predict_from_artifacts(state.artifacts, ids=resolved)
        return servicio.build_forecast_response(
            state.artifacts,
            resolved,
            prediction,
            state.meta,
            payload.include_history,
            history_index=state.history_index,
        )

    @app.get(
        "/explain/{series_id}",
        response_model=esquemas.ExplainResponse,
        tags=["Inferencia"],
        responses={404: {"model": esquemas.ErrorResponse, "description": _DESC_404_SERIES}},
    )
    def explain(
        series_id: Annotated[
            str,
            PathParam(
                description="Id completo o item_id",
                min_length=1,
                max_length=servicio.MAX_ID_LENGTH,
            ),
        ],
        request: Request,
    ) -> dict:
        request.state.n_ids = 1
        state = request.app.state
        resolved = _resolve(state, [series_id])
        explanation = explain_from_artifacts(state.artifacts, resolved[0])
        return servicio.build_explain_response(explanation)

    @app.get(
        "/summary",
        tags=["Backtesting"],
        responses={
            404: {
                "model": esquemas.ErrorResponse,
                "description": "No existe el JSON del resumen; generarlo con exportar_resumen.",
            }
        },
    )
    def summary(request: Request) -> dict:
        data = request.app.state.summary
        if data is None:
            raise HTTPException(
                status_code=404,
                detail=(
                    "No se encuentra el resumen del backtesting. "
                    f"Genera primero con `{SUMMARY_COMMAND}`."
                ),
            )
        return data

    return app


app = create_app()
