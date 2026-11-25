"""API FastAPI de DemandCast (5.4): `/health`, `/forecast` y `/explain/{id}`.

Arranque:

    uv run --extra api uvicorn demandcast.api.app:app

`create_app()` no carga nada: los artefactos se cargan una sola vez en el `lifespan` y se guardan
en `app.state` (junto con el mapa `item_id → id`, comprobando que es 1:1). La carpeta sale de
`artifacts_dir`, o de la variable de entorno `DEMANDCAST_ARTIFACTS_DIR`, o de `artifacts/forecast`.

Sin DuckDB, MLflow ni shap: cada petición llama a las funciones puras que ya existen
(`predict_from_artifacts`, `explain_from_artifacts`) y a `demandcast.api.servicio`.
"""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request

from demandcast.api import esquemas, servicio
from demandcast.models.explicacion import explain_from_artifacts
from demandcast.models.inferencia import (
    MEAN_MODEL_FILE,
    METADATA_FILE,
    load_artifacts,
    predict_from_artifacts,
)

DEFAULT_ARTIFACTS_DIR = Path("artifacts") / "forecast"
TRAINING_COMMAND = "uv run python -m demandcast.models.entrenamiento_final"


def _resolve_artifacts_dir(artifacts_dir: str | Path | None) -> Path:
    """Carpeta de artefactos: el argumento, si no la env, si no el valor por defecto."""
    if artifacts_dir is not None:
        return Path(artifacts_dir)
    return Path(os.environ.get("DEMANDCAST_ARTIFACTS_DIR", str(DEFAULT_ARTIFACTS_DIR)))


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


def create_app(artifacts_dir: str | Path | None = None) -> FastAPI:
    """Crea la app FastAPI; los artefactos se cargan en el `lifespan`, no aquí."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        directory = _resolve_artifacts_dir(artifacts_dir)
        artifacts = _load_artifacts(directory)
        item_to_id, id_to_item, meta = servicio.build_indexes(artifacts.future_rows)
        app.state.artifacts = artifacts
        app.state.item_to_id = item_to_id
        app.state.id_to_item = id_to_item
        app.state.meta = meta
        app.state.n_series = artifacts.future_rows["id"].nunique()
        yield

    app = FastAPI(lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict:
        artifacts = request.app.state.artifacts
        metadata = artifacts.metadata
        return {
            "status": "ok",
            "model_version": metadata["model_version"],
            "origin": metadata["origin"],
            "horizon": metadata["horizon"],
            "n_series": request.app.state.n_series,
            "created_at": metadata["created_at"],
        }

    @app.post("/forecast")
    def forecast(payload: esquemas.ForecastRequest, request: Request) -> dict:
        state = request.app.state
        try:
            resolved = servicio.resolve_series_ids(payload.ids, state.id_to_item, state.item_to_id)
        except servicio.UnknownSeriesError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        prediction = predict_from_artifacts(state.artifacts, ids=resolved)
        return servicio.build_forecast_response(
            state.artifacts, resolved, prediction, state.meta, payload.include_history
        )

    @app.get("/series")
    def series(request: Request) -> dict:
        return servicio.build_series_list_response(request.app.state.meta)

    @app.get("/explain/{series_id}")
    def explain(series_id: str, request: Request) -> dict:
        state = request.app.state
        try:
            resolved = servicio.resolve_series_ids([series_id], state.id_to_item, state.item_to_id)
        except servicio.UnknownSeriesError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error

        explanation = explain_from_artifacts(state.artifacts, resolved[0])
        return servicio.build_explain_response(explanation)

    return app


app = create_app()
