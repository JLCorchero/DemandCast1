"""Logs JSON por petición de la API (ticket 8.2, ADR 0001).

Cada petición deja exactamente una línea JSON en el logger `demandcast.api.peticiones` con las
claves `event`, `method`, `endpoint`, `status`, `latency_ms`, `n_ids` y `model_version`. Nunca
incluye el cuerpo, la IP, las cabeceras ni los ids concretos.

Se usa `caplog` para leer los registros y el fixture `artifacts_dir` (mini-dataset, 3 series).
"""

import json
import logging
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from demandcast.api.app import create_app  # noqa: E402
from demandcast.models.inferencia import load_artifacts  # noqa: E402

LOGGER_NAME = "demandcast.api.peticiones"
CLAVES_REGISTRO = {"event", "method", "endpoint", "status", "latency_ms", "n_ids", "model_version"}


@pytest.fixture
def client(artifacts_dir: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger=LOGGER_NAME)
    with TestClient(create_app(artifacts_dir)) as client:
        yield client


def _series_ids(artifacts_dir: Path) -> list[str]:
    return sorted(load_artifacts(artifacts_dir).future_rows["id"].unique())


def _registros(caplog: pytest.LogCaptureFixture) -> list[dict]:
    """Registros JSON emitidos por el logger de peticiones, en orden."""
    return [
        json.loads(record.getMessage()) for record in caplog.records if record.name == LOGGER_NAME
    ]


def _texto_registros(caplog: pytest.LogCaptureFixture) -> str:
    return "\n".join(record.getMessage() for record in caplog.records if record.name == LOGGER_NAME)


# --- CA1: /forecast con dos ids válidos ---------------------------------------------------------


def test_forecast_deja_un_registro_con_method_endpoint_status_y_n_ids(
    client, artifacts_dir: Path, caplog
) -> None:
    model_version = client.get("/health").json()["model_version"]
    caplog.clear()
    ids = _series_ids(artifacts_dir)[:2]

    response = client.post("/forecast", json={"ids": ids})

    assert response.status_code == 200
    registros = _registros(caplog)
    assert len(registros) == 1
    registro = registros[0]
    assert registro["event"] == "request"
    assert registro["method"] == "POST"
    assert registro["endpoint"] == "/forecast"
    assert registro["status"] == 200
    assert registro["n_ids"] == 2
    assert registro["model_version"] == model_version


# --- CA2: /explain con un id real ---------------------------------------------------------------


def test_explain_registra_la_plantilla_y_no_el_id(client, artifacts_dir: Path, caplog) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    future_rows = load_artifacts(artifacts_dir).future_rows
    item_id = future_rows.loc[lambda d: d["id"] == series_id, "item_id"].iloc[0]
    caplog.clear()

    response = client.get(f"/explain/{series_id}")

    assert response.status_code == 200
    registros = _registros(caplog)
    assert len(registros) == 1
    assert registros[0]["endpoint"] == "/explain/{series_id}"
    assert registros[0]["n_ids"] == 1
    texto = _texto_registros(caplog)
    assert series_id not in texto
    assert item_id not in texto


# --- CA3: 404 frente a 422 en /forecast ---------------------------------------------------------


def test_forecast_404_registra_los_ids_enviados(client, caplog) -> None:
    caplog.clear()

    response = client.post("/forecast", json={"ids": ["NO_EXISTE_1", "NO_EXISTE_2"]})

    assert response.status_code == 404
    registros = _registros(caplog)
    assert len(registros) == 1
    assert registros[0]["status"] == 404
    assert registros[0]["n_ids"] == 2


def test_forecast_422_por_exceso_de_ids_no_registra_n_ids(client, caplog) -> None:
    caplog.clear()

    response = client.post("/forecast", json={"ids": ["FOODS_1_001"] * 101})

    assert response.status_code == 422
    registros = _registros(caplog)
    assert len(registros) == 1
    assert registros[0]["status"] == 422
    assert registros[0]["n_ids"] is None


# --- CA4: /health y rutas inexistentes ----------------------------------------------------------


def test_health_registra_n_ids_nulo(client, caplog) -> None:
    caplog.clear()

    response = client.get("/health")

    assert response.status_code == 200
    registros = _registros(caplog)
    assert len(registros) == 1
    assert registros[0]["endpoint"] == "/health"
    assert registros[0]["n_ids"] is None


def test_ruta_inexistente_registra_endpoint_nulo_y_404(client, caplog) -> None:
    caplog.clear()

    response = client.get("/no_existe")

    assert response.status_code == 404
    registros = _registros(caplog)
    assert len(registros) == 1
    assert registros[0]["endpoint"] is None
    assert registros[0]["status"] == 404
    assert registros[0]["n_ids"] is None


# --- CA5: forma de la línea ---------------------------------------------------------------------


def test_registro_tiene_exactamente_las_siete_claves_y_latencia_con_un_decimal(
    client, artifacts_dir: Path, caplog
) -> None:
    caplog.clear()
    client.post("/forecast", json={"ids": _series_ids(artifacts_dir)[:1]})

    registros = _registros(caplog)
    assert len(registros) == 1
    registro = registros[0]

    assert set(registro) == CLAVES_REGISTRO
    latencia = registro["latency_ms"]
    assert isinstance(latencia, float)
    assert latencia >= 0
    assert round(latencia, 1) == latencia


# --- CA6: /explain con un id de 65 caracteres (422 en la validación de la ruta) ----------------


def test_explain_422_por_id_largo_registra_n_ids_nulo(client, caplog) -> None:
    caplog.clear()

    response = client.get(f"/explain/{'X' * 65}")

    assert response.status_code == 422
    registros = _registros(caplog)
    assert len(registros) == 1
    assert registros[0]["status"] == 422
    assert registros[0]["n_ids"] is None


# --- Borde: exactamente un registro por petición, en orden --------------------------------------


def test_cada_peticion_deja_exactamente_un_registro_en_orden(
    client, artifacts_dir: Path, caplog
) -> None:
    caplog.clear()

    client.get("/health")
    client.post("/forecast", json={"ids": _series_ids(artifacts_dir)[:1]})
    client.get("/series")

    registros = _registros(caplog)
    assert [(r["method"], r["endpoint"]) for r in registros] == [
        ("GET", "/health"),
        ("POST", "/forecast"),
        ("GET", "/series"),
    ]


# --- CA7: create_app dos veces no duplica el handler --------------------------------------------


def test_create_app_dos_veces_deja_un_solo_stream_handler_en_info(artifacts_dir: Path) -> None:
    create_app(artifacts_dir)
    create_app(artifacts_dir)

    logger = logging.getLogger(LOGGER_NAME)
    streams = [handler for handler in logger.handlers if type(handler) is logging.StreamHandler]
    assert len(streams) == 1
    assert logger.level == logging.INFO
