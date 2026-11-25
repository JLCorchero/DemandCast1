"""Pruebas del cliente HTTP de la demo (5.5) y del formato español.

Solo `httpx` (del extra `dev`) y `demandcast.demo.cliente`/`formato`, sin streamlit ni plotly, así
que se recogen y pasan aunque no esté instalado el extra `demo` (las de gráficos e interfaz están en
`test_demo.py`, que se omite con `pytest.importorskip`).
"""

import httpx
import pytest

from demandcast.demo.cliente import (
    ApiError,
    ApiUnavailableError,
    Cliente,
    UnknownSeriesError,
)
from demandcast.demo.formato import format_es, format_euros


def _cliente(handler) -> Cliente:
    return Cliente(base_url="http://test", transport=httpx.MockTransport(handler))


# --- Cliente -----------------------------------------------------------------------------------


def test_health_200() -> None:
    cliente = _cliente(lambda request: httpx.Response(200, json={"status": "ok"}))
    assert cliente.health() == {"status": "ok"}


def test_health_timeout_por_peticion_y_resto_con_10_s() -> None:
    vistos: dict[str, dict] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        vistos[request.url.path] = request.extensions["timeout"]
        return httpx.Response(200, json={})

    cliente = _cliente(handler)
    cliente.health(timeout=60.0)
    cliente.series()
    assert vistos["/health"]["read"] == 60.0 and vistos["/health"]["connect"] == 60.0
    assert vistos["/series"]["read"] == 10.0 and vistos["/series"]["connect"] == 10.0
    cliente.health()
    assert vistos["/health"]["read"] == 10.0


def test_health_con_timeout_lanza_api_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("lento", request=request)

    with pytest.raises(ApiUnavailableError):
        _cliente(handler).health(timeout=60.0)


def test_series_200() -> None:
    cliente = _cliente(lambda request: httpx.Response(200, json={"n_series": 1, "series": []}))
    assert cliente.series()["n_series"] == 1


def test_forecast_200_envia_una_serie_y_historia() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        assert "X" in body and "include_history" in body
        return httpx.Response(200, json={"series": [{"id": "X"}]})

    cliente = _cliente(handler)
    assert cliente.forecast("X", include_history=True)["series"][0]["id"] == "X"


def test_explain_200() -> None:
    cliente = _cliente(lambda request: httpx.Response(200, json={"id": "X"}))
    assert cliente.explain("X")["id"] == "X"


def test_404_lanza_unknown_series_con_el_detail() -> None:
    cliente = _cliente(
        lambda request: httpx.Response(404, json={"detail": "Series desconocidas: X."})
    )
    with pytest.raises(UnknownSeriesError) as info:
        cliente.forecast("X")
    assert "Series desconocidas" in str(info.value)


def test_500_lanza_error_generico_con_estado_y_cuerpo() -> None:
    cliente = _cliente(lambda request: httpx.Response(500, text="error interno"))
    with pytest.raises(ApiError) as info:
        cliente.health()
    assert "500" in str(info.value)
    assert "error interno" in str(info.value)


def test_connect_error_lanza_unavailable_con_url_y_comando() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    cliente = _cliente(handler)
    with pytest.raises(ApiUnavailableError) as info:
        cliente.health()
    assert "http://test" in str(info.value)
    assert "uvicorn" in str(info.value)


def test_timeout_lanza_unavailable_con_url_y_comando() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    cliente = _cliente(handler)
    with pytest.raises(ApiUnavailableError) as info:
        cliente.health()
    assert "http://test" in str(info.value)
    assert "uvicorn" in str(info.value)


# --- Formato español ----------------------------------------------------------------------------


def test_formato_espanol() -> None:
    assert format_es(1596.368, 1) == "1.596,4"
    assert format_es(2.0, 2) == "2,00"
    assert format_es(1234567.0, 0) == "1.234.567"
    assert format_euros(64652.0) == "64.652 €"
