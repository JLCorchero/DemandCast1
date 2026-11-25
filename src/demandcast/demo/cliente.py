"""Cliente HTTP de la API de DemandCast para la demo (5.5).

Habla con la API por HTTP con `httpx` y traduce los fallos a excepciones propias con mensaje en
español. No importa DuckDB, LightGBM, SHAP ni MLflow.
"""

import os

import httpx

DEFAULT_API_URL = "http://localhost:8000"
# Comando de arranque que se muestra cuando la API no responde.
API_COMMAND = "uv run --extra api uvicorn demandcast.api.app:app"
# Espera máxima (s) de la primera llamada a /health: cubre el arranque en frío medido en Azure
# (unos 25 s) cuando la API está escalada a cero.
WAKE_TIMEOUT = 60.0


class ApiUnavailableError(RuntimeError):
    """La API no responde o tarda demasiado (no se puede conectar)."""


class UnknownSeriesError(RuntimeError):
    """La API no conoce la serie pedida (404)."""


class ApiError(RuntimeError):
    """Respuesta inesperada de la API (estado distinto de 200)."""


def _base_url(base_url: str | None) -> str:
    """URL base: el argumento, si no `DEMANDCAST_API_URL`, si no la URL por defecto."""
    return (base_url or os.environ.get("DEMANDCAST_API_URL") or DEFAULT_API_URL).rstrip("/")


class Cliente:
    """Cliente de la API: `health`, `series`, `forecast` y `explain` de una serie.

    La URL base y el `timeout` son inyectables; `transport` permite usar `httpx.MockTransport`
    en los tests sin red.
    """

    def __init__(self, base_url: str | None = None, timeout: float = 10.0, transport=None) -> None:
        self.base_url = _base_url(base_url)
        self.timeout = timeout
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    def _unavailable(self) -> str:
        return f"No se puede conectar con la API en {self.base_url}. Arráncala con: {API_COMMAND}."

    def _request(
        self, method: str, path: str, json: dict | None = None, timeout: float | None = None
    ) -> dict:
        # `timeout` por petición: si es None se usa el del cliente.
        extra = {} if timeout is None else {"timeout": timeout}
        try:
            response = self._client.request(method, path, json=json, **extra)
        except httpx.TimeoutException as error:
            raise ApiUnavailableError(self._unavailable()) from error
        except httpx.TransportError as error:
            raise ApiUnavailableError(self._unavailable()) from error
        if response.status_code == 200:
            return response.json()
        if response.status_code == 404:
            raise UnknownSeriesError(self._detail(response))
        raise ApiError(f"La API respondió {response.status_code}: {response.text}.")

    @staticmethod
    def _detail(response: httpx.Response) -> str:
        try:
            return str(response.json().get("detail", response.text))
        except ValueError:
            return response.text

    def health(self, timeout: float | None = None) -> dict:
        """Estado de la API. `timeout` opcional, solo para esta petición (p. ej. `WAKE_TIMEOUT`)."""
        return self._request("GET", "/health", timeout=timeout)

    def series(self) -> dict:
        return self._request("GET", "/series")

    def forecast(self, series_id: str, include_history: bool = True) -> dict:
        return self._request(
            "POST", "/forecast", {"ids": [series_id], "include_history": include_history}
        )

    def explain(self, series_id: str) -> dict:
        return self._request("GET", f"/explain/{series_id}")
