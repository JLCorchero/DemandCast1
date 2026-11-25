# Imagen de la API de DemandCast (6.1). Reproduce lo que sirve `uv run --extra api uvicorn ...`.
#
# Sin DuckDB en uso, sin MLflow, sin shap y sin datos de M5: solo el paquete, el extra `api` y los
# artefactos de la 5.2 (excepto `reference_forecast.parquet`, que es solo verificación).
FROM python:3.12-slim

# Binario de uv, con la versión fijada, copiado de la imagen oficial.
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# libgomp1: runtime de OpenMP que LightGBM necesita para importarse. Sin dejar las listas de apt.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Solo lo necesario para `uv sync` (capa cacheable): dependencias y paquete.
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

# Instala únicamente el paquete y el extra `api`.
RUN uv sync --frozen --no-dev --extra api

# Artefactos de la 5.2; reference_forecast.parquet se descarta (la API nunca lo lee).
COPY artifacts/forecast /app/artifacts/forecast
RUN rm -f /app/artifacts/forecast/reference_forecast.parquet

ENV DEMANDCAST_ARTIFACTS_DIR=/app/artifacts/forecast

# Usuario sin privilegios.
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# HEALTHCHECK sin curl: python + urllib.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["/app/.venv/bin/uvicorn", "demandcast.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
