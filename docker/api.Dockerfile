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

# Sin caché de uv dentro de la imagen (solo ocupa espacio).
ENV UV_NO_CACHE=1

# Capa de dependencias: solo cambia si cambian pyproject.toml, uv.lock o README.md.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra api

# Después, el paquete (un cambio en src/ ya no reinstala las dependencias).
COPY src ./src
RUN uv sync --frozen --no-dev --extra api

# Artefactos de la 5.2. reference_forecast.parquet queda fuera por .dockerignore: así no entra en
# ninguna capa (un `rm` posterior solo lo ocultaría).
COPY artifacts/forecast /app/artifacts/forecast
COPY docs/resultados/resumen_backtesting.json /app/docs/resultados/resumen_backtesting.json

ENV DEMANDCAST_ARTIFACTS_DIR=/app/artifacts/forecast
ENV DEMANDCAST_SUMMARY_PATH=/app/docs/resultados/resumen_backtesting.json

# Usuario sin privilegios.
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# HEALTHCHECK sin curl: python + urllib.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["/app/.venv/bin/uvicorn", "demandcast.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
