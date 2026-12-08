# Imagen de la API para Hugging Face Spaces (bloque 8, ADR 0001). Igual que `api.Dockerfile`, pero SIN
# los artefactos de M5: el Space es público y la API los descarga al arrancar de un repo privado de
# modelos (`DEMANDCAST_ARTIFACTS_REPO`, `DEMANDCAST_ARTIFACTS_REVISION` y `HF_TOKEN`, secretos del Space).
# `docker/publicar_hf.sh` la copia como `Dockerfile` en la raíz del repo del Space.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

# libgomp1: runtime de OpenMP que LightGBM necesita para importarse.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV UV_NO_CACHE=1

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra api

COPY src ./src
RUN uv sync --frozen --no-dev --extra api

COPY docs/resultados/resumen_backtesting.json /app/docs/resultados/resumen_backtesting.json

# Disco efímero escribible por el uid 1000: los artefactos se descargan aquí en cada arranque.
ENV DEMANDCAST_ARTIFACTS_DIR=/tmp/artifacts
ENV DEMANDCAST_SUMMARY_PATH=/app/docs/resultados/resumen_backtesting.json

# Spaces ejecuta el contenedor con el uid 1000.
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# Margen mayor que en `api.Dockerfile`: el arranque incluye la descarga de ~62 MB.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["/app/.venv/bin/uvicorn", "demandcast.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
