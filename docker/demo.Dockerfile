# Imagen de la demo Streamlit de DemandCast (6.1). Sin artefactos: habla con la API por HTTP y lee
# el resumen del backtesting.
FROM python:3.12-slim

# Binario de uv, con la versión fijada, copiado de la imagen oficial.
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /uvx /bin/

WORKDIR /app

# Sin caché de uv dentro de la imagen (solo ocupa espacio).
ENV UV_NO_CACHE=1

# Capa de dependencias: solo cambia si cambian pyproject.toml, uv.lock o README.md.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --extra demo

# Después, el paquete, la app y el resumen (un cambio aquí ya no reinstala las dependencias).
COPY src ./src
RUN uv sync --frozen --no-dev --extra demo
COPY app ./app
COPY docs/resultados/resumen_backtesting.json /app/docs/resultados/resumen_backtesting.json

# El resumen del backtesting va en una ruta absoluta dentro de la imagen.
ENV DEMANDCAST_SUMMARY_PATH=/app/docs/resultados/resumen_backtesting.json

# Usuario sin privilegios, con un HOME escribible para Streamlit.
RUN useradd --create-home --uid 1000 appuser
USER appuser
ENV HOME=/home/appuser

EXPOSE 8501

# HEALTHCHECK sin curl contra el endpoint de salud de Streamlit.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=3)" || exit 1

CMD ["/app/.venv/bin/streamlit", "run", "app/streamlit_app.py", \
     "--server.port", "8501", "--server.address", "0.0.0.0", \
     "--server.headless", "true", "--browser.gatherUsageStats", "false"]
