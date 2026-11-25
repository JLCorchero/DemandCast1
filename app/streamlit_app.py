"""Demo Streamlit de DemandCast (5.5): un producto y el resumen del backtesting.

Arranque:

    uv run --extra demo streamlit run app/streamlit_app.py

Interfaz delgada, sin lógica de negocio: todo lo que se muestra sale de la API por HTTP
(`demandcast.demo.cliente`) o del JSON de resumen (`demandcast.demo.resumen`). Si la API no
responde, muestra un error claro en español con la URL y el comando de arranque y se detiene.
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from demandcast.demo.cliente import (
    API_COMMAND,
    WAKE_TIMEOUT,
    ApiError,
    ApiUnavailableError,
    Cliente,
    UnknownSeriesError,
)
from demandcast.demo.formato import format_es
from demandcast.demo.graficos import SHAP_FACTOR_TEXT, figura_prevision, figura_shap
from demandcast.demo.resumen import cargar_resumen, figura_coste, filas_modelos, textos_bootstrap

SUMMARY_PATH = os.environ.get(
    "DEMANDCAST_SUMMARY_PATH", str(Path("docs") / "resultados" / "resumen_backtesting.json")
)
SERIES_TTL = 30  # segundos de caché para /health y /series (datos poco cambiantes)


@st.cache_resource
def _cliente() -> Cliente:
    """Cliente de la API, creado una sola vez (resuelve `DEMANDCAST_API_URL` o la URL por
    defecto)."""
    return Cliente()


@st.cache_data(ttl=SERIES_TTL)
def _health() -> dict:
    # Espera hasta WAKE_TIMEOUT: con la API escalada a cero la primera llamada tarda ~25 s.
    return _cliente().health(timeout=WAKE_TIMEOUT)


@st.cache_data(ttl=SERIES_TTL)
def _series() -> dict:
    return _cliente().series()


def _cabecera(health: dict) -> None:
    st.caption(
        f"Modelo {health.get('model_version')} · origen {health.get('origin')} · "
        f"{health.get('n_series')} series"
    )


def _error_api(error: Exception) -> None:
    """Muestra el error de la API y, si es inalcanzable, también el comando para arrancarla."""
    st.error(str(error))
    if isinstance(error, ApiUnavailableError):
        st.caption(f"Comando de arranque: `{API_COMMAND}`")


def _pestana_producto(cliente: Cliente, series: dict) -> None:
    items = series["series"]
    categorias = sorted({row["cat_id"] for row in items})
    categoria = st.selectbox("Categoría", categorias)

    de_categoria = [row for row in items if row["cat_id"] == categoria]
    busqueda = st.text_input("Buscar por item_id", "")
    if busqueda:
        de_categoria = [row for row in de_categoria if busqueda.upper() in row["item_id"]]

    if not de_categoria:
        st.info("No hay productos para esa búsqueda.")
        return

    by_item = {row["item_id"]: row for row in de_categoria}
    item_id = st.selectbox(
        "Producto",
        [row["item_id"] for row in de_categoria],
        format_func=lambda value: f"{value} ⚠" if by_item[value]["warning"] else value,
    )

    try:
        forecast = cliente.forecast(item_id, include_history=True)
        explanation = cliente.explain(item_id)
    except (ApiUnavailableError, ApiError, UnknownSeriesError) as error:
        _error_api(error)
        return

    serie = forecast["series"][0]
    if serie["warning"]:
        st.warning(serie["warning"])

    suma_media = sum(row["mean"] for row in serie["forecast"])
    suma_pedido = sum(row["order_qty"] for row in serie["forecast"])
    tau = serie["tau"]
    nivel = forecast["interval_level"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Σ previsión 28 días", format_es(suma_media, 1))
    c2.metric("Σ pedido 28 días", format_es(suma_pedido, 0))
    c3.metric("τ_c (cuantil de pedido)", format_es(tau, 3))
    c4.metric("Intervalo", f"{format_es(nivel * 100, 0)} %")

    st.plotly_chart(figura_prevision(serie), width="stretch")
    st.plotly_chart(figura_shap(explanation["summary"]), width="stretch")
    st.caption(SHAP_FACTOR_TEXT)


def _pestana_backtesting() -> None:
    summary = cargar_resumen(SUMMARY_PATH)
    if summary is None:
        st.error(
            f"No se encuentra el resumen en {SUMMARY_PATH}. Genera primero con: "
            f"`uv run python -m demandcast.evaluation.exportar_resumen`."
        )
        return

    st.subheader("Modelos")
    headers, rows = filas_modelos(summary)
    st.dataframe(pd.DataFrame(rows, columns=headers), hide_index=True, width="stretch")

    st.plotly_chart(figura_coste(summary), width="stretch")

    st.subheader("Bootstrap de la diferencia entre modelos")
    for linea in textos_bootstrap(summary):
        st.write(linea)


def main() -> None:
    st.set_page_config(page_title="DemandCast · Demo", layout="wide")
    cliente = _cliente()

    try:
        with st.spinner("Despertando la API… si estaba en reposo puede tardar unos 30 s."):
            health = _health()
        series = _series()
    except ApiUnavailableError as error:
        _error_api(error)
        return

    st.title("DemandCast · demo de previsión")
    _cabecera(health)

    tab_producto, tab_backtesting = st.tabs(["Producto", "Backtesting"])
    with tab_producto:
        _pestana_producto(cliente, series)
    with tab_backtesting:
        _pestana_backtesting()


main()
