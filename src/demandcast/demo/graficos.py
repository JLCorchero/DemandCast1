"""Figuras Plotly de la demo (5.5): previsión con banda y pedido, y barras SHAP.

Funciones puras: reciben diccionarios ya deserializados de la API y devuelven `go.Figure`, sin
Streamlit, sin DuckDB y sin `shap`. El SHAP se dibuja como barras del `summary` de `/explain` con
el factor `exp(φ)`, sin importar la librería `shap`.
"""

import math

import plotly.graph_objects as go

from demandcast.demo.formato import format_es

# Frase que explica qué es el factor exp(φ) del SHAP (se muestra junto al gráfico).
SHAP_FACTOR_TEXT = (
    "El factor ×exp(φ) multiplica la previsión respecto a la base (escala log): "
    "×1,00 no la cambia y ×2,00 la duplica."
)

# Nombres de las trazas, para que los tests las localicen y el usuario las lea en español.
TRACE_HISTORIA = "Ventas"
TRACE_BANDA_BAJA = "Banda 80 % (inferior)"
TRACE_BANDA_ALTA = "Banda 80 %"
TRACE_MEDIA = "Previsión (media)"
TRACE_PEDIDO = "Pedido"


def figura_prevision(series: dict) -> go.Figure:
    """Figura de la previsión de una serie: historia (56 días), media, banda 80 % y pedido.

    `series` es el dict de una serie de la respuesta de `/forecast` (con `history` y `forecast`).
    """
    history = series.get("history") or []
    forecast = series.get("forecast") or []

    history_dates = [row["date"] for row in history]
    history_sales = [row["sales"] for row in history]
    forecast_dates = [row["date"] for row in forecast]
    media = [row["mean"] for row in forecast]
    lo_80 = [row["lo_80"] for row in forecast]
    hi_80 = [row["hi_80"] for row in forecast]
    pedido = [row["order_qty"] for row in forecast]

    fig = go.Figure()

    # Historia: ventas reales recientes.
    fig.add_trace(
        go.Scatter(
            x=history_dates,
            y=history_sales,
            mode="lines",
            name=TRACE_HISTORIA,
            line={"color": "#1f77b4"},
        )
    )

    # Banda del 80 %: el límite inferior queda oculto y el superior rellena hacia abajo.
    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=lo_80,
            mode="lines",
            name=TRACE_BANDA_BAJA,
            line={"width": 0},
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=hi_80,
            mode="lines",
            name=TRACE_BANDA_ALTA,
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.2)",
        )
    )

    # Media prevista.
    fig.add_trace(
        go.Scatter(
            x=forecast_dates,
            y=media,
            mode="lines",
            name=TRACE_MEDIA,
            line={"color": "#d62728"},
        )
    )

    # Pedido recomendado, como barras.
    fig.add_trace(
        go.Bar(
            x=forecast_dates,
            y=pedido,
            name=TRACE_PEDIDO,
            marker_color="#2ca02c",
            opacity=0.6,
        )
    )

    # Línea vertical en el origen (último día de historia).
    if history_dates:
        fig.add_vline(
            x=history_dates[-1],
            line_dash="dash",
            line_color="gray",
            annotation_text="Origen",
        )

    titulo = series.get("item_id") or series.get("id") or ""
    fig.update_layout(
        title=f"Previsión a 28 días · {titulo}",
        xaxis_title="Fecha",
        yaxis_title="Unidades",
        legend_title="Serie",
        hovermode="x unified",
        separators=",.",
    )
    return fig


def figura_shap(summary: list[dict], top_n: int = 10) -> go.Figure:
    """Barras horizontales de las `top_n` features con más `mean_abs_shap`.

    Ordenadas por `mean_abs_shap` descendente, coloreadas por el signo de `mean_shap` y con el
    factor `exp(mean_shap)` en la etiqueta (p. ej. «×1,44»). `summary` es la lista del campo
    `summary` de `/explain`.
    """
    ordered = sorted(summary, key=lambda row: row.get("mean_abs_shap", 0.0), reverse=True)[:top_n]
    # En barras horizontales Plotly dibuja de abajo arriba: invertimos para que la más
    # importante quede arriba.
    ordered = list(reversed(ordered))

    mean_shap = [row["mean_shap"] for row in ordered]
    labels = [f"{row['feature']} · ×{format_es(math.exp(row['mean_shap']), 2)}" for row in ordered]
    colors = ["#d62728" if value >= 0 else "#1f77b4" for value in mean_shap]

    fig = go.Figure(
        go.Bar(
            x=mean_shap,
            y=labels,
            orientation="h",
            marker_color=colors,
            hovertemplate="%{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Explicación SHAP de la previsión (media)",
        xaxis_title="φ medio (escala log)",
        yaxis_title="Feature",
        margin={"l": 0},
        separators=",.",
    )
    return fig
