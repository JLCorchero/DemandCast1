"""Lectura y tablas del JSON de resumen del backtesting (demo 5.5).

Funciones puras: leen el JSON `docs/resultados/resumen_backtesting.json` y devuelven estructuras
listas para mostrar (tabla, figura y frases) con los números formateados en español.
"""

import json
from pathlib import Path

import plotly.graph_objects as go

from demandcast.demo.formato import format_es, format_euros


def cargar_resumen(path: Path | str) -> dict | None:
    """Lee el JSON de resumen; `None` si no existe (la interfaz muestra el comando)."""
    path = Path(path)
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def filas_modelos(summary: dict) -> tuple[list[str], list[list[str]]]:
    """`(cabeceras, filas)` de la tabla de modelos, ordenados por WAPE media."""
    modelos = sorted(summary["models"], key=lambda model: model["wape"]["mean"])
    headers = ["Modelo", "WAPE media", "MAE media", "RMSE media", "Coste medio"]
    rows = [
        [
            model["model"],
            format_es(model["wape"]["mean"], 3),
            format_es(model["mae"]["mean"], 3),
            format_es(model["rmse"]["mean"], 3),
            format_euros(model["cost_eur"]["mean"]),
        ]
        for model in modelos
    ]
    return headers, rows


def figura_coste(summary: dict) -> go.Figure:
    """Coste medio por ventana de cada modelo, incluyendo el pedido τ_c."""
    modelos = sorted(summary["models"], key=lambda model: model["cost_eur"]["mean"])
    names = [model["model"] for model in modelos] + [summary["order_policy"]["model"]]
    costes = [model["cost_eur"]["mean"] for model in modelos] + [
        summary["order_policy"]["cost_eur"]["mean"]
    ]
    fig = go.Figure(go.Bar(x=names, y=costes))
    fig.update_layout(
        title="Coste medio por ventana (28 días) por modelo",
        xaxis_title="Modelo",
        yaxis_title="Coste (€)",
    )
    return fig


def textos_bootstrap(summary: dict) -> list[str]:
    """Conclusiones del bootstrap como frases en español, a partir del JSON."""
    lines = []
    for row in summary["bootstrap"]:
        if row["metric"] == "wape":
            punto = format_es(row["point"], 3)
            intervalo = f"[{format_es(row['ci_low'], 3)}; {format_es(row['ci_high'], 3)}]"
            metrica = f"Δ WAPE {punto} puntos"
        else:
            punto = format_euros(row["point"])
            intervalo = f"[{format_euros(row['ci_low'])}; {format_euros(row['ci_high'])}]"
            metrica = f"ahorro {punto} por ventana"
        lines.append(
            f"{row['first']} − {row['second']} ({metrica}): IC 95 % {intervalo} → {row['verdict']}."
        )
    return lines
