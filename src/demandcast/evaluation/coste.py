"""Coste de negocio en euros de los errores de previsión (tarea 4.2).

Supuestos aprobados por el usuario (C1-C4). Son SUPUESTOS, no datos de Walmart, y viven solo
aquí: el informe los lee de este módulo.

- **C1, rotura** (previsión < real): cada unidad que falta cuesta el margen bruto de la
  categoría × `sell_price` del día: `STOCKOUT_MARGIN`.
- **C2, sobrestock** (previsión > real): cada unidad sobrante cuesta merma + almacenaje, un
  porcentaje del `sell_price` del día: `OVERSTOCK_RATE`.
- **C3, granularidad diaria**: coste = c_rotura × max(y − ŷ, 0) + c_sobra × max(ŷ − y, 0) por día
  y serie (reposición diaria; los errores no se compensan entre días).

El precio y la categoría son los del día predicho (covariables conocidas de antemano).
"""

import pandas as pd

STOCKOUT_MARGIN = {"FOODS": 0.30, "HOUSEHOLD": 0.35, "HOBBIES": 0.40}
OVERSTOCK_RATE = {"FOODS": 0.10, "HOUSEHOLD": 0.03, "HOBBIES": 0.03}

REQUIRED_COLUMNS = ("id", "date", "cat_id", "sales", "forecast", "sell_price")


def daily_cost(
    rows: pd.DataFrame,
    stockout_margin: dict[str, float] = STOCKOUT_MARGIN,
    overstock_rate: dict[str, float] = OVERSTOCK_RATE,
) -> pd.DataFrame:
    """Añade `shortage`, `excess`, `stockout_cost`, `overstock_cost` y `cost` a cada fila.

    Estricto, como las métricas: categoría sin supuesto o `sell_price` nulo → `ValueError`.
    No modifica la entrada.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in rows.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")
    categories = set(rows["cat_id"].unique())
    unknown = sorted(
        str(category)
        for category in categories
        if category not in stockout_margin or category not in overstock_rate
    )
    if unknown:
        raise ValueError(f"Categorías sin supuesto de coste: {unknown}")
    if rows["sell_price"].isna().any():
        raise ValueError("Hay filas con sell_price nulo: no se puede calcular el coste.")
    if rows["sales"].isna().any() or rows["forecast"].isna().any():
        raise ValueError("Hay filas con venta real o previsión nulas.")

    result = rows.copy()
    difference = result["sales"] - result["forecast"]
    result["shortage"] = difference.clip(lower=0)
    result["excess"] = (-difference).clip(lower=0)
    margin = result["cat_id"].map(stockout_margin)
    rate = result["cat_id"].map(overstock_rate)
    result["stockout_cost"] = result["shortage"] * margin * result["sell_price"]
    result["overstock_cost"] = result["excess"] * rate * result["sell_price"]
    result["cost"] = result["stockout_cost"] + result["overstock_cost"]
    return result
