"""Mini-dataset sintético compartido por los tests del backtesting.

El calendario replica al real: d_1 = 2011-01-29 y 1.941 días consecutivos, así que
las ventanas d_1829..d_1941 caen en las mismas fechas verificadas de M5.

Series del mini-dataset:
- FOODS_1_001 y HOUSEHOLD_1_001: a la venta desde d_1. FOODS_1_001 lleva además
  días a 0 tras su lanzamiento (ZERO_DAYS).
- Calendario y precios llegan a d_1969 (28 días sin ventas tras d_1941). En la primera semana
  futura entera (11379) FOODS_1_001 baja de 2,0 a 1,5 y HOUSEHOLD_1_001 sube a 2,5; el d_1950
  tiene evento y SNAP.
- FOODS_2_001: sin precio hasta la semana del d_1842 (2016-02-13), dentro del
  horizonte de W1; reproduce a la única serie nueva tras el corte de la EDA.
"""

from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from demandcast.features.cargar_duckdb import SourcePaths

N_DAYS = 1941  # d_1..d_1941, como las ventas reales.
CALENDAR_DAYS = 1969  # El calendario y los precios llegan a d_1969 (como M5), sin ventas.
FUTURE_PRICE_WEEK = 11379  # Semana del d_1947 (sábado), la primera futura entera.
FUTURE_EVENT_D = 1950  # Día futuro con evento y SNAP.
FIRST_DAY = date(2011, 1, 29)  # d_1 en M5: sábado.
FIRST_WEEK = 11101  # Semana Walmart de d_1, numeración tipo M5.
WEEKDAYS = ["Saturday", "Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
ALWAYS_ON_ITEMS = ("FOODS_1_001_CA_1_evaluation", "HOUSEHOLD_1_001_CA_1_evaluation")
LATE_ITEM = "FOODS_2_001_CA_1_evaluation"
LATE_LAUNCH_D = 1842  # Sábado 2016-02-13: primera semana con precio de la serie tardía.
# Días con ventas 0 POST-lanzamiento (no confundir con los pre-precio, que recorta
# el pipeline): uno en historia profunda y los dos extremos del horizonte de W1.
ZERO_ITEM = "FOODS_1_001_CA_1_evaluation"
ZERO_DAYS = (100, 1830, 1857)


def week_of(day_number: int) -> int:
    """Semana Walmart que contiene el día d dado."""
    return FIRST_WEEK + (day_number - 1) // 7


def build_calendar() -> pd.DataFrame:
    """Calendario diario de d_1 a d_1969 con la fecha de inicio real de M5."""
    days = range(1, CALENDAR_DAYS + 1)
    dates = [FIRST_DAY + timedelta(days=n - 1) for n in days]
    n_days = CALENDAR_DAYS
    is_event_day = [n == FUTURE_EVENT_D for n in days]
    return pd.DataFrame(
        {
            "date": [d.isoformat() for d in dates],
            "wm_yr_wk": [week_of(n) for n in days],
            "weekday": [WEEKDAYS[(n - 1) % 7] for n in days],
            "wday": [(n - 1) % 7 + 1 for n in days],
            "month": [d.month for d in dates],
            "year": [d.year for d in dates],
            "d": [f"d_{n}" for n in days],
            "event_name_1": ["FutureEvent" if flag else None for flag in is_event_day],
            "event_type_1": ["Cultural" if flag else None for flag in is_event_day],
            "event_name_2": [None] * n_days,
            "event_type_2": [None] * n_days,
            "snap_CA": [int(flag) for flag in is_event_day],
            "snap_TX": [0] * n_days,
            "snap_WI": [0] * n_days,
        }
    )


def build_sales() -> pd.DataFrame:
    """Ventas en ancho: una fila por serie y una columna d_n por día.

    FOODS_2_001 anota ventas desde d_1 aunque no tenga precio hasta la semana del
    d_1842: que sus filas previas lleven ventas (y no ceros) demuestra que el
    recorte del pipeline elimina filas por falta de precio, no por valor.
    """
    units = {"FOODS_1_001": 2, "HOUSEHOLD_1_001": 3, "FOODS_2_001": 1}
    rows = []
    for item, daily_units in units.items():
        cat = item.split("_")[0]
        row = {
            "id": f"{item}_CA_1_evaluation",
            "item_id": item,
            "dept_id": f"{cat}_1",
            "cat_id": cat,
            "store_id": "CA_1",
            "state_id": "CA",
        }
        sales_by_day = {f"d_{n}": daily_units for n in range(1, N_DAYS + 1)}
        if item == "FOODS_1_001":
            sales_by_day.update({f"d_{n}": 0 for n in ZERO_DAYS})
        row.update(sales_by_day)
        rows.append(row)
    return pd.DataFrame(rows)


def build_prices() -> pd.DataFrame:
    """Precios semanales hasta la semana de d_1969: completas desde la semana 1; la tardía, desde
    su lanzamiento. Desde FUTURE_PRICE_WEEK, FOODS_1_001 cuesta 1,5 y HOUSEHOLD_1_001, 2,5."""
    last_week = week_of(CALENDAR_DAYS)
    future_prices = {"FOODS_1_001": 1.5, "HOUSEHOLD_1_001": 2.5}
    rows = [
        (item, week, future_prices[item] if week >= FUTURE_PRICE_WEEK else 2.0)
        for item in ("FOODS_1_001", "HOUSEHOLD_1_001")
        for week in range(FIRST_WEEK, last_week + 1)
    ]
    rows += [("FOODS_2_001", week, 5.0) for week in range(week_of(LATE_LAUNCH_D), last_week + 1)]
    return pd.DataFrame(rows, columns=["item_id", "wm_yr_wk", "sell_price"]).assign(store_id="CA_1")


def write_mini_dataset(tmp_path: Path) -> SourcePaths:
    """Escribe el mini-dataset como CSV en tmp_path y devuelve sus rutas."""
    sources = SourcePaths(
        sales=tmp_path / "ventas.csv",
        prices=tmp_path / "precios.csv",
        calendar=tmp_path / "calendario.csv",
    )
    build_sales().to_csv(sources.sales, index=False)
    build_prices().to_csv(sources.prices, index=False)
    build_calendar().to_csv(sources.calendar, index=False)
    return sources
