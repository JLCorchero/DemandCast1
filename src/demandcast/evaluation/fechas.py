"""Tipo único de fecha del backtesting: datetime64[ns].

En pandas 3.1, un date de Python junto a un datetime64 (o dos resoluciones
distintas, como [s] y [us]) compara y une MAL en silencio: el merge queda vacío
o falla. El split y las métricas pasan por esta función para que todas las
fechas que se cruzan tengan exactamente el mismo tipo.
"""

import pandas as pd


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Copia del DataFrame con la columna date como datetime64[ns]."""
    return df.assign(date=pd.to_datetime(df["date"]).astype("datetime64[ns]"))
