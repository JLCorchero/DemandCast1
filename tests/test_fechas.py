"""Pruebas del tipo único de fecha (datetime64[ns]) compartido por split y métricas."""

from datetime import date

import pandas as pd
import pytest

from demandcast.evaluation.fechas import normalize_dates

DAY = date(2016, 2, 1)


@pytest.mark.parametrize(
    "dates",
    [
        pd.Series([DAY], dtype="object"),  # date de Python
        pd.Series([pd.Timestamp(DAY)]),  # Timestamp
        pd.Series([DAY]).astype("datetime64[s]"),
        pd.Series([DAY]).astype("datetime64[us]"),  # como DuckDB .df()
        pd.Series([DAY]).astype("datetime64[ns]"),
    ],
    ids=["date", "timestamp", "datetime64-s", "datetime64-us", "datetime64-ns"],
)
def test_every_date_flavour_becomes_datetime64_ns(dates: pd.Series) -> None:
    """Cualquier representación del mismo día acaba con el mismo tipo y valor."""
    result = normalize_dates(pd.DataFrame({"id": ["A"], "date": dates}))

    assert str(result["date"].dtype) == "datetime64[ns]"
    assert result["date"].iloc[0] == pd.Timestamp(DAY)


def test_normalize_dates_does_not_modify_the_input() -> None:
    """Devuelve una copia: la entrada del llamador no cambia de tipo."""
    original = pd.DataFrame({"id": ["A"], "date": pd.Series([DAY], dtype="object")})

    normalize_dates(original)

    assert original["date"].dtype == "object"
