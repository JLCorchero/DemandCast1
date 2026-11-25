"""Formato de números en español para la demo (5.5): coma decimal y punto de millar."""

import math


def format_es(value: float, decimals: int = 3) -> str:
    """Número con coma decimal y punto de millar («n/d» si no está definido)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "n/d"
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def format_euros(value: float, decimals: int = 0) -> str:
    """Euros con coma decimal y punto de millar: 12.345 €."""
    return f"{format_es(value, decimals)} €"
