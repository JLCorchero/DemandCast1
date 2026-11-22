"""Bootstrap pareado de la diferencia de error entre modelos (tarea 4.4).

Decisiones aprobadas B1-B4 (2026-11-22). Todo es PAREADO: los mismos índices remuestreados sirven
a los dos modelos de cada pareja.

Precálculo (`error_matrices`): por modelo, serie y ventana, Σ|e|, Σ real y Σ coste C3 (de
`coste.daily_cost`); y por modelo, ventana y semana del horizonte (semana = ⌈(día − origen)/7⌉,
1-4), lo mismo. Solo filas con real (D6): cada modelo debe traer exactamente las mismas filas. El
bootstrap trabaja sobre esas matrices con `numpy`, sin volver a la base.

Esquemas:
- **Por series (B1, cifra principal)**: se remuestrean con reemplazo las series completas (unidad =
  serie en todas las ventanas). En cada remuestreo, WAPE de cada ventana = Σ ponderada |e| /
  Σ ponderada real, media de las ventanas (D4), y coste medio por ventana.
- **Por bloques semanales (contraste)**: se remuestrean con reemplazo las 16 semanas (4 ventanas ×
  4 semanas) entre las 16. Las ventanas pierden su identidad: la WAPE es la AGREGADA
  Σ|e| / Σ real de las semanas elegidas y el coste por ventana es Σ coste / nº de ventanas.

Estadísticas (primero − segundo): diferencia de WAPE (negativa = el primero mejora) y ahorro en €
por ventana de 28 días (coste del segundo − coste del primero; positivo = el primero ahorra).
IC percentil al 95 %, 10.000 remuestreos y `default_rng(42)` por llamada: determinista.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from demandcast.evaluation.coste import daily_cost
from demandcast.evaluation.fechas import normalize_dates

N_RESAMPLES = 10_000
SEED = 42
CONFIDENCE = 0.95
# Los remuestreos se generan por bloques fijos para acotar la memoria sin cambiar el resultado.
CHUNK_SIZE = 1_000
HORIZON_WEEKS = 4

IMPROVES = "mejora real"
INCONCLUSIVE = "no concluyente"
WORSENS = "empeora"


@dataclass(frozen=True)
class ErrorMatrices:
    """Σ|e|, Σ real y Σ coste por modelo, por (serie × ventana) y por semana."""

    models: tuple[str, ...]
    series_ids: tuple[str, ...]
    windows: tuple[str, ...]
    sales: np.ndarray  # (series, ventanas)
    abs_error: dict[str, np.ndarray]  # modelo -> (series, ventanas)
    cost: dict[str, np.ndarray]  # modelo -> (series, ventanas)
    week_labels: tuple[str, ...]  # "W1-S1", ..., en el orden de los vectores semanales
    week_sales: np.ndarray  # (semanas,)
    week_abs_error: dict[str, np.ndarray]  # modelo -> (semanas,)
    week_cost: dict[str, np.ndarray]  # modelo -> (semanas,)


def horizon_week(date: pd.Series, origin: pd.Series) -> pd.Series:
    """Semana del horizonte ⌈(día − origen)/7⌉: origen + 7 → 1 y origen + 8 → 2."""
    days = (pd.to_datetime(date) - pd.to_datetime(origin)).dt.days
    return np.ceil(days / 7).astype(int)


def error_matrices(
    rows: pd.DataFrame, origins: Mapping[str, pd.Timestamp], **cost_rates: object
) -> ErrorMatrices:
    """Precálculo desde filas con `model`, `backtest_window`, `id`, `date`, `cat_id`, `sales`,
    `forecast` y `sell_price`.

    Cada modelo debe cubrir exactamente las mismas (ventana, id, fecha) con real (D6) y los reales
    deben coincidir entre modelos; si no, `ValueError`.
    """
    rows = normalize_dates(rows)
    models = tuple(dict.fromkeys(rows["model"]))
    keys = ["backtest_window", "id", "date"]
    reference = rows[rows["model"] == models[0]].sort_values(keys).reset_index(drop=True)
    for model in models[1:]:
        other = rows[rows["model"] == model].sort_values(keys).reset_index(drop=True)
        if len(other) != len(reference) or not (other[keys] == reference[keys]).all().all():
            raise ValueError(f"{model} no cubre las mismas filas con real que {models[0]} (D6).")
        if not np.array_equal(other["sales"].to_numpy(), reference["sales"].to_numpy()):
            raise ValueError(f"{model} tiene ventas reales distintas de {models[0]}.")
    priced = daily_cost(rows, **cost_rates)
    priced = priced.assign(abs_error=priced["shortage"] + priced["excess"])
    priced["week"] = horizon_week(priced["date"], priced["backtest_window"].map(origins))
    if not priced["week"].between(1, HORIZON_WEEKS).all():
        raise ValueError("Hay fechas fuera de los 28 días del horizonte de su ventana.")

    series_ids = tuple(sorted(priced["id"].unique()))
    windows = tuple(sorted(priced["backtest_window"].unique()))
    base = priced[priced["model"] == models[0]]

    def by_series(frame: pd.DataFrame, column: str) -> np.ndarray:
        table = frame.pivot_table(
            index="id", columns="backtest_window", values=column, aggfunc="sum", fill_value=0.0
        )
        return table.reindex(index=series_ids, columns=windows, fill_value=0.0).to_numpy(float)

    week_index = [(w, k) for w in windows for k in range(1, HORIZON_WEEKS + 1)]

    def by_week(frame: pd.DataFrame, column: str) -> np.ndarray:
        sums = frame.groupby(["backtest_window", "week"])[column].sum()
        return np.array([float(sums.get((w, k), 0.0)) for w, k in week_index])

    return ErrorMatrices(
        models=models,
        series_ids=series_ids,
        windows=windows,
        sales=by_series(base, "sales"),
        abs_error={m: by_series(priced[priced["model"] == m], "abs_error") for m in models},
        cost={m: by_series(priced[priced["model"] == m], "cost") for m in models},
        week_labels=tuple(f"{w}-S{k}" for w, k in week_index),
        week_sales=by_week(base, "sales"),
        week_abs_error={m: by_week(priced[priced["model"] == m], "abs_error") for m in models},
        week_cost={m: by_week(priced[priced["model"] == m], "cost") for m in models},
    )


@dataclass(frozen=True)
class Differences:
    """Diferencias por remuestreo (primero − segundo) de dos modelos."""

    wape: np.ndarray  # diferencia de WAPE en puntos (negativa = el primero mejora)
    wape_relative: np.ndarray  # diferencia de WAPE / WAPE del segundo
    saving: np.ndarray  # ahorro del primero en € por ventana (positivo = ahorra)
    saving_relative: np.ndarray  # ahorro / coste del segundo


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """Cociente con NaN donde el denominador es 0 (el relativo no está definido)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def _differences(
    first_error: np.ndarray,
    second_error: np.ndarray,
    first_cost: np.ndarray,
    second_cost: np.ndarray,
) -> Differences:
    """De WAPE y coste por remuestreo de cada modelo a las diferencias."""
    wape = first_error - second_error
    saving = second_cost - first_cost
    return Differences(
        wape=wape,
        wape_relative=_ratio(wape, second_error),
        saving=saving,
        saving_relative=_ratio(saving, second_cost),
    )


def series_statistics(
    matrices: ErrorMatrices, first: str, second: str, counts: np.ndarray
) -> Differences:
    """Estadísticas por series con pesos `counts` (remuestreos × series): D4 y coste medio.

    WAPE de cada ventana = (counts @ Σ|e|) / (counts @ Σ real) y media de las ventanas.
    """
    sales = counts @ matrices.sales
    if (sales <= 0).any():
        raise ValueError(
            "Algún remuestreo no tiene ventas reales en alguna ventana (WAPE no definida)."
        )

    def wape(model: str) -> np.ndarray:
        return ((counts @ matrices.abs_error[model]) / sales).mean(axis=1)

    def cost(model: str) -> np.ndarray:
        return (counts @ matrices.cost[model]).mean(axis=1)

    return _differences(wape(first), wape(second), cost(first), cost(second))


def block_statistics(
    matrices: ErrorMatrices, first: str, second: str, counts: np.ndarray
) -> Differences:
    """Estadísticas por bloques semanales con recuentos `counts` (remuestreos × 16 semanas).

    WAPE agregada Σ|e| / Σ real y coste por ventana = Σ coste / nº de ventanas.
    """
    sales = counts @ matrices.week_sales
    if (sales <= 0).any():
        raise ValueError("Algún remuestreo no tiene ventas reales (WAPE agregada no definida).")
    n_windows = len(matrices.windows)

    def wape(model: str) -> np.ndarray:
        return (counts @ matrices.week_abs_error[model]) / sales

    def cost(model: str) -> np.ndarray:
        return (counts @ matrices.week_cost[model]) / n_windows

    return _differences(wape(first), wape(second), cost(first), cost(second))


def _concatenate(parts: Sequence[Differences]) -> Differences:
    return Differences(
        wape=np.concatenate([p.wape for p in parts]),
        wape_relative=np.concatenate([p.wape_relative for p in parts]),
        saving=np.concatenate([p.saving for p in parts]),
        saving_relative=np.concatenate([p.saving_relative for p in parts]),
    )


def series_bootstrap(
    matrices: ErrorMatrices,
    first: str,
    second: str,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> Differences:
    """Bootstrap por series: remuestrea con reemplazo las series completas (pareado)."""
    rng = np.random.default_rng(seed)
    n_series = len(matrices.series_ids)
    probabilities = np.full(n_series, 1.0 / n_series)
    parts = []
    for start in range(0, n_resamples, CHUNK_SIZE):
        size = min(CHUNK_SIZE, n_resamples - start)
        counts = rng.multinomial(n_series, probabilities, size=size).astype(float)
        parts.append(series_statistics(matrices, first, second, counts))
    return _concatenate(parts)


def weekly_block_bootstrap(
    matrices: ErrorMatrices,
    first: str,
    second: str,
    n_resamples: int = N_RESAMPLES,
    seed: int = SEED,
) -> Differences:
    """Bootstrap por bloques semanales: remuestrea con reemplazo entre las semanas (pareado)."""
    if (matrices.week_sales <= 0).any():
        raise ValueError("Hay semanas sin ventas reales: el WAPE agregado no está definido.")
    rng = np.random.default_rng(seed)
    n_weeks = len(matrices.week_labels)
    draws = rng.integers(0, n_weeks, size=(n_resamples, n_weeks))
    counts = (draws[:, :, None] == np.arange(n_weeks)).sum(axis=1).astype(float)
    return block_statistics(matrices, first, second, counts)


def percentile_interval(samples: np.ndarray, confidence: float = CONFIDENCE) -> tuple[float, float]:
    """IC percentil: los percentiles (1 − confianza)/2 y (1 + confianza)/2 de los remuestreos."""
    if np.isnan(samples).any():
        return float("nan"), float("nan")
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(samples, [tail, 100.0 - tail])
    return float(low), float(high)


def verdict(low: float, high: float, higher_is_better: bool) -> str:
    """ "mejora real" si el IC no contiene 0 a favor del primero, "empeora" si no lo contiene en
    contra y "no concluyente" si contiene 0. `higher_is_better`: ahorro (True) o WAPE (False)."""
    if low > 0:
        return IMPROVES if higher_is_better else WORSENS
    if high < 0:
        return WORSENS if higher_is_better else IMPROVES
    return INCONCLUSIVE


def win_share(samples: np.ndarray, higher_is_better: bool) -> float:
    """Proporción de remuestreos en que gana el primer modelo (estrictamente)."""
    return float(np.mean(samples > 0 if higher_is_better else samples < 0))


def point_estimate(matrices: ErrorMatrices, first: str, second: str, scheme: str) -> Differences:
    """Estimación puntual (pesos todos 1) con la definición de cada esquema ("series"/"bloques")."""
    if scheme == "series":
        counts = np.ones((1, len(matrices.series_ids)))
        return series_statistics(matrices, first, second, counts)
    if scheme == "bloques":
        counts = np.ones((1, len(matrices.week_labels)))
        return block_statistics(matrices, first, second, counts)
    raise ValueError(f"Esquema desconocido: {scheme!r}.")
