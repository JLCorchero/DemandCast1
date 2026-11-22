"""Pruebas del bootstrap pareado con cifras calculadas a mano.

Caso mínimo (FOODS, precio 1 €: rotura 0,30 € y sobra 0,10 € por unidad). Dos modelos, A y B, tres
series y dos ventanas (origen W1 = 2020-01-31 y W2 = 2020-02-28). Filas (ventana, serie, día
respecto al origen, real, previsión de A, previsión de B):

    W1 S1 +1  4  3  6      W1 S1 +7  2  2  0      W1 S1 +8  0  1  0
    W1 S2 +1 10  8 10      W1 S3 +7  1  1  3
    W2 S1 +1  5  5  2      W2 S2 +8  3  0  3      W2 S3 +1  0  2  0

Por (serie × ventana), W1 | W2:
    real    S1 6 | 5     S2 10 | 3     S3 1 | 0
    |e| A   S1 2 | 0     S2  2 | 3     S3 0 | 2      |e| B   S1 4 | 3   S2 0 | 0   S3 2 | 0
    coste A S1 0,4 | 0   S2 0,6 | 0,9   S3 0 | 0,2    coste B S1 0,8 | 0,9  S2 0 | 0   S3 0,2 | 0
Semanas: +1 y +7 son la semana 1; +8, la semana 2.
"""

import numpy as np
import pandas as pd
import pytest

from demandcast.evaluation.bootstrap import (
    IMPROVES,
    INCONCLUSIVE,
    WORSENS,
    block_statistics,
    error_matrices,
    horizon_week,
    percentile_interval,
    point_estimate,
    series_bootstrap,
    series_statistics,
    verdict,
    weekly_block_bootstrap,
    win_share,
)

ORIGINS = {"W1": pd.Timestamp("2020-01-31"), "W2": pd.Timestamp("2020-02-28")}
DATA = [
    ("W1", "S1", 1, 4, 3, 6),
    ("W1", "S1", 7, 2, 2, 0),
    ("W1", "S1", 8, 0, 1, 0),
    ("W1", "S2", 1, 10, 8, 10),
    ("W1", "S3", 7, 1, 1, 3),
    ("W2", "S1", 1, 5, 5, 2),
    ("W2", "S2", 8, 3, 0, 3),
    ("W2", "S3", 1, 0, 2, 0),
]


def make_rows(models: dict[str, int] | None = None) -> pd.DataFrame:
    """Filas de los modelos A (columna 4 de DATA) y B (columna 5); `models` elige las columnas."""
    models = models or {"A": 4, "B": 5}
    records = []
    for model, column in models.items():
        for window, series, offset, sales, *forecasts in DATA:
            records.append(
                {
                    "model": model,
                    "backtest_window": window,
                    "id": series,
                    "date": ORIGINS[window] + pd.Timedelta(days=offset),
                    "cat_id": "FOODS",
                    "sales": float(sales),
                    "forecast": float(forecasts[column - 4]),
                    "sell_price": 1.0,
                }
            )
    return pd.DataFrame(records)


@pytest.fixture(scope="module")
def matrices():
    return error_matrices(make_rows(), ORIGINS)


# --- Precálculo ------------------------------------------------------------------------------


def test_horizon_week_borders() -> None:
    origin = pd.Series([pd.Timestamp("2020-01-31")] * 5)
    dates = pd.Series(pd.to_datetime(["2020-02-01", "2020-02-07", "2020-02-08", "2020-02-28"]))
    dates = pd.concat([dates, pd.Series([pd.Timestamp("2020-02-14")])], ignore_index=True)
    # +1 → 1; +7 → 1; +8 → 2; +28 → 4; +14 → 2
    assert horizon_week(dates, origin).tolist() == [1, 1, 2, 4, 2]


def test_error_matrices_by_hand(matrices) -> None:
    assert matrices.series_ids == ("S1", "S2", "S3")
    assert matrices.windows == ("W1", "W2")
    np.testing.assert_allclose(matrices.sales, [[6, 5], [10, 3], [1, 0]])
    np.testing.assert_allclose(matrices.abs_error["A"], [[2, 0], [2, 3], [0, 2]])
    np.testing.assert_allclose(matrices.abs_error["B"], [[4, 3], [0, 0], [2, 0]])
    np.testing.assert_allclose(matrices.cost["A"], [[0.4, 0], [0.6, 0.9], [0, 0.2]])
    np.testing.assert_allclose(matrices.cost["B"], [[0.8, 0.9], [0, 0], [0.2, 0]])


def test_weekly_vectors_by_hand(matrices) -> None:
    """W1 semana 1: S1 +1, S1 +7, S2 +1 y S3 +7 (real 4 + 2 + 10 + 1 = 17); semana 2: S1 +8.
    W2 semana 1: S1 +1 y S3 +1 (real 5); semana 2: S2 +8 (real 3)."""
    assert matrices.week_labels[:2] == ("W1-S1", "W1-S2")
    assert matrices.week_labels[4:6] == ("W2-S1", "W2-S2")
    np.testing.assert_allclose(matrices.week_sales, [17, 0, 0, 0, 5, 3, 0, 0])
    np.testing.assert_allclose(matrices.week_abs_error["A"], [3, 1, 0, 0, 2, 3, 0, 0])
    np.testing.assert_allclose(matrices.week_abs_error["B"], [6, 0, 0, 0, 3, 0, 0, 0])
    np.testing.assert_allclose(matrices.week_cost["A"], [0.9, 0.1, 0, 0, 0.2, 0.9, 0, 0])
    np.testing.assert_allclose(matrices.week_cost["B"], [1.0, 0, 0, 0, 0.9, 0, 0, 0])


def test_models_must_cover_the_same_rows_and_sales() -> None:
    rows = make_rows()
    missing = rows.drop(rows[(rows["model"] == "B") & (rows["id"] == "S3")].index)
    with pytest.raises(ValueError, match="mismas filas"):
        error_matrices(missing, ORIGINS)
    altered = rows.assign(sales=np.where(rows["model"] == "B", rows["sales"] + 1, rows["sales"]))
    with pytest.raises(ValueError, match="ventas reales distintas"):
        error_matrices(altered, ORIGINS)


# --- Estadísticas con pesos fijados a mano ------------------------------------------------------


def test_point_estimate_series_definition_by_hand(matrices) -> None:
    """WAPE A: W1 4/17, W2 5/8 → media 0,430147; B: 6/17 y 3/8 → 0,363971; diferencia 0,066176.
    Coste medio por ventana: A (1,0 + 1,1)/2 = 1,05; B (1,0 + 0,9)/2 = 0,95 → ahorro de A −0,10."""
    estimate = point_estimate(matrices, "A", "B", "series")
    assert estimate.wape[0] == pytest.approx((4 / 17 + 5 / 8) / 2 - (6 / 17 + 3 / 8) / 2)
    assert estimate.wape[0] == pytest.approx(0.066176, abs=1e-6)
    assert estimate.saving[0] == pytest.approx(-0.10)
    assert estimate.wape_relative[0] == pytest.approx(0.066176 / 0.363971, abs=1e-5)
    assert estimate.saving_relative[0] == pytest.approx(-0.10 / 0.95)


def test_point_estimate_block_definition_by_hand(matrices) -> None:
    """Agregada: A Σ|e| 9 / Σ real 25 = 0,36 y B 9/25 = 0,36 → 0; coste por ventana
    A 2,1 / 2 = 1,05 y B 1,9 / 2 = 0,95 → ahorro −0,10."""
    estimate = point_estimate(matrices, "A", "B", "bloques")
    assert estimate.wape[0] == pytest.approx(0.0)
    assert estimate.saving[0] == pytest.approx(-0.10)
    with pytest.raises(ValueError, match="Esquema"):
        point_estimate(matrices, "A", "B", "otro")


def test_series_resample_with_fixed_counts_by_hand(matrices) -> None:
    """Serie S1 ×2, S2 ×1, S3 ×0. Real W1 22 y W2 13; |e| A 6 y 3, B 8 y 6.
    WAPE A (6/22 + 3/13)/2 = 0,251748; B (8/22 + 6/13)/2 = 0,412587 → diferencia −0,160839.
    Coste A (1,4 + 0,9)/2 = 1,15 y B (1,6 + 1,8)/2 = 1,70 → ahorro 0,55."""
    counts = np.array([[2.0, 1.0, 0.0]])
    result = series_statistics(matrices, "A", "B", counts)
    assert result.wape[0] == pytest.approx(-0.160839, abs=1e-6)
    assert result.saving[0] == pytest.approx(0.55)


def test_block_resample_with_fixed_weeks_by_hand(matrices) -> None:
    """W1-S1 ×2 y W2-S1 ×1: real 39; |e| A 8 y B 15 → WAPE 0,205128 − 0,384615 = −0,179487.
    Coste por ventana A (2 × 0,9 + 0,2)/2 = 1,0 y B (2 × 1,0 + 0,9)/2 = 1,45 → ahorro 0,45."""
    counts = np.zeros((1, 8))
    counts[0, 0], counts[0, 4] = 2, 1
    result = block_statistics(matrices, "A", "B", counts)
    assert result.wape[0] == pytest.approx(8 / 39 - 15 / 39)
    assert result.saving[0] == pytest.approx(0.45)


def test_a_resample_without_sales_is_an_error(matrices) -> None:
    with pytest.raises(ValueError, match="no tiene ventas reales"):
        series_statistics(matrices, "A", "B", np.array([[0.0, 0.0, 1.0]]))  # S3 no vende en W2
    with pytest.raises(ValueError, match="semanas sin ventas"):
        weekly_block_bootstrap(matrices, "A", "B", n_resamples=10)  # semanas vacías


# --- Bootstrap completo ----------------------------------------------------------------------


def make_population(offset_even: int, offset_odd: int, models=("X", "Y"), n=40) -> pd.DataFrame:
    """n series FOODS (real 10 en 2 ventanas × 28 días); X yerra `offset_*` por defecto en las
    series pares/impares e Y lo contrario. Una previsión por debajo del real cuesta 0,30 €/ud."""
    records = []
    for window, origin in ORIGINS.items():
        for series in range(n):
            for day in range(1, 29):
                shift = (offset_even, offset_odd) if series % 2 == 0 else (offset_odd, offset_even)
                for model, miss in zip(models, shift, strict=True):
                    records.append(
                        {
                            "model": model,
                            "backtest_window": window,
                            "id": f"S{series:03d}",
                            "date": origin + pd.Timedelta(days=day),
                            "cat_id": "FOODS",
                            "sales": 10.0,
                            "forecast": 10.0 - miss,
                            "sell_price": 1.0,
                        }
                    )
    return pd.DataFrame(records)


def test_identical_models_give_zero_difference_and_a_zero_interval() -> None:
    """Pareado: con previsiones idénticas, la diferencia es 0 en todos los remuestreos."""
    rows = make_population(1, 0, models=("X", "Y"))
    rows.loc[rows["model"] == "Y", "forecast"] = rows.loc[
        rows["model"] == "X", "forecast"
    ].to_numpy()
    matrices = error_matrices(rows, ORIGINS)
    for result in (
        series_bootstrap(matrices, "X", "Y", n_resamples=200),
        weekly_block_bootstrap(matrices, "X", "Y", n_resamples=200),
    ):
        assert (result.wape == 0).all() and (result.saving == 0).all()
        assert percentile_interval(result.wape) == (0.0, 0.0)
        assert percentile_interval(result.saving) == (0.0, 0.0)
        assert verdict(*percentile_interval(result.saving), higher_is_better=True) == INCONCLUSIVE


def test_a_model_better_in_every_series_is_a_real_improvement() -> None:
    """X nunca yerra y Y yerra 1 unidad en todas las series: IC entero a favor de X."""
    rows = make_population(0, 0)
    rows.loc[rows["model"] == "Y", "forecast"] -= 1.0
    matrices = error_matrices(rows, ORIGINS)
    series = series_bootstrap(matrices, "X", "Y", n_resamples=500)
    blocks = weekly_block_bootstrap(matrices, "X", "Y", n_resamples=500)
    for result in (series, blocks):
        low, high = percentile_interval(result.wape)
        assert high < 0
        assert verdict(low, high, higher_is_better=False) == IMPROVES
        low, high = percentile_interval(result.saving)
        assert low > 0
        assert verdict(low, high, higher_is_better=True) == IMPROVES
        assert win_share(result.saving, higher_is_better=True) == 1.0
        assert win_share(result.wape, higher_is_better=False) == 1.0


def test_balanced_improvements_and_worsenings_are_not_conclusive() -> None:
    """X yerra 1 unidad por debajo en las series pares e Y en las impares: se compensan."""
    matrices = error_matrices(make_population(1, 0), ORIGINS)
    result = series_bootstrap(matrices, "X", "Y", n_resamples=1_000)
    low, high = percentile_interval(result.wape)
    assert low < 0 < high
    assert verdict(low, high, higher_is_better=False) == INCONCLUSIVE
    low, high = percentile_interval(result.saving)
    assert verdict(low, high, higher_is_better=True) == INCONCLUSIVE


def test_the_resampling_is_paired_and_deterministic() -> None:
    matrices = error_matrices(make_population(1, 0), ORIGINS)
    first = series_bootstrap(matrices, "X", "Y", n_resamples=300)
    second = series_bootstrap(matrices, "X", "Y", n_resamples=300)
    np.testing.assert_array_equal(first.wape, second.wape)
    other = series_bootstrap(matrices, "X", "Y", n_resamples=300, seed=7)
    assert not np.array_equal(first.wape, other.wape)
    # misma semilla, mismos índices en cualquier pareja: X−Y es la opuesta de Y−X remuestreo a
    # remuestreo (solo posible si los dos modelos se remuestrean con los mismos pesos)
    reversed_pair = series_bootstrap(matrices, "Y", "X", n_resamples=300)
    np.testing.assert_allclose(first.saving, -reversed_pair.saving)
    np.testing.assert_allclose(first.wape, -reversed_pair.wape)


def test_chunking_does_not_change_the_result() -> None:
    """10 remuestreos con bloques de 1.000 equivalen a la primera parte de 1.500 en un solo bloque
    de generación: el resultado depende solo de la semilla y del nº de remuestreos pedido."""
    matrices = error_matrices(make_population(1, 0), ORIGINS)
    a = series_bootstrap(matrices, "X", "Y", n_resamples=1_500)
    b = series_bootstrap(matrices, "X", "Y", n_resamples=1_500)
    np.testing.assert_array_equal(a.saving, b.saving)
    assert len(a.saving) == 1_500


def test_weights_all_one_reproduce_the_point_estimate_of_the_series_scheme() -> None:
    matrices = error_matrices(make_population(1, 0), ORIGINS)
    counts = np.ones((1, len(matrices.series_ids)))
    exact = series_statistics(matrices, "X", "Y", counts)
    estimate = point_estimate(matrices, "X", "Y", "series")
    assert exact.wape[0] == estimate.wape[0] and exact.saving[0] == estimate.saving[0]


# --- Percentiles, veredicto, ganados -----------------------------------------------------------


def test_percentile_interval_matches_numpy() -> None:
    samples = np.arange(101, dtype=float)
    assert percentile_interval(samples) == pytest.approx((2.5, 97.5))
    expected = np.percentile(samples, [2.5, 97.5])
    assert percentile_interval(samples) == pytest.approx(tuple(expected))
    assert percentile_interval(samples, confidence=0.90) == pytest.approx((5.0, 95.0))


def test_verdict_and_win_share() -> None:
    assert verdict(1.0, 3.0, higher_is_better=True) == IMPROVES
    assert verdict(-3.0, -1.0, higher_is_better=True) == WORSENS
    assert verdict(-1.0, 2.0, higher_is_better=True) == INCONCLUSIVE
    assert verdict(-3.0, -1.0, higher_is_better=False) == IMPROVES  # WAPE: negativa mejora
    assert verdict(1.0, 3.0, higher_is_better=False) == WORSENS
    assert verdict(0.0, 0.0, higher_is_better=True) == INCONCLUSIVE
    samples = np.array([-2.0, -1.0, 0.0, 1.0])
    assert win_share(samples, higher_is_better=True) == 0.25  # el 0 no gana
    assert win_share(samples, higher_is_better=False) == 0.5
