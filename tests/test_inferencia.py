"""Pruebas de la inferencia pura (5.2): posproceso a mano y el refactor de intervalos.

Sin base de datos ni entrenamiento: se prueban las funciones puras que `predict_from_artifacts`
usa para pasar de cuantiles reordenados a intervalo 80 % y pedido.
"""

import numpy as np
import pandas as pd
import pytest

from demandcast.evaluation.intervalos import (
    apply_interval_offsets,
    apply_order_offsets,
    calibrate_interval,
    calibrate_order,
    interval_offsets,
    order_offsets,
    order_quantiles,
)
from demandcast.models.inferencia import apply_quantile_postprocess, order_quantile_column

ORIGIN = pd.Timestamp("2020-03-01")
EARLY = pd.Timestamp("2020-02-20")


def test_apply_quantile_postprocess_by_hand() -> None:
    """Cuantiles ya reordenados -> intervalo 80 % calibrado y pedido redondeado.

    FOODS (τ_c = 0,75, Q̂_intervalo = +1, Q̂_pedido = 0): ensancha el intervalo, recorta a 0 y
    redondea al más cercano (2,5 → 3; 2,49 → 2). HOUSEHOLD (τ_c = 0,921..., Q̂_intervalo = −5,
    Q̂_pedido = +0,3): estrecha tanto que lo > hi → punto medio (5,25) y usa SU τ_c y SU Q̂.
    """
    taus = order_quantiles()
    ordered = pd.DataFrame(
        {
            0.025: [0.0, 0.0, 0.0, 0.0],
            0.10: [2.0, 0.5, 2.0, 5.0],
            0.75: [5.0, 2.5, 2.49, 1.0],
            0.90: [8.0, 1.5, 8.0, 5.5],
            taus["HOUSEHOLD"]: [6.0, 3.0, 3.0, 0.8],
            taus["HOBBIES"]: [7.0, 4.0, 4.0, 0.9],
            0.975: [9.0, 5.0, 9.0, 6.0],
        }
    )
    cat_id = pd.Series(["FOODS", "FOODS", "FOODS", "HOUSEHOLD"])

    lo, hi, order = apply_quantile_postprocess(
        ordered,
        cat_id,
        interval_offsets={"FOODS": 1.0, "HOUSEHOLD": -5.0},
        order_offsets={"FOODS": 0.0, "HOUSEHOLD": 0.3},
        tau_by_category={"FOODS": 0.75, "HOUSEHOLD": taus["HOUSEHOLD"]},
        rounding_rule="nearest",
    )

    assert lo.tolist() == [1.0, 0.0, 1.0, 5.25]
    assert hi.tolist() == [9.0, 2.5, 9.0, 5.25]
    assert order.tolist() == [5, 3, 2, 1]
    assert order.dtype == np.int64


def test_apply_offsets_equals_calibrate_functions() -> None:
    """El refactor no cambia el resultado: calibrar = calcular Q̂ + aplicar Q̂ (mismos valores)."""
    calibration = pd.DataFrame(
        {
            "cat_id": ["FOODS"] * 4 + ["HOUSEHOLD"] * 4,
            "date": EARLY,
            "lo": [2.0, 2.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0],
            "hi": [4.0, 4.0, 4.0, 4.0, 10.0, 10.0, 10.0, 10.0],
            "sales": [7.0, 1.0, 3.0, 2.0, 5.0, 5.0, 5.0, 5.0],
        }
    )
    target = pd.DataFrame(
        {
            "cat_id": ["FOODS", "HOUSEHOLD", "HOUSEHOLD", "HOUSEHOLD"],
            "lo": [2.0, 0.0, 2.0, 2.0],
            "hi": [4.0, 20.0, 8.0, 5.0],
        }
    )

    offsets = interval_offsets(calibration, 0.8, ORIGIN)
    applied, inverted = apply_interval_offsets(target, offsets)
    calibrated, calibrated_offsets, n_inverted = calibrate_interval(
        calibration, target, 0.8, ORIGIN
    )

    assert offsets == calibrated_offsets == {"FOODS": 3.0, "HOUSEHOLD": -5.0}
    pd.testing.assert_frame_equal(applied, calibrated)
    assert inverted == n_inverted == 2

    # Pedido por cuantil.
    order_calibration = pd.DataFrame(
        {
            "cat_id": ["FOODS"] * 7 + ["HOBBIES"] * 3,
            "date": EARLY,
            "order": [10.0] * 10,
            "sales": [8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 20.0, 7.0, 8.0, 9.0],
        }
    )
    order_target = pd.DataFrame(
        {"cat_id": ["FOODS", "FOODS", "HOBBIES", "HOBBIES"], "order": [4.0, 0.0, 5.0, 1.0]}
    )
    tau = {"FOODS": 0.75, "HOBBIES": 0.5}

    offsets = order_offsets(order_calibration, tau, ORIGIN)
    applied = apply_order_offsets(order_target, offsets)
    calibrated, calibrated_offsets = calibrate_order(order_calibration, order_target, tau, ORIGIN)

    assert offsets == calibrated_offsets == {"FOODS": 3.0, "HOBBIES": -2.0}
    np.testing.assert_array_equal(applied, calibrated)


def test_order_quantile_column_by_category_and_unknown() -> None:
    """Cada fila toma el τ_c de su categoría; una categoría sin τ_c → ValueError."""
    ordered = pd.DataFrame({0.5: [1.0, 2.0, 3.0], 0.9: [10.0, 20.0, 30.0]})
    cat_id = pd.Series(["A", "B", "A"])
    result = order_quantile_column(ordered, cat_id, {"A": 0.9, "B": 0.5})
    np.testing.assert_array_equal(result, [10.0, 2.0, 30.0])
    with pytest.raises(ValueError, match="τ_c"):
        order_quantile_column(ordered, pd.Series(["A", "C", "A"]), {"A": 0.9, "B": 0.5})
