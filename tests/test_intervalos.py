"""Pruebas de posproceso, CQR y métricas de intervalos con cifras calculadas a mano."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from demandcast.evaluation.intervalos import (
    INTERVAL_LEVELS,
    all_quantiles,
    build_evaluation,
    calibrate_interval,
    calibrate_order,
    conformal_offset,
    conformal_rank,
    count_crossings,
    coverage,
    mean_width,
    order_quantiles,
    pinball_loss,
    quantile_column,
    rearrange,
    round_bounds,
)

ORIGIN = pd.Timestamp("2020-03-01")
EARLY = pd.Timestamp("2020-02-20")


# --- order_quantiles y cuantiles --------------------------------------------------------------


def test_order_quantiles_from_the_cost_constants() -> None:
    """FOODS 0,30/(0,30+0,10) = 0,75; HOUSEHOLD 0,35/0,38 = 0,921; HOBBIES 0,40/0,43 = 0,930."""
    taus = order_quantiles()
    assert taus["FOODS"] == 0.75
    assert taus["HOUSEHOLD"] == pytest.approx(0.35 / 0.38)
    assert taus["HOBBIES"] == pytest.approx(0.40 / 0.43)
    assert round(taus["HOUSEHOLD"], 3) == 0.921
    assert round(taus["HOBBIES"], 3) == 0.930


def test_order_quantiles_read_the_module_they_are_given() -> None:
    fake = SimpleNamespace(
        STOCKOUT_MARGIN={"X": 0.5, "Y": 0.2}, OVERSTOCK_RATE={"X": 0.5, "Y": 0.6}
    )
    assert order_quantiles(fake) == {"X": 0.5, "Y": 0.25}
    with pytest.raises(ValueError, match="mismas categorías"):
        order_quantiles(SimpleNamespace(STOCKOUT_MARGIN={"X": 1.0}, OVERSTOCK_RATE={"Y": 1.0}))


def test_all_quantiles_are_the_seven_of_the_design() -> None:
    quantiles = all_quantiles()
    assert len(quantiles) == 7
    assert list(quantiles) == sorted(quantiles)
    assert {0.025, 0.1, 0.9, 0.975} <= set(quantiles)
    assert {round(q, 3) for q in quantiles} == {0.025, 0.1, 0.75, 0.9, 0.921, 0.93, 0.975}
    assert INTERVAL_LEVELS == {0.80: (0.10, 0.90), 0.95: (0.025, 0.975)}


# --- rearrange y round_bounds ----------------------------------------------------------------


def test_rearrange_sorts_a_crossed_row_and_clips_negatives() -> None:
    wide = pd.DataFrame(
        {0.1: [5.0, -1.0, 1.0], 0.5: [2.0, 3.0, 2.0], 0.9: [9.0, 2.0, 3.0]},
        index=["cruzada", "negativa", "ordenada"],
    )
    result = rearrange(wide)
    assert result.loc["cruzada"].tolist() == [2.0, 5.0, 9.0]
    assert result.loc["negativa"].tolist() == [0.0, 2.0, 3.0]  # -1 → 0 y luego se ordena
    assert result.loc["ordenada"].tolist() == [1.0, 2.0, 3.0]
    assert list(result.columns) == [0.1, 0.5, 0.9]
    assert count_crossings(wide) == 2  # la cruzada y la negativa (0, 3, 2 tras recortar)
    assert (np.diff(result.to_numpy(), axis=1) >= 0).all()


def test_round_bounds_floor_below_ceil_above_and_exact_integers_stay() -> None:
    lower, upper = round_bounds(np.array([2.7, 3.0, 0.2]), np.array([2.1, 3.0, 0.0]))
    assert lower.tolist() == [2.0, 3.0, 0.0]
    assert upper.tolist() == [3.0, 3.0, 0.0]  # un 3,0 no sube a 4


# --- CQR -------------------------------------------------------------------------------------


def test_conformal_rank_and_offset_by_hand() -> None:
    assert conformal_rank(4, 0.8) == 4  # ⌈5 × 0,8⌉
    assert conformal_rank(9, 0.5) == 5  # ⌈10 × 0,5⌉
    assert conformal_rank(19, 0.95) == 19  # ⌈20 × 0,95⌉ (sin error de coma flotante)
    scores = np.array([5.0, 1.0, 3.0, 2.0])
    assert conformal_offset(scores, 0.8) == 5.0
    assert conformal_offset(scores, 0.5) == 3.0  # ⌈2,5⌉ = 3 → tercer menor
    with pytest.raises(ValueError, match="insuficiente"):
        conformal_offset(np.array([1.0, 2.0, 3.0]), 0.8)  # ⌈4 × 0,8⌉ = 4 > 3
    with pytest.raises(ValueError, match="No hay puntuaciones"):
        conformal_offset(np.array([]), 0.8)


def _calibration(rows: list[tuple]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["cat_id", "date", "lo", "hi", "sales"]).assign(date=EARLY)


def test_cqr_interval_widens_narrows_and_fixes_inverted_by_hand() -> None:
    """FOODS (intervalos [2, 4], reales 7, 1, 3, 2): E = 3, 1, −1, 0; n = 4, nivel 0,8 → Q̂ = 3
    (el 4.º menor) → [2, 4] pasa a [−1 → 0, 7].
    HOUSEHOLD ([0, 10] con real 5 cuatro veces): E = −5 → Q̂ = −5 → estrecha: [0, 20] → [5, 15];
    [2, 8] → [7, 3], invertido → 5 y 5; [2, 5] → [7, 0], invertido → rint(3,5) = 4 (par)."""
    calibration = _calibration(
        [("FOODS", None, 2.0, 4.0, y) for y in (7.0, 1.0, 3.0, 2.0)]
        + [("HOUSEHOLD", None, 0.0, 10.0, 5.0)] * 4
    )
    target = pd.DataFrame(
        {
            "cat_id": ["FOODS", "HOUSEHOLD", "HOUSEHOLD", "HOUSEHOLD"],
            "lo": [2.0, 0.0, 2.0, 2.0],
            "hi": [4.0, 20.0, 8.0, 5.0],
        }
    )

    result, offsets, inverted = calibrate_interval(calibration, target, 0.8, ORIGIN)

    assert offsets == {"FOODS": 3.0, "HOUSEHOLD": -5.0}
    assert result["lo"].tolist() == [0.0, 5.0, 5.0, 4.0]
    assert result["hi"].tolist() == [7.0, 15.0, 5.0, 4.0]
    assert inverted == 2
    assert target["lo"].tolist() == [2.0, 0.0, 2.0, 2.0]  # no modifica la entrada


def test_cqr_is_independent_per_category() -> None:
    """Cambiar la calibración de HOUSEHOLD no mueve el Q̂ ni el resultado de FOODS."""
    foods = [("FOODS", None, 2.0, 4.0, y) for y in (7.0, 1.0, 3.0, 2.0)]
    target = pd.DataFrame({"cat_id": ["FOODS"], "lo": [2.0], "hi": [4.0]})
    first, offsets_a, _ = calibrate_interval(
        _calibration([*foods, *[("HOUSEHOLD", None, 0.0, 10.0, 5.0)] * 4]), target, 0.8, ORIGIN
    )
    second, offsets_b, _ = calibrate_interval(
        _calibration([*foods, *[("HOUSEHOLD", None, 0.0, 1.0, 50.0)] * 4]), target, 0.8, ORIGIN
    )
    assert offsets_a["FOODS"] == offsets_b["FOODS"] == 3.0
    pd.testing.assert_frame_equal(first, second)


def test_cqr_unknown_category_and_future_calibration_dates_are_errors() -> None:
    calibration = _calibration([("FOODS", None, 2.0, 4.0, y) for y in (7.0, 1.0, 3.0, 2.0)])
    target = pd.DataFrame({"cat_id": ["HOBBIES"], "lo": [1.0], "hi": [2.0]})
    with pytest.raises(ValueError, match="sin calibración"):
        calibrate_interval(calibration, target, 0.8, ORIGIN)
    leaking = calibration.assign(date=ORIGIN + pd.Timedelta(days=1))
    ok = pd.DataFrame({"cat_id": ["FOODS"], "lo": [1.0], "hi": [2.0]})
    with pytest.raises(ValueError, match="Fuga temporal en la calibración"):
        calibrate_interval(leaking, ok, 0.8, ORIGIN)
    # el origen mismo sí vale (fecha == origen)
    calibrate_interval(calibration.assign(date=ORIGIN), ok, 0.8, ORIGIN)


def test_cqr_order_by_hand() -> None:
    """FOODS τ = 0,75, n = 7: E = y − q = −2, −1, 0, 1, 2, 3, 10 → ⌈8 × 0,75⌉ = 6.º → Q̂ = 3:
    pedido 4 → 7 y pedido 0 → 3. HOBBIES τ = 0,5, n = 3: E = −3, −2, −1 → ⌈4 × 0,5⌉ = 2.º →
    Q̂ = −2: pedido 5 → 3 y pedido 1 → max(−1, 0) = 0."""
    q = 10.0
    calibration = pd.DataFrame(
        {
            "cat_id": ["FOODS"] * 7 + ["HOBBIES"] * 3,
            "date": EARLY,
            "order": [q] * 10,
            "sales": [q + e for e in (-2, -1, 0, 1, 2, 3, 10)] + [q - 3, q - 2, q - 1],
        }
    )
    target = pd.DataFrame(
        {"cat_id": ["FOODS", "FOODS", "HOBBIES", "HOBBIES"], "order": [4.0, 0.0, 5.0, 1.0]}
    )

    calibrated, offsets = calibrate_order(
        calibration, target, {"FOODS": 0.75, "HOBBIES": 0.5}, ORIGIN
    )

    assert offsets == {"FOODS": 3.0, "HOBBIES": -2.0}
    assert calibrated.tolist() == [7.0, 3.0, 3.0, 0.0]
    with pytest.raises(ValueError, match="Fuga temporal en la calibración"):
        calibrate_order(
            calibration.assign(date=ORIGIN + pd.Timedelta(days=1)),
            target,
            {"FOODS": 0.75, "HOBBIES": 0.5},
            ORIGIN,
        )


# --- Métricas --------------------------------------------------------------------------------


def test_coverage_counts_the_endpoints_as_inside() -> None:
    sales = np.array([2.0, 4.0, 6.0])
    lower = np.array([2.0, 4.0, 7.0])
    upper = np.array([2.0, 5.0, 8.0])
    assert coverage(sales, lower, upper) == pytest.approx(2 / 3)  # 2 en [2, 2] y 4 en [4, 5]
    assert mean_width(lower, upper) == pytest.approx((0 + 1 + 1) / 3)


def test_pinball_loss_by_hand_above_and_below() -> None:
    """y = 10 y q = 6 (real por encima): τ = 0,1 → 0,1 × 4 = 0,4; τ = 0,9 → 3,6.
    y = 2 y q = 6 (real por debajo): τ = 0,1 → (0,1 − 1)(−4) = 3,6; τ = 0,9 → 0,4."""
    sales, forecast = np.array([10.0, 2.0]), np.array([6.0, 6.0])
    assert pinball_loss(sales, forecast, 0.1) == pytest.approx([0.4, 3.6])
    assert pinball_loss(sales, forecast, 0.9) == pytest.approx([3.6, 0.4])


# --- Canal completo ---------------------------------------------------------------------------

ORIGINS = {
    "W0": pd.Timestamp("2020-01-31"),
    "W1": pd.Timestamp("2020-02-28"),
    "W2": pd.Timestamp("2020-03-27"),
    "W3": pd.Timestamp("2020-04-24"),
}
IDS = {"FOODS": [f"F{i}" for i in range(10)], "HOBBIES": [f"B{i}" for i in range(10)]}
CENTER = {"FOODS": 5.0, "HOBBIES": 3.0}


def make_pipeline_inputs(seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """4 ventanas × 20 series × 3 días. Cuantil τ de cada fila = centro + (τ − 0,5) × 10
    (monótono): FOODS (centro 5) vale 0,25 para τ = 0,025 y 7,5 para τ = 0,75."""
    generator = np.random.default_rng(seed)
    raw_rows, actual_rows = [], []
    for window, origin in ORIGINS.items():
        for category, ids in IDS.items():
            for series_id in ids:
                for day in range(1, 4):
                    date = origin + pd.Timedelta(days=day)
                    actual_rows.append(
                        {
                            "backtest_window": window,
                            "id": series_id,
                            "date": date,
                            "sales": float(generator.integers(0, 12)),
                            "cat_id": category,
                            "sell_price": 2.0,
                        }
                    )
                    for quantile in all_quantiles():
                        raw_rows.append(
                            {
                                "backtest_window": window,
                                "id": series_id,
                                "date": date,
                                "quantile": quantile,
                                "value": CENTER[category] + (quantile - 0.5) * 10,
                                "is_fallback": False,
                            }
                        )
    return pd.DataFrame(raw_rows), pd.DataFrame(actual_rows)


def test_pipeline_postprocess_values_by_hand() -> None:
    raw, actuals = make_pipeline_inputs()
    rows = build_evaluation(raw, actuals, ORIGINS).rows
    foods = rows[rows["cat_id"] == "FOODS"].iloc[0]
    # FOODS, centro 5: q0,1 = 1 → floor 1; q0,9 = 9 → ceil 9; q0,025 = 0,25 → 0; q0,975 = 9,75 → 10
    assert (foods["lo_raw_80"], foods["hi_raw_80"]) == (1.0, 9.0)
    assert (foods["lo_raw_95"], foods["hi_raw_95"]) == (0.0, 10.0)
    assert foods["order_raw"] == 8.0  # τ = 0,75 → 5 + 2,5 = 7,5 → ceil 8
    hobbies = rows[rows["cat_id"] == "HOBBIES"].iloc[0]
    # HOBBIES, centro 3, τ = 0,9302: 3 + (0,9302 − 0,5) × 10 = 7,302 → ceil 8
    assert hobbies["order_raw"] == 8.0
    assert set(rows["backtest_window"]) == {"W1", "W2", "W3"}  # W0 no se evalúa
    assert len(rows) == 3 * 20 * 3


def test_pipeline_calibrates_each_window_with_the_previous_one_only() -> None:
    """No-fuga con VARIOS orígenes a la vez: cambiar los reales de W2 no mueve su Q̂ (que sale de
    W1) pero sí el de W3 (que sale de W2); cambiar los de W1 mueve el de W2."""
    raw, actuals = make_pipeline_inputs()
    base = build_evaluation(raw, actuals, ORIGINS).offsets

    def offsets_after_changing(window: str) -> pd.DataFrame:
        changed = actuals.copy()
        changed.loc[changed["backtest_window"] == window, "sales"] += 50.0
        return build_evaluation(raw, changed, ORIGINS).offsets

    def same(first: pd.DataFrame, second: pd.DataFrame, window: str) -> bool:
        a = first[first["backtest_window"] == window]["q_hat"].to_numpy()
        b = second[second["backtest_window"] == window]["q_hat"].to_numpy()
        return bool(np.array_equal(a, b))

    after_w2 = offsets_after_changing("W2")
    assert same(base, after_w2, "W1") and same(base, after_w2, "W2")
    assert not same(base, after_w2, "W3")
    after_w1 = offsets_after_changing("W1")
    assert same(base, after_w1, "W1")
    assert not same(base, after_w1, "W2")
    assert same(base, after_w1, "W3")
    after_w0 = offsets_after_changing("W0")
    assert not same(base, after_w0, "W1") and same(base, after_w0, "W2")
    # cada fila de Q̂ lleva n_cal y la categoría
    assert set(base["cat_id"]) == {"FOODS", "HOBBIES"}
    assert (base["n_cal"] == 30).all()


def test_pipeline_missing_quantile_or_forecast_is_an_error() -> None:
    raw, actuals = make_pipeline_inputs()
    no_quantile = raw[~((raw["quantile"] == 0.9) & (raw["backtest_window"] == "W1"))]
    with pytest.raises(ValueError, match="Faltan cuantiles"):
        build_evaluation(no_quantile, actuals, ORIGINS)
    victim = (raw["id"] == "F0") & (raw["backtest_window"] == "W2")
    with pytest.raises(ValueError, match="reales sin previsión"):
        build_evaluation(raw[~victim], actuals, ORIGINS)
    with pytest.raises(ValueError, match="al menos dos ventanas"):
        build_evaluation(raw, actuals, {"W0": ORIGINS["W0"]})


def test_pipeline_counts_inverted_intervals_and_crossings() -> None:
    raw, actuals = make_pipeline_inputs()
    # Cruza dos cuantiles de una fila de W1: q0,1 = 9 y q0,9 = 1 en F0 el primer día.
    row = (raw["id"] == "F0") & (raw["backtest_window"] == "W1")
    first_day = raw["date"] == ORIGINS["W1"] + pd.Timedelta(days=1)
    raw.loc[row & first_day & (raw["quantile"] == 0.1), "value"] = 9.0
    raw.loc[row & first_day & (raw["quantile"] == 0.9), "value"] = 1.0
    evaluation = build_evaluation(raw, actuals, ORIGINS)
    crossings = evaluation.crossings.set_index("backtest_window")["n_crossings"]
    assert crossings["W1"] == 1 and crossings["W0"] == 0
    # tras reordenar, el cuantil 0,1 de esa fila no supera al 0,9
    fixed = evaluation.rows[evaluation.rows["id"] == "F0"]
    fixed = fixed[fixed["date"] == ORIGINS["W1"] + pd.Timedelta(days=1)]
    assert (fixed[quantile_column(0.1)] <= fixed[quantile_column(0.9)]).all()
    assert (evaluation.corrections["n_inverted"] >= 0).all()
