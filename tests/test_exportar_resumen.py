"""Pruebas del exportador del resumen del backtesting a JSON (5.5).

Cifras de juguete calculadas a mano para `build_summary`, el esquema de bootstrap de
`_bootstrap_rows` y, con la base real, el JSON versionado.
"""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest
from test_intervalos import ORIGINS, make_pipeline_inputs

from demandcast.evaluation import coste
from demandcast.evaluation.bootstrap import Differences
from demandcast.evaluation.coste import daily_cost
from demandcast.evaluation.exportar_resumen import (
    _bootstrap_rows,
    build_policy_sweep,
    build_summary,
    main,
    policy_name,
    policy_sweep_rows,
    policy_values,
    sweep_levels,
)
from demandcast.evaluation.informe_bootstrap import SAVING, WAPE, Pair, PairResult
from demandcast.evaluation.informe_comun import RESULTS_DIR
from demandcast.evaluation.intervalos import build_evaluation, order_quantiles
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH

WINDOWS = ["W1", "W2", "W3", "W4"]


def _metrics() -> pd.DataFrame:
    rows = []
    for model, wape in (("m1", [0.1, 0.15, 0.25, 0.3]), ("m2", [0.3, 0.25, 0.35, 0.3])):
        for window, value in zip(WINDOWS, wape, strict=True):
            rows.append(
                {
                    "model": model,
                    "backtest_window": window,
                    "wape": value,
                    "mae": value + 1.0,
                    "rmse": value + 2.0,
                }
            )
    return pd.DataFrame(rows)


def _costs() -> pd.DataFrame:
    data = {
        "m1": ((100, 200, 300, 400), (60, 120, 180, 280), (40, 80, 120, 120)),
        "m2": ((400, 300, 200, 100), (300, 220, 140, 60), (100, 80, 60, 40)),
    }
    rows = []
    for model, (cost, stockout, overstock) in data.items():
        for window, c, s, o in zip(WINDOWS, cost, stockout, overstock, strict=True):
            rows.append(
                {
                    "model": model,
                    "backtest_window": window,
                    "cost": float(c),
                    "stockout_cost": float(s),
                    "overstock_cost": float(o),
                }
            )
    return pd.DataFrame(rows)


def _series_cost(values: list[float]) -> pd.DataFrame:
    # Desglose: 60 % rotura y 40 % sobrestock del coste de cada ventana.
    return pd.DataFrame(
        {
            "backtest_window": WINDOWS,
            "cost": values,
            "stockout_cost": [value * 0.6 for value in values],
            "overstock_cost": [value * 0.4 for value in values],
        }
    )


def _sweep() -> dict:
    return {
        "levels": [0.75],
        "rounding_rule": "nearest",
        "assumptions": {},
        "rows": [],
    }


BOOTSTRAP = [
    {
        "first": "m1",
        "second": "m2",
        "metric": "wape",
        "point": -0.1,
        "ci_low": -0.2,
        "ci_high": -0.05,
        "verdict": "mejora real",
    }
]


def test_build_summary_con_cifras_a_mano() -> None:
    summary = build_summary(
        date(2026, 11, 25),
        WINDOWS,
        _metrics(),
        _costs(),
        _series_cost([50.0, 60.0, 70.0, 80.0]),
        _series_cost([100.0, 120.0, 140.0, 160.0]),
        BOOTSTRAP,
        _sweep(),
    )

    assert summary["generated_on"] == "2026-11-25"
    assert summary["windows"] == WINDOWS

    # Modelos ordenados por WAPE media: m1 (0,2) antes que m2 (0,3).
    assert [m["model"] for m in summary["models"]] == ["m1", "m2"]

    m1 = summary["models"][0]
    assert m1["wape"] == pytest.approx({"W1": 0.1, "W2": 0.15, "W3": 0.25, "W4": 0.3, "mean": 0.2})
    assert m1["mae"]["mean"] == pytest.approx(1.2)
    assert m1["rmse"]["mean"] == pytest.approx(2.2)
    assert m1["cost_eur"] == pytest.approx(
        {"W1": 100.0, "W2": 200.0, "W3": 300.0, "W4": 400.0, "mean": 250.0}
    )
    assert m1["stockout_eur_mean"] == pytest.approx(160.0)
    assert m1["overstock_eur_mean"] == pytest.approx(90.0)

    # Pedido frente al directo: 130 − 65 = 65 € y 50 %.
    order = summary["order_policy"]
    assert order["model"] == "lightgbm_quantile pedido + CQR"
    assert order["cost_eur"]["mean"] == pytest.approx(65.0)
    assert order["saving_vs_direct_eur_mean"] == pytest.approx(65.0)
    assert order["saving_vs_direct_pct"] == pytest.approx(50.0)
    # Desglose real del pedido: 60 % / 40 % del coste medio (65 €).
    assert order["stockout_eur_mean"] == pytest.approx(39.0)
    assert order["overstock_eur_mean"] == pytest.approx(26.0)
    assert order["stockout_eur_mean"] + order["overstock_eur_mean"] == pytest.approx(
        order["cost_eur"]["mean"]
    )
    assert summary["order_policy_sweep"] == _sweep()

    assert summary["bootstrap"] == BOOTSTRAP


def test_build_summary_json_sin_nan() -> None:
    summary = build_summary(
        date(2026, 11, 25),
        WINDOWS,
        _metrics(),
        _costs(),
        _series_cost([50.0, 60.0, 70.0, 80.0]),
        _series_cost([100.0, 120.0, 140.0, 160.0]),
        BOOTSTRAP,
        _sweep(),
    )

    def rechazar(value: str) -> None:
        raise AssertionError(f"valor no finito en el JSON: {value}")

    # dump con allow_nan=False fallaría si hubiera NaN; loads con parse_constant también.
    texto = json.dumps(summary, allow_nan=False)
    parsed = json.loads(texto, parse_constant=rechazar)
    assert parsed["models"][0]["wape"]["mean"] == pytest.approx(0.2)


def _differences(wape0: float, saving0: float) -> Differences:
    return Differences(
        wape=np.array([wape0, wape0 * 2, wape0 * 3]),
        wape_relative=np.array([wape0 / 10.0] * 3),
        saving=np.array([saving0, saving0 * 2, saving0 * 3]),
        saving_relative=np.array([saving0 / 100.0] * 3),
    )


def test_bootstrap_rows_extrae_esquema_por_series() -> None:
    pair = Pair("A", "B", (WAPE, SAVING))
    result = PairResult(
        pair=pair,
        series=_differences(-0.023, 2173.0),
        blocks=_differences(-0.023, 2173.0),
        point_series=_differences(-0.023, 2173.0),
        point_blocks=_differences(-0.023, 2173.0),
    )

    rows = _bootstrap_rows([result])

    assert [row["metric"] for row in rows] == ["wape", "eur"]
    assert rows[0]["first"] == "A" and rows[0]["second"] == "B"
    assert rows[0]["point"] == pytest.approx(-0.023)
    assert rows[0]["ci_low"] < rows[0]["ci_high"]
    assert rows[0]["verdict"] == "mejora real"  # WAPE negativa (mejora)
    assert rows[1]["point"] == pytest.approx(2173.0)
    assert rows[1]["verdict"] == "mejora real"  # ahorro positivo


def test_main_faltan_resultados_devuelve_1(tmp_path) -> None:
    code = main(
        metrics_path=tmp_path / "a.parquet",
        predictions_path=tmp_path / "b.parquet",
        quantile_path=tmp_path / "c.parquet",
        db_path=tmp_path / "x.duckdb",
        output_path=tmp_path / "resumen.json",
    )
    assert code == 1
    assert not (tmp_path / "resumen.json").exists()


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_resumen_versionado_tiene_los_5_modelos() -> None:
    path = RESULTS_DIR / "resumen_backtesting.json"
    assert path.is_file()
    summary = json.loads(path.read_text(encoding="utf-8"))

    assert len(summary["models"]) == 5
    direct = next(m for m in summary["models"] if m["model"] == "lightgbm_direct")
    assert direct["wape"]["mean"] == pytest.approx(0.725, abs=0.001)


# --- Barrido de políticas de pedido (6.2d) ------------------------------------------------------


def test_sweep_levels_are_the_trained_order_levels_from_0_5() -> None:
    levels = sweep_levels()
    assert len(levels) == 5
    assert levels[0] == 0.75 and levels[1] == 0.9 and levels[-1] == 0.975
    assert levels[2] == pytest.approx(0.921, abs=1e-3)
    assert levels[3] == pytest.approx(0.930, abs=1e-3)
    assert all(level >= 0.5 for level in levels)
    assert [policy_name(level) for level in levels] == [
        "q0.75",
        "q0.9",
        "q0.921",
        "q0.93",
        "q0.975",
    ]
    assert policy_name(None) == "mean"


def _four_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "backtest_window": ["W1"] * 4,
            "cat_id": ["FOODS", "FOODS", "FOODS", "HOBBIES"],
            # faltante, sobrante, acierto (precios distintos) y faltante con decimales
            "sales": [5.0, 1.0, 2.0, 10.0],
            "forecast": [3.0, 4.0, 2.0, 6.5],
            "sell_price": [2.0, 3.0, 5.0, 1.0],
        }
    )


def test_policy_values_by_hand_with_shortage_excess_and_hit() -> None:
    result = policy_values(_four_rows(), "q0.75", 0.75).set_index("cat_id")

    # FOODS: faltan 2 uds × 2 € = 4; sobran 3 uds × 3 € = 9; el acierto no suma.
    assert result.loc["FOODS", "shortage_value_eur"] == pytest.approx(4.0)
    assert result.loc["FOODS", "excess_value_eur"] == pytest.approx(9.0)
    assert result.loc["FOODS", "n_rows"] == 3
    # HOBBIES: faltan 3,5 uds × 1 € = 3,5.
    assert result.loc["HOBBIES", "shortage_value_eur"] == pytest.approx(3.5)
    assert result.loc["HOBBIES", "excess_value_eur"] == pytest.approx(0.0)
    assert set(result["policy"]) == {"q0.75"}
    assert set(result["level"]) == {0.75}


def test_policy_values_rejects_missing_forecast_sales_or_price() -> None:
    for column in ("forecast", "sales", "sell_price"):
        broken = _four_rows()
        broken.loc[0, column] = np.nan
        with pytest.raises(ValueError, match=column):
            policy_values(broken, "mean", None)


def _sweep_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw, actuals = make_pipeline_inputs()
    base = build_evaluation(raw, actuals, ORIGINS).rows[
        ["backtest_window", "id", "date", "cat_id", "sales", "sell_price"]
    ]
    # Previsión continua del directo: 2,4 en todas las filas evaluadas (sin redondear).
    direct = base[["backtest_window", "id", "date"]].assign(forecast=2.4)
    return raw, actuals, base, direct


def test_policy_sweep_mean_uses_continuous_forecast_and_quantiles_use_the_order() -> None:
    raw, actuals, base, direct = _sweep_inputs()
    levels = [0.75, 0.9]
    rows = policy_sweep_rows(raw, actuals, ORIGINS, direct, levels, "nearest", base)

    assert list(rows["policy"].unique()) == ["mean", "q0.75", "q0.9"]
    assert rows["level"].isna().sum() == 6 and set(rows["level"].dropna()) == {0.75, 0.9}
    # 3 políticas × 2 categorías × 3 ventanas evaluadas (W0 solo calibra); 10 series × 3 días.
    assert len(rows) == 3 * 2 * 3
    assert (rows["n_rows"] == 30).all()

    # mean: faltante Σ max(y − 2,4; 0) × 2 € (sin redondear el 2,4) con las ventas de cada ventana.
    mean = rows[rows["policy"] == "mean"].set_index(["cat_id", "backtest_window"])
    sales = base[(base["cat_id"] == "FOODS") & (base["backtest_window"] == "W1")]["sales"]
    assert mean.loc[("FOODS", "W1"), "shortage_value_eur"] == pytest.approx(
        float(np.clip(sales - 2.4, 0, None).sum() * 2.0)
    )
    assert mean.loc[("FOODS", "W1"), "excess_value_eur"] == pytest.approx(
        float(np.clip(2.4 - sales, 0, None).sum() * 2.0)
    )

    # q0.9: faltante − sobrante = Σ (y − pedido calibrado y redondeado) × precio (2 €).
    evaluation = build_evaluation(
        raw,
        actuals,
        ORIGINS,
        tau_by_category=dict.fromkeys(["FOODS", "HOBBIES"], 0.9),
        rounding_rule="nearest",
    )
    foods = evaluation.rows[
        (evaluation.rows["cat_id"] == "FOODS") & (evaluation.rows["backtest_window"] == "W2")
    ]
    row = rows[(rows["policy"] == "q0.9") & (rows["cat_id"] == "FOODS")].set_index(
        "backtest_window"
    )
    net = row.loc["W2", "shortage_value_eur"] - row.loc["W2", "excess_value_eur"]
    assert net == pytest.approx(float(((foods["sales"] - foods["order_cal"]) * 2.0).sum()))


def test_policy_sweep_requires_a_forecast_for_every_actual() -> None:
    raw, actuals, base, direct = _sweep_inputs()
    with pytest.raises(ValueError, match="sin previsión"):
        policy_sweep_rows(raw, actuals, ORIGINS, direct.iloc[1:], [0.75], "nearest", base)


def test_build_summary_sweep_shape_and_linearity_with_base_assumptions() -> None:
    raw, actuals, base, direct = _sweep_inputs()
    levels = [0.75, 0.9]
    rows = policy_sweep_rows(raw, actuals, ORIGINS, direct, levels, "nearest", base)
    sweep = build_policy_sweep(rows, levels, "nearest")

    assert sweep["levels"] == levels and sweep["rounding_rule"] == "nearest"
    assert set(sweep["assumptions"]) == {"FOODS", "HOUSEHOLD", "HOBBIES"}
    assert sweep["assumptions"]["FOODS"] == {
        "stockout_margin": 0.30,
        "overstock_rate": 0.10,
        "tau": 0.75,
    }
    first = sweep["rows"][0]
    assert set(first) == {
        "policy",
        "level",
        "cat_id",
        "backtest_window",
        "shortage_value_eur",
        "excess_value_eur",
        "n_rows",
    }
    assert first["policy"] == "mean" and first["level"] is None
    json.dumps(sweep, allow_nan=False)  # sin NaN

    # Linealidad: con los supuestos base, margen × faltante + tasa × sobrante = daily_cost.
    direct_rows = base.merge(direct, on=["backtest_window", "id", "date"])
    expected = daily_cost(direct_rows).groupby("backtest_window")["cost"].sum()
    for window in ("W1", "W2", "W3"):
        total = sum(
            coste.STOCKOUT_MARGIN[r["cat_id"]] * r["shortage_value_eur"]
            + coste.OVERSTOCK_RATE[r["cat_id"]] * r["excess_value_eur"]
            for r in sweep["rows"]
            if r["policy"] == "mean" and r["backtest_window"] == window
        )
        assert total == pytest.approx(float(expected[window]))
    assert order_quantiles()["HOBBIES"] == sweep["assumptions"]["HOBBIES"]["tau"]


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_barrido_versionado_reproduce_el_coste_del_directo_y_del_pedido() -> None:
    summary = json.loads((RESULTS_DIR / "resumen_backtesting.json").read_text(encoding="utf-8"))
    sweep = summary["order_policy_sweep"]
    assumptions = sweep["assumptions"]
    windows = summary["windows"]
    by_key = {(r["policy"], r["cat_id"], r["backtest_window"]): r for r in sweep["rows"]}

    def cost(policy_by_category: dict[str, str], window: str) -> float:
        total = 0.0
        for category, policy in policy_by_category.items():
            row = by_key[(policy, category, window)]
            total += (
                assumptions[category]["stockout_margin"] * row["shortage_value_eur"]
                + assumptions[category]["overstock_rate"] * row["excess_value_eur"]
            )
        return total

    direct = next(m for m in summary["models"] if m["model"] == "lightgbm_direct")
    mixture = {"FOODS": "q0.75", "HOUSEHOLD": "q0.921", "HOBBIES": "q0.93"}
    for window in windows:
        assert cost(dict.fromkeys(assumptions, "mean"), window) == pytest.approx(
            direct["cost_eur"][window], abs=1.0
        )
        assert cost(mixture, window) == pytest.approx(
            summary["order_policy"]["cost_eur"][window], abs=1.0
        )
    order = summary["order_policy"]
    assert order["stockout_eur_mean"] + order["overstock_eur_mean"] == pytest.approx(
        order["cost_eur"]["mean"], abs=1.0
    )
    assert direct["cost_eur"]["mean"] == pytest.approx(64649, abs=1.0)
    assert order["cost_eur"]["mean"] == pytest.approx(44797, abs=1.0)
