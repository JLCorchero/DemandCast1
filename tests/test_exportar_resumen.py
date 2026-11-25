"""Pruebas del exportador del resumen del backtesting a JSON (5.5).

Cifras de juguete calculadas a mano para `build_summary`, el esquema de bootstrap de
`_bootstrap_rows` y, con la base real, el JSON versionado.
"""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from demandcast.evaluation.bootstrap import Differences
from demandcast.evaluation.exportar_resumen import _bootstrap_rows, build_summary, main
from demandcast.evaluation.informe_bootstrap import SAVING, WAPE, Pair, PairResult
from demandcast.evaluation.informe_comun import RESULTS_DIR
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
    return pd.DataFrame({"backtest_window": WINDOWS, "cost": values})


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
