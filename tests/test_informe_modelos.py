"""Pruebas del informe de modelos con un mini caso calculado a mano.

Dos series (A y B), dos ventanas y dos semanas en W1:
- W1 (14 días): A vende 4 y B vende 2 cada día.
- W2 (7 días): igual, pero solo una semana.
- directo en W1: A predice 3 en semana 1 y 4 en semana 2; B siempre 1. En W2 acierta.
- media móvil en W1: A predice 5 en semana 1 y 3 en semana 2; B predice 1 y 3. En W2,
  predice 5 y 3.
Se añade un segundo LightGBM solo para que el informe completo tenga las dos importancias.
No se usa la base real ni el mlruns/ del repo.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demandcast.evaluation.informe_modelos import (
    bias_by_window,
    build_report,
    create_evaluated_view,
    main,
    mean_gain_share,
    mean_weekly_wape,
    series_win_rates,
    weekly_wape,
)

ORIGINS = {"W1": date(2020, 1, 31), "W2": date(2020, 3, 1)}
DIRECT = "lightgbm_direct"
MOVING = "moving_average_28"
LAG = "lightgbm_lag28"


def make_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predicciones, ventas reales, orígenes y métricas globales/de grupo."""
    actual_rows = []
    prediction_rows = []
    metric_rows = []
    for window, days in (("W1", 14), ("W2", 7)):
        for series_id, sales, category in (("A", 4, "FOODS"), ("B", 2, "HOBBIES")):
            for day in range(1, days + 1):
                current = pd.Timestamp(ORIGINS[window]) + pd.Timedelta(days=day)
                actual_rows.append(
                    {
                        "id": series_id,
                        "date": current,
                        "sales": sales,
                        "cat_id": category,
                        "dept_id": category,
                    }
                )
                if window == "W2":
                    direct = sales
                    moving = 5 if series_id == "A" else 3
                elif series_id == "A":
                    direct, moving = (3, 5) if day <= 7 else (4, 3)
                else:
                    direct, moving = (1, 1) if day <= 7 else (1, 3)
                for model, forecast in ((DIRECT, direct), (MOVING, moving), (LAG, sales)):
                    prediction_rows.append(
                        {
                            "model": model,
                            "backtest_window": window,
                            "id": series_id,
                            "date": current,
                            "forecast": float(forecast),
                            "is_fallback": False,
                        }
                    )
        # D4 a mano: directo 1/6 en W1 y 0 en W2; media móvil 1/3 en ambas.
        values = {
            DIRECT: 1 / 6 if window == "W1" else 0.0,
            MOVING: 1 / 3,
            LAG: 0.5 if window == "W1" else 0.6,
        }
        for model, wape in values.items():
            metric_rows += [
                {
                    "model": model,
                    "backtest_window": window,
                    "scope": "global",
                    "group": "all",
                    "n_obs": len(actual_rows),
                    "wape": wape,
                    "mae": 1.0,
                    "rmse": 2.0,
                },
                {
                    "model": model,
                    "backtest_window": window,
                    "scope": "global_without_fallback",
                    "group": "all",
                    "n_obs": len(actual_rows),
                    "wape": wape,
                    "mae": 1.0,
                    "rmse": 2.0,
                },
            ]
        for model in values:
            for category in ("FOODS", "HOBBIES"):
                for scope in ("cat_id", "dept_id", "demand_class"):
                    metric_rows.append(
                        {
                            "model": model,
                            "backtest_window": window,
                            "scope": scope,
                            "group": category,
                            "n_obs": 10,
                            "wape": 0.25,
                            "mae": 1.0,
                            "rmse": 2.0,
                        }
                    )
    origins = pd.DataFrame(
        [{"backtest_window": window, "origin": origin} for window, origin in ORIGINS.items()]
    )
    return (
        pd.DataFrame(prediction_rows),
        pd.DataFrame(actual_rows),
        origins,
        pd.DataFrame(metric_rows),
    )


def importance(feature_b: float) -> pd.DataFrame:
    """W1: a=60, b=30, c=10 (0,6/0,3/0,1); W2: a=10, b=0, c=90 (0,1/0/0,9)."""
    return pd.DataFrame(
        [
            ("W1", "a", 60.0),
            ("W1", "b", 30.0),
            ("W1", "c", 10.0),
            ("W2", "a", 10.0),
            ("W2", "b", feature_b),
            ("W2", "c", 90.0),
        ],
        columns=["backtest_window", "feature", "gain"],
    )


def make_connection() -> duckdb.DuckDBPyConnection:
    predictions, actuals, origins, metrics = make_sources()
    con = duckdb.connect()
    for name, frame in (
        ("predictions", predictions),
        ("actuals", actuals),
        ("window_origins", origins),
        ("metrics", metrics),
    ):
        con.register(name, frame)
    create_evaluated_view(con)
    return con


@pytest.fixture
def report() -> str:
    con = make_connection()
    return build_report(
        con,
        {DIRECT: importance(0.0), LAG: importance(0.0)},
        date(2026, 11, 20),
    )


def test_weekly_wape_by_hand() -> None:
    """W1 semana 1: errores A 7 + B 7 = 14, reales 42 → 1/3; semana 2: directo
    (0+7)/42 = 1/6 y media (7+7)/42 = 1/3. En W2, directo 0 y media 14/42 = 1/3.
    Medias de ventanas, directo: S1 (1/3 + 0)/2 = 1/6; S2 solo existe en W1 → 1/6.
    Media móvil: S1 (1/3 + 1/3)/2 = 1/3; S2 solo en W1 → 1/3."""
    weekly = weekly_wape(make_connection())
    means = mean_weekly_wape(weekly).set_index(["model", "week"])["wape"]

    assert means[DIRECT, 1] == pytest.approx(1 / 6)
    assert means[DIRECT, 2] == pytest.approx(1 / 6)
    assert means[MOVING, 1] == pytest.approx(1 / 3)
    assert means[MOVING, 2] == pytest.approx(1 / 3)
    assert means[LAG, 1] == 0


def test_a_day_without_actual_is_not_counted() -> None:
    """Se quita A del primer día: W1 semana 1 tiene 13 filas, no 14; su WAPE cambia de
    14/42 = 1/3 a 13/38 ≈ 0,3421. El día sin real no entra ni en el error ni en Σ real."""
    predictions, actuals, origins, _ = make_sources()
    con = duckdb.connect()
    con.register("predictions", predictions)
    con.register("actuals", actuals.iloc[1:].reset_index(drop=True))
    con.register("window_origins", origins)
    create_evaluated_view(con)

    weekly = weekly_wape(con)
    first = weekly[(weekly["model"] == DIRECT) & (weekly["week"] == 1)].iloc[0]

    assert first["n_obs"] == 13
    direct_w1 = weekly[(weekly["model"] == DIRECT) & (weekly["backtest_window"] == "W1")]
    assert direct_w1["n_obs"].sum() == 27
    assert first["wape"] == pytest.approx(13 / 38)


def test_bias_by_hand() -> None:
    """W1: directo Σŷ 49 + 14 = 63 / Σy 84 = 0,75; media Σŷ 56 + 28 = 84 / 84 = 1.
    W2: directo 42/42 = 1; media 56/42 = 1,333333. Medias: directo 0,875 y media 1,166667."""
    bias = bias_by_window(make_connection()).set_index(["model", "backtest_window"])["bias"]

    assert bias[DIRECT, "W1"] == pytest.approx(0.75)
    assert bias[MOVING, "W1"] == 1
    assert bias[DIRECT, "W2"] == 1
    assert bias[MOVING, "W2"] == pytest.approx(56 / 42)


def test_series_win_rates_by_hand() -> None:
    """W1: A gana (7 < 14), B empata (14 = 14, no gana) → 50 %. W2: ambas ganan → 100 %.
    Por categoría, FOODS 100 % en ambas y HOBBIES 0 % en W1 y 100 % en W2."""
    windows, categories = series_win_rates(make_connection())
    by_window = windows.set_index("backtest_window")
    by_category = categories.set_index(["backtest_window", "cat_id"])

    assert (by_window.loc["W1", "wins"], by_window.loc["W1", "series"]) == (1, 2)
    assert (by_window.loc["W2", "wins"], by_window.loc["W2", "series"]) == (2, 2)
    assert by_category.loc["W1", "FOODS"]["wins"] == 1
    assert by_category.loc["W1", "HOBBIES"]["wins"] == 0
    assert by_category.loc["W2", "HOBBIES"]["wins"] == 1


def test_gain_share_is_normalized_per_window_and_sorted() -> None:
    """Cuotas medias: c = (0,1 + 0,9)/2 = 0,5; a = (0,6 + 0,1)/2 = 0,35;
    b = (0,3 + 0)/2 = 0,15. Orden: c, a, b."""
    shares = mean_gain_share(importance(0.0))

    assert list(shares["feature"]) == ["c", "a", "b"]
    assert shares["share"].tolist() == pytest.approx([0.5, 0.35, 0.15])


def test_complete_report_sections_and_figures(report: str) -> None:
    """Todas las secciones en el orden del encargo, con formato español y las cifras a mano."""
    headings = [
        "## Tabla principal",
        "## Sin las series con fallback (D2)",
        "## Mejora frente a la media móvil 28",
        "## WAPE por semana del horizonte",
        "## Por categoría (`cat_id`)",
        "## Por departamento (`dept_id`)",
        "## Por clase de demanda ADI/CV² (`demand_class`)",
        "## Por serie: `lightgbm_direct` frente a `moving_average_28`",
        "## Sesgo de las previsiones",
        "## Importancia de las features (gain)",
        "## Limitaciones",
    ]
    positions = [report.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert "52 orígenes anteriores" in report
    assert "- Fecha de generación: 2026-11-20" in report
    assert "| lightgbm_direct | 0,167 | 0,000 | 0,083 |" in report
    assert "| lightgbm_direct | -0,167 | -0,333 | -0,250 | -75,000 % | 2/2 |" in report
    assert "| W1 | 1 de 2 | 50,000 % |" in report
    assert "| Media | n/d | 75,000 % |" in report
    assert "| HOBBIES | 50,000 % |" in report
    assert "| lightgbm_direct | 0,750 | 1,000 | 0,875 |" in report
    assert "| 1 | c | 50,000 % |" in report
    assert "0.167" not in report


def test_missing_predictions_returns_exit_code_1(tmp_path: Path) -> None:
    """Sin resultados guardados, código 1 y ningún informe escrito."""
    assert (
        main(
            tmp_path / "metrics.parquet",
            tmp_path / "missing.parquet",
            output_path=tmp_path / "out.md",
        )
        == 1
    )
    assert not (tmp_path / "out.md").exists()
