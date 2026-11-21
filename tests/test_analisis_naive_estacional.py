"""Pruebas sintéticas del análisis por serie del naive estacional (tarea 4.1)."""

from datetime import date, timedelta

import duckdb
import pandas as pd
import pytest

from demandcast.evaluation.analisis_naive_estacional import (
    NAIVE_MODEL,
    RIVALS,
    TIE_TOLERANCE,
    all_series_comparisons,
    build_report,
    create_series_profile,
    main,
    quintile_summary,
    series_comparison,
    wape_by_window,
    zero_diagnostic,
)
from demandcast.evaluation.informe_modelos import create_evaluated_view
from demandcast.features.cargar_duckdb import PROJECT_ROOT

ORIGINS = {"W1": date(2020, 1, 31), "W2": date(2020, 3, 1)}


def _profile_sources() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dos semanas × cuatro del patrón semanal puro, más una constante y un recién lanzado."""
    start = date(2019, 1, 1)
    rows = []
    for day in range(56):
        rows.append(
            {
                "id": "PATTERN",
                "cat_id": "FOODS",
                "dept_id": "FOODS_1",
                "date": start + timedelta(days=day),
                "sales": day % 7 + 1,
                "wday": day % 7 + 1,
                "store_closed": False,
            }
        )
        rows.append(
            {
                "id": "CONSTANT",
                "cat_id": "HOUSEHOLD",
                "dept_id": "HOUSEHOLD_1",
                "date": start + timedelta(days=day),
                "sales": 3,
                "wday": day % 7 + 1,
                "store_closed": False,
            }
        )
        # NOISY: semanas alternas con una venta el lunes o el domingo. Weekday means 0,5 en dos
        # días y 0 en cinco; media 1/7. SSB = 20/7, SST = 48/7, SSW = 4, n = 56, k = 7:
        # η² = 20/48 = 0,4167 y ε² = (20/7 − 6 · 4/49) / (48/7) = 116/336 = 0,3452.
        week, weekday = divmod(day, 7)
        noisy_sale = (week % 2 == 0 and weekday == 0) or (week % 2 == 1 and weekday == 6)
        rows.append(
            {
                "id": "NOISY",
                "cat_id": "HOBBIES",
                "dept_id": "HOBBIES_1",
                "date": start + timedelta(days=day),
                "sales": int(noisy_sale),
                "wday": weekday + 1,
                "store_closed": False,
            }
        )
    # Día cerrado con 10.000 ventas: si contase, elevaría mean_sales y rompería la fuerza semanal.
    rows.append(
        {
            "id": "PATTERN",
            "cat_id": "FOODS",
            "dept_id": "FOODS_1",
            "date": start + timedelta(days=56),
            "sales": 10_000,
            "wday": 1,
            "store_closed": True,
        }
    )
    actuals = pd.DataFrame(
        [
            ("PATTERN", "FOODS", "FOODS_1"),
            ("CONSTANT", "HOUSEHOLD", "HOUSEHOLD_1"),
            ("NO_EDA", "HOBBIES", "HOBBIES_1"),
            ("NOISY", "HOBBIES", "HOBBIES_1"),
        ],
        columns=["id", "cat_id", "dept_id"],
    )
    return pd.DataFrame(rows), actuals


def _profile_connection() -> duckdb.DuckDBPyConnection:
    sales_eda, actuals = _profile_sources()
    con = duckdb.connect()
    con.register("sales_eda", sales_eda)
    con.register("actuals", actuals)
    return con


def test_profile_figures_by_hand_and_null_catalog_series() -> None:
    """Patrón puro: mean=4, zero=0, η²=1, trend=1; constante: η² NULL; tardía: todo NULL."""
    profile = create_series_profile(
        _profile_connection(),
        PROJECT_ROOT / "sql" / "22_perfil_series.sql",
        PROJECT_ROOT / "sql" / "20_clase_por_serie.sql",
    ).set_index("id")

    assert profile.loc["PATTERN", "mean_sales"] == pytest.approx(4.0)
    assert profile.loc["PATTERN", "zero_share"] == 0
    assert profile.loc["PATTERN", "weekly_strength"] == pytest.approx(1.0)
    assert profile.loc["PATTERN", "trend_ratio"] == pytest.approx(1.0)
    assert profile.loc["PATTERN", "history_days"] == 56
    assert pd.isna(profile.loc["CONSTANT", "weekly_strength"])
    assert profile.loc["CONSTANT", "mean_sales"] == pytest.approx(3.0)
    assert pd.isna(profile.loc["CONSTANT", "zero_share"]) is False
    assert profile.loc["NO_EDA", ["mean_sales", "zero_share", "weekly_strength"]].isna().all()
    assert pd.isna(profile.loc["NO_EDA", "demand_class"])
    # ε² corrige el sesgo de η² (que daría 20/48).
    assert profile.loc["NOISY", "weekly_strength"] == pytest.approx(116 / 336)
    assert profile.loc["NOISY", "mean_sales"] == pytest.approx(1 / 7)
    assert profile.loc["NOISY", "zero_share"] == pytest.approx(48 / 56)


def test_profile_only_uses_sales_eda_not_future_catalog_values() -> None:
    """Cambiar ventas posteriores en el catálogo `actuals` no puede alterar ninguna feature."""
    first = create_series_profile(_profile_connection()).sort_values("id").reset_index(drop=True)
    sales_eda, actuals = _profile_sources()
    # Simula una actualización posterior a EDA dentro de la fuente diaria usada solo para catálogo.
    actuals = pd.concat(
        [actuals.assign(date=date(2020, 1, 1), sales=999_999)] * 2, ignore_index=True
    )
    con = duckdb.connect()
    con.register("sales_eda", sales_eda)
    con.register("sales_daily", actuals)
    con.execute("CREATE VIEW actuals AS SELECT id, cat_id, dept_id FROM sales_daily")
    second = create_series_profile(con).sort_values("id").reset_index(drop=True)

    pd.testing.assert_frame_equal(first, second)


def _comparison_sources() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Cuatro series, dos ventanas: una gana, una empata, una pierde y un día sin real."""
    actual_rows = []
    prediction_rows = []
    forecasts = {
        ("A", NAIVE_MODEL): 9,
        ("A", "moving_average_28"): 5,
        ("A", "lightgbm_direct"): 8,
        ("B", NAIVE_MODEL): 0,
        ("B", "moving_average_28"): 0,
        ("B", "lightgbm_direct"): 1,
        ("C", NAIVE_MODEL): 8,
        ("C", "moving_average_28"): 9,
        ("C", "lightgbm_direct"): 7,
        ("D", NAIVE_MODEL): 10,
        ("D", "moving_average_28"): 9,
        ("D", "lightgbm_direct"): 10,
    }
    for window in ("W1", "W2"):
        current = ORIGINS[window] + timedelta(days=1)
        for series_id, category in (
            ("A", "FOODS"),
            ("B", "FOODS"),
            ("C", "HOUSEHOLD"),
            ("D", "HOBBIES"),
        ):
            if not (series_id == "D" and window == "W2"):
                actual_rows.append(
                    {
                        "id": series_id,
                        "date": current,
                        "sales": 0 if series_id == "B" else 10,
                        "cat_id": category,
                        "dept_id": f"{category}_1",
                    }
                )
            for model in (NAIVE_MODEL, *RIVALS):
                prediction_rows.append(
                    {
                        "model": model,
                        "backtest_window": window,
                        "id": series_id,
                        "date": current,
                        "forecast": forecasts[(series_id, model)],
                    }
                )
    origins = pd.DataFrame(
        [{"backtest_window": window, "origin": origin} for window, origin in ORIGINS.items()]
    )
    return pd.DataFrame(prediction_rows), pd.DataFrame(actual_rows), origins


def _comparison_connection() -> duckdb.DuckDBPyConnection:
    predictions, actuals, origins = _comparison_sources()
    con = duckdb.connect()
    con.register("predictions", predictions)
    con.register("actuals", actuals)
    con.register("window_origins", origins)
    create_evaluated_view(con)
    return con


def test_wins_ties_losses_relative_gain_windows_and_error_share_by_hand() -> None:
    """MA: A y D ganan, B empata, C pierde; cuota de errores ganadores = 11/13."""
    comparison = all_series_comparisons(_comparison_connection())
    moving = series_comparison(_comparison_connection(), "moving_average_28").set_index("id")
    direct = comparison[comparison["rival"].eq("lightgbm_direct")].set_index("id")

    assert (moving.loc["A", "naive_error"], moving.loc["A", "rival_error"]) == (2, 10)
    assert moving.loc["A", "outcome"] == "gana"
    assert moving.loc["A", "relative_gain"] == pytest.approx(0.8)
    assert moving.loc["A", "windows_won"] == 2
    assert moving.loc["B", "outcome"] == "empate"
    assert pd.isna(moving.loc["B", "relative_gain"])
    assert moving.loc["C", "outcome"] == "pierde"
    assert moving.loc["D", "n_windows"] == 1
    assert direct.loc["B", "outcome"] == "gana"
    assert direct.loc["C", "outcome"] == "gana"

    winners = moving[moving["outcome"].eq("gana")]["rival_error"].sum()
    assert winners / moving["rival_error"].sum() == pytest.approx(11 / 13)


def test_float_rounding_differences_count_as_ties() -> None:
    """0,1 + 0,2 = 0,30000000000000004 en coma flotante: frente a 0,3 debe ser empate."""
    evaluated = pd.DataFrame(
        {
            "backtest_window": "W1",
            "id": "X",
            "cat_id": "FOODS",
            "dept_id": "FOODS_1",
            "model": [NAIVE_MODEL, NAIVE_MODEL, "moving_average_28", "moving_average_28"],
            "date": [date(2020, 2, 1), date(2020, 2, 2)] * 2,
            "sales": 0.0,
            "forecast": [0.1, 0.2, 0.3, 0.0],
        }
    )
    con = duckdb.connect()
    con.register("evaluated", evaluated)
    result = series_comparison(con, "moving_average_28").iloc[0]
    assert result["naive_error"] != result["rival_error"]  # el caso sí tiene ruido de redondeo
    assert abs(result["naive_error"] - result["rival_error"]) < TIE_TOLERANCE
    assert result["outcome"] == "empate"
    assert result["windows_won"] == 0


def test_zero_diagnostic_and_saved_error_by_hand() -> None:
    """Errores Σ|e| (naive, MA, LGBM, cero): A 2/10/4/20, B 0/0/2/0, C 4/2/6/20, D 0/1/0/10."""
    comparison = all_series_comparisons(_comparison_connection())
    moving = comparison[comparison["rival"].eq("moving_average_28")].set_index("id")
    assert moving["zero_error"].to_dict() == {"A": 20, "B": 0, "C": 20, "D": 10}
    assert moving["naive_zero_share"].to_dict() == {"A": 0, "B": 1, "C": 0, "D": 0}

    diagnostic = zero_diagnostic(comparison).set_index(["rival", "outcome"])
    # Frente a MA ganan A y D: el 0 no bate a MA (20 > 10, 10 > 1) ni iguala al naive.
    assert diagnostic.loc[("moving_average_28", "gana"), "zero_beats_rival"] == 0
    assert diagnostic.loc[("moving_average_28", "gana"), "zero_not_worse_than_naive"] == 0
    # Frente a LGBM ganan A, B y C (D empata): el 0 bate a LGBM e iguala al naive solo en B.
    assert diagnostic.loc[("lightgbm_direct", "gana"), "n_series"] == 3
    assert diagnostic.loc[("lightgbm_direct", "gana"), "zero_beats_rival"] == pytest.approx(1 / 3)
    assert diagnostic.loc[("lightgbm_direct", "gana"), "zero_not_worse_than_naive"] == (
        pytest.approx(1 / 3)
    )
    assert diagnostic.loc[("lightgbm_direct", "gana"), "median_naive_zero_share"] == 0
    assert diagnostic.loc[("lightgbm_direct", "gana"), "mostly_zero"] == pytest.approx(1 / 3)
    assert ("lightgbm_direct", "empate") not in diagnostic.index


def test_wape_recalculation_joins_only_days_with_actual() -> None:
    """W1 y W2 del seasonal: (errores 1+0+2+0) / ventas 30 = 0,1 en cada ventana evaluada."""
    values = wape_by_window(_comparison_connection()).set_index(["model", "backtest_window"])
    assert values.loc[(NAIVE_MODEL, "W1"), "wape"] == pytest.approx(0.1)
    # W2 tiene solo A, B y C: error 1 + 0 + 2 sobre 20 reales.
    assert values.loc[(NAIVE_MODEL, "W2"), "wape"] == pytest.approx(0.15)
    assert values.loc[("moving_average_28", "W1"), "wape"] == pytest.approx(7 / 30)


def test_quintiles_have_correct_limits_assignment_and_null_row() -> None:
    """Cinco series tienen Q1-Q5 y la sexta sin perfil queda separada."""
    ids = [f"S{index}" for index in range(6)]
    comparison = pd.DataFrame(
        [
            {
                "id": series_id,
                "cat_id": "FOODS",
                "dept_id": "FOODS_1",
                "rival": rival,
                "outcome": "gana" if index < 2 else "pierde",
            }
            for rival in RIVALS
            for index, series_id in enumerate(ids)
        ]
    )
    profile = pd.DataFrame(
        {
            "id": ids,
            "cat_id": "FOODS",
            "dept_id": "FOODS_1",
            "mean_sales": [1.0, 2.0, 3.0, 4.0, 5.0, float("nan")],
            "zero_share": 0.0,
            "weekly_strength": 0.2,
            "trend_ratio": 1.0,
            "demand_class": "smooth",
        }
    )
    result = quintile_summary(comparison, profile, "mean_sales")
    moving = result[result["rival"].eq("moving_average_28")].set_index("quintile")

    assert [moving.loc[f"Q{index}", "low"] for index in range(1, 6)] == list(range(1, 6))
    assert moving.loc["Sin perfil", "n_series"] == 1
    assert moving.loc["Q1", "wins"] == 1
    assert moving.loc["Q2", "wins"] == 1
    assert moving.loc["Q5", "losses"] == 1


def _synthetic_profile() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "id": series_id,
                "cat_id": category,
                "dept_id": f"{category}_1",
                "demand_class": "smooth" if index < 2 else "intermittent",
                "mean_sales": float(index) if series_id != "D" else float("nan"),
                "zero_share": float(index) / 10,
                "weekly_strength": 0.1 + index / 100,
                "trend_ratio": 1.0 + index / 10,
                "history_days": 100,
            }
            for index, (series_id, category) in enumerate(
                (("A", "FOODS"), ("B", "FOODS"), ("C", "HOUSEHOLD"), ("D", "HOBBIES"))
            )
        ]
    )


def test_complete_report_sections_order_hand_figures_and_spanish_decimal() -> None:
    report = build_report(
        _comparison_connection(), _synthetic_profile(), generated_on=date(2026, 11, 21)
    )
    headings = [
        "## Recuento",
        "## Por grupo",
        "## Por perfil",
        "## El efecto de los ceros",
        "## Ganadoras frente a perdedoras",
        "## Top 15 por error absoluto ahorrado",
        "## Conclusiones",
    ]
    assert [report.index(heading) for heading in headings] == sorted(
        report.index(heading) for heading in headings
    )
    # Ahorro frente a MA en las ganadoras: (10 − 2) + (1 − 0) = 9 de 13 → 69,2 %.
    assert "| moving_average_28 | 2 | 1 | 1 | 66,7 % | 0 | 84,6 % | 69,2 % |" in report
    # Top 15: errores con un decimal (A: naive 2, MA 10, LGBM 4, ahorro 8).
    assert "| 2,0 | 10,0 | 4,0 | 8,0 |" in report
    assert "Fecha de generación: 2026-11-21" in report
    assert "0.800" not in report
    assert report == build_report(
        _comparison_connection(), _synthetic_profile(), generated_on=date(2026, 11, 21)
    )


def test_main_returns_one_when_a_source_is_missing(tmp_path) -> None:
    output = tmp_path / "report.md"
    assert main(tmp_path / "missing.parquet", tmp_path / "missing.duckdb", output) == 1
    assert not output.exists()
