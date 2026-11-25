"""Pruebas de la explicación SHAP (5.3): función pura, informe y familias.

Se cubren los tests obligatorios del encargo:
- pred_contrib de un árbol con un solo corte, calculado a mano;
- aditividad en un Tweedie de juguete con categóricas (y ValueError al falsear raw_score);
- coincidencia del TreeSHAP nativo con `shap.TreeExplainer`;
- alineación de categorías con las del entrenamiento;
- `explain_from_artifacts` y el informe completo con artefactos de juguete.
"""

import inspect
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from demandcast.models.explicacion import (
    explain_from_artifacts,
    phi_column,
    phi_frame,
    shap_contributions,
)
from demandcast.models.inferencia import ForecastArtifacts, load_artifacts, predict_from_artifacts
from demandcast.models.lightgbm_direct import (
    CATEGORICAL_COLUMNS,
    DIRECT_FEATURE_COLUMNS,
    _feature_matrix,
)

N_FEATURES = len(DIRECT_FEATURE_COLUMNS)


# --- Juguete Tweedie con categóricas y señal real -----------------------------------------------

TOY_ITEMS = ["FOODS_1_001", "FOODS_2_001", "HOBBIES_1_001", "HOUSEHOLD_1_001"]
TOY_LEVEL = {"FOODS_1_001": 2.0, "FOODS_2_001": 1.0, "HOBBIES_1_001": 4.0, "HOUSEHOLD_1_001": 6.0}


def _toy_frame(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Frame sintético con las 26 features: solo `item_id` (categórica) lleva la señal del nivel;
    las numéricas son ruido, para que el árbol tenga que usar `item_id`."""
    item = rng.choice(TOY_ITEMS, size=n)
    return pd.DataFrame(
        {
            "item_id": item,
            "dept_id": [i.split("_")[0] + "_1" for i in item],
            "cat_id": [i.split("_")[0] for i in item],
            "event_name_1": rng.choice(["None", "EventA"], size=n, p=[0.85, 0.15]),
            "event_type_1": rng.choice(["None", "Cultural"], size=n, p=[0.85, 0.15]),
            "h": rng.integers(1, 29, size=n),
            "last_sales": rng.uniform(0, 10, size=n),
            "mean_7": rng.uniform(0, 10, size=n),
            "mean_28": rng.uniform(0, 10, size=n),
            "mean_56": rng.uniform(0, 10, size=n),
            "std_28": rng.uniform(0, 2, size=n),
            "zero_share_28": rng.uniform(0, 1, size=n),
            "days_since_last_sale": rng.integers(0, 10, size=n),
            "history_days": rng.integers(56, 1900, size=n),
            "same_wday_last": rng.uniform(0, 10, size=n),
            "same_wday_mean_4": rng.uniform(0, 10, size=n),
            "wday": rng.integers(1, 8, size=n),
            "month": rng.integers(1, 13, size=n),
            "day_of_month": rng.integers(1, 29, size=n),
            "week_of_year": rng.integers(1, 53, size=n),
            "snap_ca": rng.integers(0, 2, size=n),
            "is_event": rng.integers(0, 2, size=n),
            "sell_price": rng.uniform(1, 5, size=n),
            "price_change_pct": rng.uniform(-0.2, 0.2, size=n),
            "price_rel_max": rng.uniform(0.5, 1.0, size=n),
            "days_since_launch": rng.integers(0, 1000, size=n),
        }
    )


def _toy_tweedie() -> tuple[lgb.Booster, dict[str, pd.Index], pd.DataFrame]:
    """Booster Tweedie de juguete con categóricas y sus `categories` y `future_rows`."""
    rng = np.random.default_rng(7)
    train = _toy_frame(400, rng)
    for column in CATEGORICAL_COLUMNS:
        train[column] = train[column].astype("category")
    target = np.array([TOY_LEVEL[i] for i in train["item_id"]]) + rng.normal(
        0, 0.3, size=len(train)
    )
    booster = lgb.train(
        {
            "objective": "tweedie",
            "tweedie_variance_power": 1.1,
            "num_leaves": 15,
            "min_data_in_leaf": 5,
            "learning_rate": 0.1,
            "verbose": -1,
            "seed": 7,
        },
        lgb.Dataset(train, label=target, categorical_feature=list(CATEGORICAL_COLUMNS)),
        num_boost_round=60,
    )
    categories = {column: train[column].cat.categories for column in CATEGORICAL_COLUMNS}

    future = _toy_frame(4 * 28, rng)
    future_items = np.repeat(TOY_ITEMS, 28)
    future["item_id"] = future_items
    future["dept_id"] = [item.split("_")[0] + "_1" for item in future_items]
    future["cat_id"] = [item.split("_")[0] for item in future_items]
    future["id"] = [f"{item}_CA_1_evaluation" for item in future_items]
    future["date"] = np.tile(pd.date_range("2016-05-23", periods=28), 4)
    future["h"] = np.tile(np.arange(1, 29), 4)
    return booster, categories, future.reset_index(drop=True)


def _toy_artifacts() -> ForecastArtifacts:
    """`ForecastArtifacts` mínimo con el booster de juguete (sin cuantiles reales)."""
    booster, categories, future_rows = _toy_tweedie()
    return ForecastArtifacts(
        mean_booster=booster,
        quantile_boosters={},
        categories=categories,
        future_rows=future_rows,
        recent_history=pd.DataFrame(columns=["id", "date", "sales"]),
        metadata={"model_version": "test", "origin": "2016-05-22"},
        interval_offsets={},
        order_offsets={},
        tau_by_category={},
        rounding_rule="nearest",
    )


def _toy_forecast(artifacts: ForecastArtifacts) -> pd.DataFrame:
    """Media prevista de los artefactos de juguete, en el formato de `predict_from_artifacts`."""
    features, _ = _feature_matrix(artifacts.future_rows, artifacts.categories)
    mean = np.clip(artifacts.mean_booster.predict(features), 0.0, None)
    return pd.DataFrame({"id": artifacts.future_rows["id"].to_numpy(), "mean": mean})


# --- Árbol de un solo corte (a mano) ------------------------------------------------------------


def test_pred_contrib_single_split_tree_by_hand() -> None:
    """Un árbol con un corte en `x`: φ de `z` (irrelevante) = 0, φ de `x` = hoja − base, y la base
    es la media de las hojas ponderada por su nº de filas de entrenamiento (0,5)."""
    x = [0.0] * 4 + [1.0] * 4
    z = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    y = [0.0] * 4 + [1.0] * 4
    booster = lgb.train(
        {
            "objective": "regression",
            "num_leaves": 2,
            "min_data_in_leaf": 1,
            "learning_rate": 1.0,
            "boost_from_average": False,
            "verbose": -1,
            "seed": 1,
            "deterministic": True,
        },
        lgb.Dataset(pd.DataFrame({"x": x, "z": z}), label=y),
        num_boost_round=1,
    )
    contrib = booster.predict(pd.DataFrame({"x": x, "z": z}), pred_contrib=True)

    assert contrib.shape == (8, 3)  # x, z, base
    np.testing.assert_allclose(contrib[:, 2], 0.5)  # base = (4·0 + 4·1)/8
    np.testing.assert_allclose(contrib[:, 1], 0.0)  # z irrelevante
    np.testing.assert_allclose(contrib[:4, 0], -0.5)  # x = 0 -> hoja 0 − base
    np.testing.assert_allclose(contrib[4:, 0], 0.5)  # x = 1 -> hoja 1 − base


# --- Aditividad y coincidencia con shap ----------------------------------------------------------


def test_additivity_tweedie_and_exp_raw_equals_predict() -> None:
    """En el Tweedie de juguete: base + Σφ = raw_score y exp(raw_score) = predict (exacto)."""
    booster, categories, rows = _toy_tweedie()
    contrib = shap_contributions(booster, rows, categories)
    phi = phi_frame(contrib).to_numpy()
    base = contrib["base_value"].to_numpy()
    raw = contrib["raw_score"].to_numpy()

    np.testing.assert_allclose(base + phi.sum(axis=1), raw, atol=1e-6)
    features, _ = _feature_matrix(rows, categories)
    np.testing.assert_allclose(np.exp(raw), booster.predict(features), atol=1e-9)


def test_additivity_raises_when_raw_score_is_falsified(monkeypatch: pytest.MonkeyPatch) -> None:
    """Si se falsea `raw_score` (ya no es base + Σφ), `shap_contributions` lanza ValueError."""
    booster, categories, rows = _toy_tweedie()
    original = booster.predict

    def fake_predict(data, pred_contrib=False, raw_score=False, **kwargs):
        result = original(data, pred_contrib=pred_contrib, raw_score=raw_score, **kwargs)
        return result + 100.0 if raw_score else result

    monkeypatch.setattr(booster, "predict", fake_predict)
    with pytest.raises(ValueError, match="aditividad"):
        shap_contributions(booster, rows, categories)


def test_native_equals_shap_tree_explainer() -> None:
    """El pred_contrib nativo coincide con `shap.TreeExplainer` (atol 1e-9)."""
    shap = pytest.importorskip("shap")
    booster, categories, rows = _toy_tweedie()
    features, _ = _feature_matrix(rows, categories)
    shap_values = shap.TreeExplainer(booster).shap_values(features)

    contrib = shap_contributions(booster, rows, categories)
    np.testing.assert_allclose(shap_values, phi_frame(contrib).to_numpy(), atol=1e-9)


# --- Categorías alineadas con el entrenamiento ---------------------------------------------------


def test_phi_is_independent_of_the_requested_rows() -> None:
    """Los φ de una serie son iguales calculándolos solo con sus filas o con todas las series."""
    booster, categories, rows = _toy_tweedie()
    series_id = rows["id"].iloc[0]
    series_rows = rows[rows["id"] == series_id]

    all_contrib = shap_contributions(booster, rows, categories)
    single_contrib = shap_contributions(booster, series_rows, categories)

    np.testing.assert_allclose(
        phi_frame(single_contrib).to_numpy(),
        phi_frame(all_contrib[all_contrib["id"] == series_id]).to_numpy(),
        atol=1e-9,
    )


def test_phi_changes_if_categories_come_from_the_requested_rows() -> None:
    """Mutación: alinear con las categorías de las filas pedidas (no las del entrenamiento) cambia
    el código de las categóricas, lo que falsearía los φ si no se pasaran las de entrenamiento."""
    booster, categories, rows = _toy_tweedie()
    series_id = rows.loc[rows["cat_id"] == "HOUSEHOLD", "id"].iloc[0]
    series_rows = rows[rows["id"] == series_id]

    aligned, _ = _feature_matrix(series_rows, categories)
    subset = {
        column: pd.Index(series_rows[column].dropna().unique()) for column in CATEGORICAL_COLUMNS
    }
    unaligned, _ = _feature_matrix(series_rows, subset)

    # El código alineado es la posición en las categorías de entrenamiento (no 0 del subconjunto).
    for column in ("item_id", "dept_id", "cat_id"):
        value = series_rows[column].iloc[0]
        expected = [list(categories[column]).index(value)]
        assert aligned[column].cat.codes.unique().tolist() == expected
        assert unaligned[column].cat.codes.unique().tolist() == [0]


# --- explain_from_artifacts ----------------------------------------------------------------------


def test_explain_from_artifacts_shape_and_values() -> None:
    """Forma de `daily` y `summary`, orden, `factor = exp(mean_shap)` y `mean_forecast`."""
    artifacts = _toy_artifacts()
    series_id = artifacts.future_rows["id"].iloc[0]
    explanation = explain_from_artifacts(artifacts, series_id)

    assert explanation.series_id == series_id
    assert explanation.daily.shape == (28, 4 + N_FEATURES + 1)  # id, date, h, base + φ + raw
    assert explanation.summary.shape == (N_FEATURES, 5)
    assert list(explanation.summary.columns) == [
        "feature",
        "value",
        "mean_shap",
        "factor",
        "mean_abs_shap",
    ]
    assert explanation.summary["mean_abs_shap"].is_monotonic_decreasing
    np.testing.assert_allclose(
        explanation.summary["factor"], np.exp(explanation.summary["mean_shap"]), rtol=1e-12
    )

    features, _ = _feature_matrix(
        artifacts.future_rows[artifacts.future_rows["id"] == series_id], artifacts.categories
    )
    expected = float(np.clip(artifacts.mean_booster.predict(features), 0.0, None).sum())
    assert explanation.mean_forecast == pytest.approx(expected, abs=1e-9)

    with pytest.raises(ValueError, match="desconocida"):
        explain_from_artifacts(artifacts, "NO_EXISTE")


def test_explain_from_artifacts_on_real_mini_artifacts(artifacts_dir: Path) -> None:
    """Sobre los artefactos del mini-dataset: `daily` (28, 31), `summary` (26, 5) y Σ mean."""
    artifacts = load_artifacts(artifacts_dir)
    series_id = artifacts.future_rows["id"].iloc[0]
    explanation = explain_from_artifacts(artifacts, series_id)

    assert explanation.daily.shape == (28, 31)
    assert explanation.summary.shape == (26, 5)
    forecast = predict_from_artifacts(artifacts, ids=[series_id])
    assert explanation.mean_forecast == pytest.approx(forecast["mean"].sum(), abs=1e-9)


# --- Sin shap ni duckdb en el módulo puro --------------------------------------------------------


def test_explicacion_module_does_not_import_shap_nor_duckdb() -> None:
    """`explicacion.py` (la función pura de la API) no importa `shap` ni `duckdb`."""
    import demandcast.models.explicacion as module

    source = inspect.getsource(module)
    for fragment in ("import shap", "from shap", "import duckdb", "from duckdb"):
        assert fragment not in source


# --- Familias -----------------------------------------------------------------------------------


def test_families_cover_all_features_exactly_once() -> None:
    """Las familias cubren las 26 features sin repetir ninguna."""
    pytest.importorskip("matplotlib")
    from demandcast.evaluation.informe_shap import FEATURE_FAMILIES

    flat = [feature for features in FEATURE_FAMILIES.values() for feature in features]
    assert sorted(flat) == sorted(DIRECT_FEATURE_COLUMNS)
    assert len(flat) == len(set(flat)) == N_FEATURES


# --- Informe ------------------------------------------------------------------------------------


def test_pick_example_ids_foods_and_hobbies() -> None:
    """Cada ejemplo es el id con mayor Σ mean de su categoría."""
    pytest.importorskip("matplotlib")
    from demandcast.evaluation.informe_shap import pick_example_ids

    forecast = pd.DataFrame({"id": ["f1", "f2", "h1", "h2"], "mean": [10.0, 20.0, 5.0, 8.0]})
    id_cat = pd.DataFrame(
        {"id": ["f1", "f2", "h1", "h2"], "cat_id": ["FOODS", "FOODS", "HOBBIES", "HOBBIES"]}
    )
    assert pick_example_ids(forecast, id_cat, ("FOODS", "HOBBIES")) == {
        "FOODS": "f2",
        "HOBBIES": "h2",
    }


def test_daily_columns_have_no_duplicates_and_phi_prefix() -> None:
    """`daily` no repite columnas y lleva exactamente `phi_<f>` para cada feature (corrección 1)."""
    artifacts = _toy_artifacts()
    explanation = explain_from_artifacts(artifacts, artifacts.future_rows["id"].iloc[0])
    columns = list(explanation.daily.columns)

    assert len(columns) == len(set(columns))
    for key in ("id", "date", "h", "base_value", "raw_score"):
        assert key in columns
    for feature in DIRECT_FEATURE_COLUMNS:
        assert phi_column(feature) in columns


def test_global_and_family_shares_sum_to_100() -> None:
    """Los % de la importancia global y de las familias suman 100, con las funciones del informe."""
    pytest.importorskip("matplotlib")
    from demandcast.evaluation.informe_shap import _family_shares, _global_shares

    artifacts = _toy_artifacts()
    contrib = shap_contributions(
        artifacts.mean_booster, artifacts.future_rows, artifacts.categories
    )
    mean_abs = phi_frame(contrib).abs().mean()
    assert float(mean_abs.sum()) > 0  # el modelo de juguete sí tiene señal (protege el test)

    assert float(_global_shares(mean_abs).sum()) == pytest.approx(1.0, rel=1e-12)
    assert float(_family_shares(mean_abs).sum()) == pytest.approx(1.0, rel=1e-12)


def test_report_with_toy_artifacts(tmp_path: Path) -> None:
    """El informe escribe el `.md` con las 8 secciones y los 5 PNG en `tmp_path` (no en docs/)."""
    pytest.importorskip("matplotlib")
    from demandcast.evaluation.informe_shap import build_plots, build_report, pick_example_ids

    artifacts = _toy_artifacts()
    contrib = shap_contributions(
        artifacts.mean_booster, artifacts.future_rows, artifacts.categories
    )
    forecast = _toy_forecast(artifacts)
    id_cat = artifacts.future_rows[["id", "cat_id"]].drop_duplicates()
    examples = pick_example_ids(forecast, id_cat, ("FOODS", "HOBBIES"))

    output = tmp_path / "shap.md"
    plots_dir = tmp_path / "shap"
    build_plots(artifacts, contrib, examples, plots_dir)
    report = build_report(artifacts, contrib, forecast, examples, date(2026, 11, 24))
    output.write_text(report, encoding="utf-8")

    for heading in (
        "## Cómo leerlo",
        "## Comprobaciones",
        "## Importancia global",
        "## Por familia de features",
        "## Por categoría",
        "## Dependencia de las 3 features numéricas principales",
        "## `item_id` (¿memorización?)",
        "## Dos ejemplos por producto",
    ):
        assert heading in report

    pngs = sorted(path.name for path in plots_dir.glob("*.png"))
    assert pngs.count("resumen.png") == 1
    assert sum(name.startswith("dependencia_") for name in pngs) == 3
    assert sum(name.startswith("ejemplo_") for name in pngs) == 1
    assert len(pngs) == 5

    # Los dos ejemplos (FOODS y HOBBIES) son los ids con mayor Σ mean de su categoría.
    assert f"`{examples['FOODS']}`" in report
    assert f"`{examples['HOBBIES']}`" in report


def test_report_missing_artifacts_returns_exit_code_1(tmp_path: Path) -> None:
    """Sin artefactos: código 1 y ningún informe escrito."""
    pytest.importorskip("matplotlib")
    from demandcast.evaluation.informe_shap import main

    code = main(
        ["--artifacts-dir", str(tmp_path / "no_existe")],
        output_path=tmp_path / "out.md",
        plots_dir=tmp_path / "shap",
    )
    assert code == 1
    assert not (tmp_path / "out.md").exists()
