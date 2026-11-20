"""Pruebas del runner de backtesting con el mini-dataset y de sql/20 con clases a mano."""

import sys

import duckdb
import numpy as np
import pandas as pd
import pytest
from mini_dataset import write_mini_dataset

from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, split_window
from demandcast.evaluation.ejecutar_backtesting import (
    MEAN_WINDOW,
    METRIC_COLUMNS,
    PREDICTION_COLUMNS,
    load_demand_classes,
    main,
    merge_results,
    run_backtest,
    save_results,
    summarize,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, DEFAULT_SQL_DIR, run_pipeline
from demandcast.models.baselines import BASELINES, SeasonalNaive7
from demandcast.models.lightgbm_model import TrainingSummary

LATE_ID = "FOODS_2_001_CA_1_evaluation"
QUERY_16 = (DEFAULT_SQL_DIR / "16_clasificacion_adi_cv2.sql").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ejecutado sobre el mini-dataset."""
    connection = duckdb.connect()
    run_pipeline(connection, write_mini_dataset(tmp_path_factory.mktemp("mini_runner")))
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def results(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions, metrics) del runner sobre el mini-dataset, calculados una vez."""
    return run_backtest(con)[:2]


# --- sql/20 ------------------------------------------------------------------------------------


def hand_made_eda() -> duckdb.DuckDBPyConnection:
    """sales_eda mínima con una serie de cada clase, calculable a mano.

    Umbrales: ADI 1,32 y CV² 0,49. 10 días cada una:
    - S: ventas 2 todos los días -> ADI 1, CV² 0 -> smooth.
    - I: 2 en 5 días y 0 en el resto -> ADI 2, CV² 0 -> intermittent.
    - E: 1 y 9 alternados (10 días) -> ADI 1, media 5, std 4, CV² 0,64 -> erratic.
    - L: 1 y 9 en 5 días y 0 en el resto -> ADI 2, CV² 0,64 -> lumpy.
    - N: sin ventas -> no_sales.
    """
    patterns = {
        "S": ("FOODS", [2] * 10),
        "I": ("FOODS", [2, 0] * 5),
        "E": ("HOUSEHOLD", [1, 9] * 5),
        "L": ("HOUSEHOLD", [1, 0, 9, 0, 1, 0, 9, 0, 1, 0]),
        "N": ("HOBBIES", [0] * 10),
    }
    connection = duckdb.connect()
    connection.execute("CREATE TABLE sales_eda (id VARCHAR, cat_id VARCHAR, sales INTEGER)")
    for series_id, (cat_id, values) in patterns.items():
        connection.executemany(
            "INSERT INTO sales_eda VALUES (?, ?, ?)", [(series_id, cat_id, v) for v in values]
        )
    return connection


def test_sql_20_classifies_each_series_by_hand() -> None:
    with hand_made_eda() as connection:
        classes = load_demand_classes(connection)
    assert classes.to_dict() == {
        "S": "smooth",
        "I": "intermittent",
        "E": "erratic",
        "L": "lumpy",
        "N": "no_sales",
    }


def test_sql_20_matches_the_aggregate_of_sql_16() -> None:
    with hand_made_eda() as connection:
        per_series = connection.sql((DEFAULT_SQL_DIR / "20_clase_por_serie.sql").read_text()).df()
        reference = connection.sql(QUERY_16).df()
    assert_same_counts(per_series, reference)


def assert_same_counts(per_series: pd.DataFrame, reference: pd.DataFrame) -> None:
    counts = per_series.groupby(["cat_id", "demand_class"]).size().rename("n_series")
    expected = reference.set_index(["cat_id", "demand_class"])["n_series"]
    pd.testing.assert_series_equal(counts, expected, check_dtype=False)


def test_sql_20_on_the_mini_dataset_has_no_late_series(con: duckdb.DuckDBPyConnection) -> None:
    classes = load_demand_classes(con)
    assert LATE_ID not in classes.index  # Lanzada tras el corte: sin clase.
    assert set(classes) == {"smooth"}


# --- Integración con el mini-dataset -----------------------------------------------------------


def test_run_backtest_covers_every_model_and_window(
    results: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    predictions, metrics = results
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert list(metrics.columns) == METRIC_COLUMNS
    models = {model.name for model in BASELINES}
    assert set(predictions["model"]) == models
    assert set(metrics["model"]) == models
    assert sorted(set(metrics["backtest_window"])) == ["W1", "W2", "W3", "W4"]
    global_rows = metrics[metrics["scope"] == "global"]
    assert len(global_rows) == 12
    assert set(global_rows["group"]) == {"all"}


def test_n_obs_adds_up_to_the_actuals_of_each_window(
    con: duckdb.DuckDBPyConnection, results: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    _, metrics = results
    for window in BACKTEST_WINDOWS:
        _, actuals = split_window(con, window)
        in_window = metrics[metrics["backtest_window"] == window.name]
        for scope in ("global", "cat_id", "dept_id", "demand_class"):
            per_model = in_window[in_window["scope"] == scope].groupby("model")["n_obs"].sum()
            assert (per_model == len(actuals)).all(), (window.name, scope)


def test_demand_class_scope_includes_sin_clase_for_the_late_series(
    results: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, metrics = results
    by_class = metrics[(metrics["scope"] == "demand_class") & (metrics["model"] == "naive")]
    w1 = by_class[by_class["backtest_window"] == "W1"].set_index("group")["n_obs"]
    assert w1.to_dict() == {"sin_clase": 16, "smooth": 56}  # 2 series × 28 días + 16 de la tardía.
    w2 = by_class[by_class["backtest_window"] == "W2"]
    assert set(w2["group"]) == {"smooth", "sin_clase"}  # La tardía sigue sin clase en W2.


def test_global_without_fallback_excludes_the_marked_series(
    con: duckdb.DuckDBPyConnection, results: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    predictions, metrics = results
    marked = predictions[predictions["is_fallback"]]
    assert LATE_ID in set(marked.loc[marked["backtest_window"] == "W1", "id"])
    w1 = metrics[(metrics["backtest_window"] == "W1") & (metrics["model"] == "naive")]
    with_all = w1[w1["scope"] == "global"]["n_obs"].iloc[0]
    without = w1[w1["scope"] == "global_without_fallback"]["n_obs"].iloc[0]
    assert (with_all, without) == (72, 56)  # Sin los 16 días de la serie tardía.
    # Con la serie constante y sin fallback, el naive de W1 solo falla en los ceros.
    assert w1[w1["scope"] == "global_without_fallback"]["mae"].iloc[0] > 0


def test_summarize_mean_is_the_arithmetic_mean_of_the_four_wapes(
    results: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, metrics = results
    summary = summarize(metrics)
    assert set(summary["scope"]) == {"global", "global_without_fallback"}
    for scope in ("global", "global_without_fallback"):
        for model in {model.name for model in BASELINES}:
            rows = summary[(summary["scope"] == scope) & (summary["model"] == model)]
            assert list(rows["backtest_window"]) == ["W1", "W2", "W3", "W4", MEAN_WINDOW]
            wapes = rows[rows["backtest_window"] != MEAN_WINDOW]["wape"]
            mean = rows[rows["backtest_window"] == MEAN_WINDOW]["wape"].iloc[0]
            assert mean == pytest.approx(sum(wapes) / 4)
            # Sin NaN en el mini-dataset; el valor coincide con las filas de metrics.
            source = metrics[(metrics["scope"] == scope) & (metrics["model"] == model)]
            assert np.allclose(source["wape"].to_numpy(), wapes.to_numpy())


def test_summarize_mean_is_not_the_pooled_wape() -> None:
    """Dos ventanas con distinto volumen: la media de WAPE no es la WAPE combinada."""
    metrics = pd.DataFrame(
        {
            "model": ["m", "m"],
            "backtest_window": ["W1", "W2"],
            "scope": ["global", "global"],
            "group": ["all", "all"],
            "n_obs": [10, 10],
            "wape": [0.2, 0.6],
            "mae": [1.0, 3.0],
            "rmse": [2.0, 4.0],
        }
    )
    mean = summarize(metrics).query("backtest_window == @MEAN_WINDOW").iloc[0]
    assert (mean["wape"], mean["mae"], mean["rmse"]) == pytest.approx((0.4, 2.0, 3.0))


def test_save_results_writes_two_readable_parquets(
    results: tuple[pd.DataFrame, pd.DataFrame], tmp_path
) -> None:
    predictions, metrics = results
    out_dir = tmp_path / "nuevo" / "backtesting"  # No existe: se crea.
    save_results(predictions, metrics, out_dir)
    with duckdb.connect() as reader:
        for name, frame in (("predictions", predictions), ("metrics", metrics)):
            path = out_dir / f"{name}.parquet"
            read_back = reader.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
            assert list(read_back.columns) == list(frame.columns)
            assert len(read_back) == len(frame)


def test_parquet_column_is_queryable_without_quotes(
    results: tuple[pd.DataFrame, pd.DataFrame], tmp_path
) -> None:
    """`window` es palabra reservada de DuckDB; backtest_window se consulta sin comillas."""
    predictions, metrics = results
    save_results(predictions, metrics, tmp_path)
    path = (tmp_path / "metrics.parquet").as_posix()
    with duckdb.connect() as reader:
        found = reader.execute(
            f"SELECT DISTINCT backtest_window FROM read_parquet('{path}') ORDER BY backtest_window"
        ).fetchall()
    assert [row[0] for row in found] == ["W1", "W2", "W3", "W4"]


# --- Base real ---------------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_sql_20_has_3048_series_and_matches_sql_16() -> None:
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        per_series = real.sql((DEFAULT_SQL_DIR / "20_clase_por_serie.sql").read_text()).df()
        reference = real.sql(QUERY_16).df()
    assert len(per_series) == 3048
    assert per_series["id"].is_unique
    assert_same_counts(per_series, reference)


# --- Resúmenes de entrenamiento, fusión de parquet y CLI ---------------------------------------


class FakeTrainedModel:
    """Modelo falso (naive estacional) que expone last_training como LightGBM."""

    name = "fake_lgbm"

    def __init__(self) -> None:
        self._inner = SeasonalNaive7()
        self.last_training: TrainingSummary | None = None
        self.calls = 0

    def predict(self, history, ids, origin, horizon=28):
        self.calls += 1
        self.last_training = TrainingSummary(
            params={"objective": "tweedie"},
            num_boost_round=self.calls,
            n_rows=100 * self.calls,
            load_seconds=0.5,
            train_seconds=float(self.calls),
            feature_importance={"a": 1.0},
        )
        return self._inner.predict(history, ids, origin, horizon)


def test_run_backtest_returns_the_training_summary_per_window(
    con: duckdb.DuckDBPyConnection,
) -> None:
    fake = FakeTrainedModel()
    _, metrics, trainings = run_backtest(con, [*BASELINES, fake])
    assert list(trainings) == ["fake_lgbm"]  # Los baselines no tienen resumen.
    assert sorted(trainings["fake_lgbm"]) == ["W1", "W2", "W3", "W4"]
    # Un resumen distinto por ventana (no el último repetido).
    assert [trainings["fake_lgbm"][w].n_rows for w in ("W1", "W2", "W3", "W4")] == [
        100,
        200,
        300,
        400,
    ]
    assert "fake_lgbm" in set(metrics["model"])


def test_run_backtest_without_trained_models_has_no_summaries(
    con: duckdb.DuckDBPyConnection,
) -> None:
    assert run_backtest(con)[2] == {}


def test_merge_results_replaces_the_executed_model_and_keeps_the_others(
    results: tuple[pd.DataFrame, pd.DataFrame], tmp_path
) -> None:
    predictions, metrics = results
    save_results(predictions, metrics, tmp_path)
    new_predictions = predictions[predictions["model"] == "naive"].assign(forecast=-1.0)
    new_metrics = metrics[metrics["model"] == "naive"].assign(wape=99.0)
    merged_predictions, merged_metrics = merge_results(new_predictions, new_metrics, tmp_path)
    for merged, old, new in (
        (merged_predictions, predictions, new_predictions),
        (merged_metrics, metrics, new_metrics),
    ):
        assert len(merged) == len(old)  # Sin duplicados.
        kept = merged[merged["model"] != "naive"].reset_index(drop=True)
        expected = old[old["model"] != "naive"].reset_index(drop=True)
        pd.testing.assert_frame_equal(kept, expected, check_dtype=False)
        replaced = merged[merged["model"] == "naive"].reset_index(drop=True)
        pd.testing.assert_frame_equal(replaced, new.reset_index(drop=True), check_dtype=False)
    assert (merged_metrics.loc[merged_metrics["model"] == "naive", "wape"] == 99.0).all()


def test_merge_results_without_previous_parquet_returns_only_the_new_rows(
    results: tuple[pd.DataFrame, pd.DataFrame], tmp_path
) -> None:
    predictions, metrics = results
    merged_predictions, merged_metrics = merge_results(predictions, metrics, tmp_path / "vacio")
    assert len(merged_predictions) == len(predictions)
    assert len(merged_metrics) == len(metrics)


@pytest.fixture
def mini_db(tmp_path):
    """Base en archivo con el pipeline sobre el mini-dataset."""
    raw = tmp_path / "raw"
    raw.mkdir()
    path = tmp_path / "mini.duckdb"
    connection = duckdb.connect(str(path))
    run_pipeline(connection, write_mini_dataset(raw))
    connection.close()
    return path


def models_in(out_dir, name: str) -> list[str]:
    with duckdb.connect() as reader:
        path = (out_dir / f"{name}.parquet").as_posix()
        rows = reader.execute(f"SELECT DISTINCT model FROM read_parquet('{path}')").fetchall()
    return sorted(row[0] for row in rows)


def test_main_partial_models_merge_parquet_without_duplicates(mini_db, tmp_path) -> None:
    out_dir = tmp_path / "out"
    kwargs = {"db_path": mini_db, "out_dir": out_dir}
    assert main(["--no-mlflow", "--models", "naive"], **kwargs) == 0
    assert models_in(out_dir, "metrics") == ["naive"]
    assert main(["--no-mlflow", "--models", "seasonal_naive_7"], **kwargs) == 0
    assert main(["--no-mlflow", "--models", "naive"], **kwargs) == 0  # Relanzar no duplica.
    for name in ("metrics", "predictions"):
        assert models_in(out_dir, name) == ["naive", "seasonal_naive_7"]
    with duckdb.connect() as reader:
        path = (out_dir / "predictions.parquet").as_posix()
        total, distinct = reader.execute(
            f"SELECT count(*), count(DISTINCT (model, backtest_window, id, date)) "
            f"FROM read_parquet('{path}')"
        ).fetchall()[0]
    assert total == distinct


def test_main_rejects_unknown_models(mini_db, tmp_path) -> None:
    out_dir = tmp_path / "out"
    code = main(["--no-mlflow", "--models", "inventado"], db_path=mini_db, out_dir=out_dir)
    assert code == 1
    assert not out_dir.exists()


def test_main_without_mlflow_installed_fails_clearly_before_running(
    mini_db, tmp_path, monkeypatch, caplog
) -> None:
    monkeypatch.setitem(sys.modules, "mlflow", None)  # `import mlflow` -> ImportError.
    out_dir = tmp_path / "out"
    code = main(["--models", "naive"], db_path=mini_db, out_dir=out_dir)
    assert code == 1
    assert "uv sync --extra experimentos" in caplog.text
    assert not out_dir.exists()  # Falla antes de ejecutar nada.
    # Con --no-mlflow funciona igual sin MLflow.
    assert main(["--no-mlflow", "--models", "naive"], db_path=mini_db, out_dir=out_dir) == 0


def test_main_registers_one_run_per_executed_model(mini_db, tmp_path) -> None:
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    code = main(
        ["--models", "naive", "seasonal_naive_7"],
        db_path=mini_db,
        out_dir=tmp_path / "out",
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
    )
    assert code == 0
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["demandcast-backtesting"])
    assert sorted(runs["tags.mlflow.runName"]) == ["naive", "seasonal_naive_7"]


def test_main_partial_models_registers_only_the_executed_model(mini_db, tmp_path) -> None:
    """Con un parquet previo de otro modelo, MLflow solo recibe el modelo ejecutado."""
    mlflow = pytest.importorskip("mlflow")
    out_dir = tmp_path / "out"
    assert (
        main(["--no-mlflow", "--models", "seasonal_naive_7"], db_path=mini_db, out_dir=out_dir) == 0
    )
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    code = main(
        ["--models", "naive"],
        db_path=mini_db,
        out_dir=out_dir,
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
    )
    assert code == 0
    assert models_in(out_dir, "metrics") == ["naive", "seasonal_naive_7"]  # El parquet sí fusiona.
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["demandcast-backtesting"])
    assert list(runs["tags.mlflow.runName"]) == ["naive"]
