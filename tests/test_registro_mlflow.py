"""Pruebas del registro en MLflow con cifras sintéticas conocidas (URI en tmp_path)."""

import time

import pandas as pd
import pytest

pytest.importorskip("mlflow")

import mlflow  # noqa: E402

from demandcast.evaluation import registro_mlflow  # noqa: E402
from demandcast.evaluation.registro_mlflow import (  # noqa: E402
    build_run_metrics,
    feature_importance_table,
    git_tags,
    load_feature_importance,
    register_runs,
)
from demandcast.models.lightgbm_model import TrainingSummary  # noqa: E402

TAGS = {"git_commit": "abc123", "git_dirty": "false"}


def make_metrics() -> pd.DataFrame:
    """Dos modelos × 2 ventanas. WAPE global y sin fallback distintas; filas de grupo extra."""
    rows = []
    values = {
        # (modelo, ventana): (wape, mae, rmse, wape sin fallback)
        ("lgbm", "W1"): (0.2, 1.0, 2.0, 0.1),
        ("lgbm", "W2"): (0.6, 3.0, 6.0, 0.3),
        ("naive", "W1"): (1.0, 5.0, 8.0, 0.9),
        ("naive", "W2"): (0.5, 4.0, 4.0, 0.5),
    }
    for (model, window), (wape, mae, rmse, wape_kept) in values.items():
        rows.append([model, window, "global", "all", 10, wape, mae, rmse])
        rows.append([model, window, "global_without_fallback", "all", 8, wape_kept, 0, 0])
        rows.append([model, window, "cat_id", "FOODS", 10, 9.9, 9.9, 9.9])  # Debe ignorarse.
    return pd.DataFrame(
        rows,
        columns=["model", "backtest_window", "scope", "group", "n_obs", "wape", "mae", "rmse"],
    )


def make_trainings() -> dict[str, TrainingSummary]:
    return {
        "W1": TrainingSummary(
            params={"objective": "tweedie", "learning_rate": 0.05},
            num_boost_round=300,
            n_rows=1000,
            load_seconds=1.5,
            train_seconds=10.0,
            feature_importance={"h": 5.0, "price": 2.0},
        ),
        "W2": TrainingSummary(
            params={"objective": "tweedie", "learning_rate": 0.05},
            num_boost_round=300,
            n_rows=2000,
            load_seconds=2.5,
            train_seconds=20.0,
            feature_importance={"h": 7.0, "price": 1.0},
        ),
    }


@pytest.fixture
def registered(tmp_path):
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    ids = register_runs(
        make_metrics(),
        {"lgbm": make_trainings()},
        extra_params={"lgbm": {"n_training_origins": 52}},
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
        tags=TAGS,
    )
    client = mlflow.MlflowClient(tracking_uri=uri)
    return {client.get_run(run_id).info.run_name: client.get_run(run_id) for run_id in ids}, client


def test_one_run_per_model_with_the_model_name(registered) -> None:
    runs, _ = registered
    assert sorted(runs) == ["lgbm", "naive"]


def test_lightgbm_run_has_exact_params_and_metrics(registered) -> None:
    run = registered[0]["lgbm"]
    assert run.data.params == {
        "model": "lgbm",
        "windows": "W1,W2",
        "objective": "tweedie",
        "learning_rate": "0.05",
        "num_boost_round": "300",
        "n_training_origins": "52",
    }
    metrics = run.data.metrics
    assert metrics["wape_W1"] == 0.2 and metrics["wape_W2"] == 0.6
    assert metrics["mae_W2"] == 3.0 and metrics["rmse_W1"] == 2.0
    # D4: media de las WAPE por ventana, calculada a mano.
    assert metrics["wape_mean"] == pytest.approx(0.4)
    assert metrics["mae_mean"] == pytest.approx(2.0)
    assert metrics["rmse_mean"] == pytest.approx(4.0)
    assert metrics["wape_mean_without_fallback"] == pytest.approx(0.2)
    assert metrics["n_training_rows_W1"] == 1000 and metrics["n_training_rows_W2"] == 2000
    assert metrics["train_seconds_W2"] == 20.0 and metrics["load_seconds_W1"] == 1.5


def test_mean_is_not_the_pooled_wape(registered) -> None:
    """n_obs iguales aquí; el valor 9.9 de la fila de grupo no entra en ninguna media."""
    metrics = registered[0]["naive"].data.metrics
    assert metrics["wape_mean"] == pytest.approx(0.75)  # (1,0 + 0,5) / 2
    assert metrics["wape_mean_without_fallback"] == pytest.approx(0.7)  # (0,9 + 0,5) / 2


def test_baseline_has_no_training_metrics_or_params(registered) -> None:
    run = registered[0]["naive"]
    assert run.data.params == {"model": "naive", "windows": "W1,W2"}
    assert not [key for key in run.data.metrics if "training" in key or "seconds" in key]
    assert set(run.data.metrics) == {
        "wape_W1",
        "wape_W2",
        "mae_W1",
        "mae_W2",
        "rmse_W1",
        "rmse_W2",
        "wape_mean",
        "mae_mean",
        "rmse_mean",
        "wape_mean_without_fallback",
    }


def test_tags_and_artifacts(registered) -> None:
    runs, client = registered
    assert runs["lgbm"].data.tags["git_commit"] == "abc123"
    assert runs["lgbm"].data.tags["git_dirty"] == "false"
    lgbm_files = {a.path for a in client.list_artifacts(runs["lgbm"].info.run_id)}
    naive_files = {a.path for a in client.list_artifacts(runs["naive"].info.run_id)}
    assert lgbm_files == {"metrics.csv", "feature_importance.csv"}
    assert naive_files == {"metrics.csv"}  # Los baselines no tienen importancias.
    path = client.download_artifacts(runs["lgbm"].info.run_id, "feature_importance.csv")
    table = pd.read_csv(path)
    assert list(table.columns) == ["backtest_window", "feature", "gain"]
    assert table.to_dict("records") == [
        {"backtest_window": "W1", "feature": "h", "gain": 5.0},
        {"backtest_window": "W1", "feature": "price", "gain": 2.0},
        {"backtest_window": "W2", "feature": "h", "gain": 7.0},
        {"backtest_window": "W2", "feature": "price", "gain": 1.0},
    ]


def test_metrics_csv_only_holds_the_rows_of_that_model(registered) -> None:
    runs, client = registered
    path = client.download_artifacts(runs["naive"].info.run_id, "metrics.csv")
    table = pd.read_csv(path)
    assert set(table["model"]) == {"naive"}
    assert len(table) == 6


def test_experiment_is_reused_between_executions(tmp_path) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    kwargs = {"tracking_uri": uri, "artifact_root": tmp_path / "art", "tags": TAGS}
    register_runs(make_metrics(), {}, **kwargs)
    register_runs(make_metrics(), {}, **kwargs)
    client = mlflow.MlflowClient(tracking_uri=uri)
    experiment = client.get_experiment_by_name("demandcast-backtesting")
    assert len(client.search_runs([experiment.experiment_id])) == 4  # 2 modelos × 2 ejecuciones.


def test_build_run_metrics_and_importance_helpers() -> None:
    metrics = build_run_metrics(make_metrics().query("model == 'lgbm'"), make_trainings())
    assert metrics["wape_mean"] == pytest.approx(0.4)
    table = feature_importance_table({})
    assert table.empty and list(table.columns) == ["backtest_window", "feature", "gain"]


def test_git_tags_falls_back_to_desconocido_outside_a_repo(tmp_path) -> None:
    assert git_tags(tmp_path / "no_existe") == {
        "git_commit": "desconocido",
        "git_dirty": "desconocido",
    }


def test_default_tracking_uri_is_sqlite_inside_mlruns() -> None:
    assert registro_mlflow.DEFAULT_TRACKING_URI.startswith("sqlite:///")
    assert registro_mlflow.DEFAULT_TRACKING_URI.endswith("/mlruns/mlflow.db")


def test_metrics_share_one_current_timestamp(tmp_path) -> None:
    before = int(time.time() * 1000)
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    ids = register_runs(
        make_metrics(),
        {"lgbm": make_trainings()},
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
        tags=TAGS,
    )
    after = int(time.time() * 1000)
    client = mlflow.MlflowClient(tracking_uri=uri)
    stamps = {
        metric.timestamp
        for run_id in ids
        for key in client.get_run(run_id).data.metrics
        for metric in client.get_metric_history(run_id, key)
    }
    assert len(stamps) == 1  # El mismo instante para todas las métricas y runs.
    assert before <= stamps.pop() <= after  # Y es el actual, no 1970.


def test_load_feature_importance_returns_the_latest_run(tmp_path) -> None:
    """Dos runs con el mismo nombre: se lee feature_importance.csv del más reciente."""
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    for gain in (5.0, 7.0):
        trainings = make_trainings()
        trainings["W1"].feature_importance["h"] = gain
        register_runs(
            make_metrics(),
            {"lgbm": trainings},
            tracking_uri=uri,
            artifact_root=tmp_path / "mlruns" / "artifacts",
            tags=TAGS,
        )
        time.sleep(0.02)  # start_time está en milisegundos.

    table = load_feature_importance("lgbm", uri)

    assert list(table.columns) == ["backtest_window", "feature", "gain"]
    assert (
        table.loc[(table["backtest_window"] == "W1") & (table["feature"] == "h"), "gain"].item()
        == 7.0
    )


def test_load_feature_importance_without_a_run_has_a_clear_error(tmp_path) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    register_runs(
        make_metrics(),
        {},
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
        tags=TAGS,
    )

    with pytest.raises(ValueError, match="No hay ningún run de 'otro'"):
        load_feature_importance("otro", uri)


def test_load_feature_importance_without_an_experiment_has_a_clear_error(tmp_path) -> None:
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"

    with pytest.raises(ValueError, match="No existe el experimento"):
        load_feature_importance("lgbm", uri)
