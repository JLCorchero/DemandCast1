"""Registro de los resultados del backtesting en MLflow local (tarea 3.5).

Un run por modelo y ejecución, sin runs anidados. Todo lo de MLflow vive aquí y `mlflow` se
importa DENTRO de las funciones (como `kaggle` en `create_kaggle_api()`): el resto del paquete no
depende de él (extra opcional `experimentos`).

Backend: SQLite en `mlruns/mlflow.db` con los artefactos en `mlruns/artifacts`. En MLflow 3.18 la
documentación recomienda SQLite para el uso local y ofrece `mlflow migrate-filestore` para dejar
el almacén de archivos, que queda en desuso. Todas las cifras salen de la tabla `metrics` del
runner (no se recalcula nada); la media por ventana es la D4 (media de las WAPE, no la combinada).
"""

import logging
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path

import pandas as pd

from demandcast.evaluation.metricas import METRIC_NAMES
from demandcast.features.cargar_duckdb import PROJECT_ROOT
from demandcast.models.lightgbm_model import TrainingSummary

MLRUNS_DIR = PROJECT_ROOT / "mlruns"
DEFAULT_TRACKING_URI = f"sqlite:///{(MLRUNS_DIR / 'mlflow.db').as_posix()}"
DEFAULT_ARTIFACT_ROOT = MLRUNS_DIR / "artifacts"
EXPERIMENT_NAME = "demandcast-backtesting"
GLOBAL_SCOPES = {"global": "", "global_without_fallback": "_without_fallback"}
INSTALL_HINT = "uv sync --extra experimentos (o uv sync --all-extras)"


def require_mlflow() -> None:
    """Falla con un mensaje claro si MLflow no está instalado."""
    try:
        import mlflow  # noqa: F401
    except ImportError as error:
        raise RuntimeError(
            f"MLflow no está instalado. Instálalo con: {INSTALL_HINT}, o ejecuta con --no-mlflow."
        ) from error


def git_tags(cwd: Path = PROJECT_ROOT) -> dict[str, str]:
    """Commit actual y si el árbol tiene cambios sin commitear ("desconocido" si falla git)."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return {"git_commit": "desconocido", "git_dirty": "desconocido"}
    return {"git_commit": commit, "git_dirty": str(bool(status)).lower()}


def build_run_metrics(
    model_metrics: pd.DataFrame, trainings: Mapping[str, TrainingSummary]
) -> dict[str, float]:
    """Métricas del run: por ventana, media D4 y, si hay entrenamiento, filas y tiempos."""
    values: dict[str, float] = {}
    for scope, suffix in GLOBAL_SCOPES.items():
        rows = model_metrics[
            (model_metrics["scope"] == scope) & (model_metrics["group"] == "all")
        ].sort_values("backtest_window")
        for name in METRIC_NAMES:
            if scope == "global":
                for window, value in zip(rows["backtest_window"], rows[name], strict=True):
                    values[f"{name}_{window}"] = float(value)
            # D4: media aritmética de las métricas por ventana. El nombre de la media con
            # fallback es `wape_mean`; sin fallback solo se registra la WAPE.
            if scope == "global" or name == "wape":
                values[f"{name}_mean{suffix}"] = float(rows[name].mean())
    for window, summary in sorted(trainings.items()):
        values[f"n_training_rows_{window}"] = float(summary.n_rows)
        values[f"train_seconds_{window}"] = float(summary.train_seconds)
        values[f"load_seconds_{window}"] = float(summary.load_seconds)
    return values


def feature_importance_table(trainings: Mapping[str, TrainingSummary]) -> pd.DataFrame:
    """Importancias (gain) en formato largo: backtest_window, feature, gain."""
    rows = [
        {"backtest_window": window, "feature": feature, "gain": gain}
        for window, summary in sorted(trainings.items())
        for feature, gain in summary.feature_importance.items()
    ]
    return pd.DataFrame(rows, columns=["backtest_window", "feature", "gain"])


def load_feature_importance(model: str, tracking_uri: str = DEFAULT_TRACKING_URI) -> pd.DataFrame:
    """Importancias (gain) del run más reciente llamado `model` en MLflow.

    Devuelve `[backtest_window, feature, gain]`. Busca por `runName`, ordenando por inicio
    descendente, y descarga `feature_importance.csv`. Falla con un mensaje claro si falta MLflow,
    el experimento, un run del modelo o su artefacto.
    """
    require_mlflow()
    import mlflow
    from mlflow.exceptions import MlflowException

    client = mlflow.MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        raise ValueError(
            f"No existe el experimento {EXPERIMENT_NAME!r} en MLflow. "
            "Ejecuta antes el backtesting con MLflow."
        )
    runs = client.search_runs(
        [experiment.experiment_id],
        filter_string=f"attributes.run_name = '{model}'",
        order_by=["attributes.start_time DESC"],
        max_results=1,
    )
    if not runs:
        raise ValueError(f"No hay ningún run de {model!r} en MLflow. Ejecuta antes el backtesting.")
    run = runs[0]
    try:
        path = client.download_artifacts(run.info.run_id, "feature_importance.csv")
    except (MlflowException, OSError) as error:
        raise ValueError(
            f"El run más reciente de {model!r} ({run.info.run_id}) no tiene feature_importance.csv."
        ) from error
    return pd.read_csv(path)


def _open_experiment(
    tracking_uri: str,
    artifact_root: Path,
    experiment_name: str,
    tags: Mapping[str, str] | None,
) -> tuple[object, str, dict[str, str]]:
    """Cliente de MLflow, id del experimento (se crea si no existe) y tags de los runs.

    Sin `tags` se usan los de git (`git_tags`). Lo comparten `register_runs` y
    `register_value_runs`.
    """
    require_mlflow()
    from mlflow import MlflowClient

    run_tags = git_tags() if tags is None else dict(tags)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        artifact_root.mkdir(parents=True, exist_ok=True)
        experiment_id = client.create_experiment(
            experiment_name, artifact_location=artifact_root.resolve().as_uri()
        )
    else:
        experiment_id = experiment.experiment_id
    return client, experiment_id, run_tags


def register_runs(
    metrics: pd.DataFrame,
    trainings: Mapping[str, Mapping[str, TrainingSummary]],
    extra_params: Mapping[str, Mapping[str, object]] | None = None,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    experiment_name: str = EXPERIMENT_NAME,
    tags: Mapping[str, str] | None = None,
) -> list[str]:
    """Crea un run por modelo de `metrics` y devuelve sus ids.

    `trainings[modelo][ventana]` solo existe para los modelos con `last_training`;
    `extra_params[modelo]` añade parámetros propios (p. ej. n_training_origins).
    """
    extra_params = extra_params or {}
    client, experiment_id, tags = _open_experiment(
        tracking_uri, artifact_root, experiment_name, tags
    )
    from mlflow.entities import Metric, Param, RunTag

    # Mismo instante (ms desde 1970) para todas las métricas de la ejecución.
    timestamp = int(time.time() * 1000)
    run_ids = []
    for model in dict.fromkeys(metrics["model"]):
        model_metrics = metrics[metrics["model"] == model]
        model_trainings = trainings.get(model, {})
        windows = sorted(set(model_metrics["backtest_window"]))
        params: dict[str, object] = {"model": model, "windows": ",".join(windows)}
        if model_trainings:
            last = model_trainings[max(model_trainings)]
            params.update(last.params)
            params["num_boost_round"] = last.num_boost_round
        params.update(extra_params.get(model, {}))

        run = client.create_run(experiment_id, run_name=model, tags=dict(tags))
        run_id = run.info.run_id
        values = build_run_metrics(model_metrics, model_trainings)
        client.log_batch(
            run_id,
            metrics=[Metric(key, value, timestamp, 0) for key, value in values.items()],
            params=[Param(key, str(value)) for key, value in params.items()],
            tags=[RunTag(key, value) for key, value in tags.items()],
        )
        client.log_text(run_id, model_metrics.to_csv(index=False), "metrics.csv")
        if model_trainings:
            client.log_text(
                run_id,
                feature_importance_table(model_trainings).to_csv(index=False),
                "feature_importance.csv",
            )
        client.set_terminated(run_id)
        run_ids.append(run_id)
        logging.info("Run de MLflow para %s: %s", model, run_id)
    return run_ids


def register_value_runs(
    runs: Mapping[str, tuple[Mapping[str, object], Mapping[str, float]]],
    tracking_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    experiment_name: str = EXPERIMENT_NAME,
    tags: Mapping[str, str] | None = None,
) -> list[str]:
    """Crea un run por modelo a partir de `{modelo: (parámetros, métricas)}` ya calculados.

    Lo usa el runner de cuantiles (4.3), cuyas métricas (cobertura, ancho, pinball) no tienen el
    formato largo de `metrics.parquet`. Mismo experimento y mismos tags que `register_runs`.
    """
    client, experiment_id, tags = _open_experiment(
        tracking_uri, artifact_root, experiment_name, tags
    )
    from mlflow.entities import Metric, Param, RunTag

    timestamp = int(time.time() * 1000)
    run_ids = []
    for model, (params, metrics) in runs.items():
        run = client.create_run(experiment_id, run_name=model, tags=dict(tags))
        run_id = run.info.run_id
        client.log_batch(
            run_id,
            metrics=[Metric(key, float(value), timestamp, 0) for key, value in metrics.items()],
            params=[Param(key, str(value)) for key, value in {"model": model, **params}.items()],
            tags=[RunTag(key, value) for key, value in tags.items()],
        )
        client.set_terminated(run_id)
        run_ids.append(run_id)
        logging.info("Run de MLflow para %s: %s", model, run_id)
    return run_ids
