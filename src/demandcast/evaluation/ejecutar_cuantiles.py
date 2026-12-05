"""Runner de los modelos cuantílicos (4.3): W0 (solo calibración) + W1-W4.

Uso: uv run python -m demandcast.evaluation.ejecutar_cuantiles [--models M ...] [--no-mlflow]

Para cada ventana (W0 incluida; W0 NO es de evaluación: solo calibra W1) se hace el split una vez
y se pasa por él cada modelo. Resultados:
- `quantile_predictions.parquet`: [model, backtest_window, id, date, quantile, value, is_fallback],
  valores BRUTOS (sin recorte, reordenación, redondeo ni calibración), escrito con DuckDB (D5).
  Con `--models` parcial se fusionan los parquet, como en `ejecutar_backtesting`.
- Un run de MLflow por modelo (`lightgbm_quantile`, `empirical_quantile`) con parámetros, tiempos
  por ventana y las métricas principales (cobertura, ancho y pinball, media de W1-W4, D4).
`predictions.parquet` y `metrics.parquet` no se tocan.
"""

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.backtesting import (
    MINIMUM_COLUMNS,
    resolve_window_dates,
    split_window,
)
from demandcast.evaluation.ejecutar_backtesting import DEFAULT_OUT_DIR
from demandcast.evaluation.intervalos import (
    INTERVAL_LEVELS,
    WINDOWS_WITH_CALIBRATION,
    all_quantiles,
    build_evaluation,
    interval_metrics,
    pinball_by_quantile,
)
from demandcast.evaluation.parquet import write_parquet
from demandcast.evaluation.registro_mlflow import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_TRACKING_URI,
    register_value_runs,
    require_mlflow,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH
from demandcast.models.lightgbm_direct import N_TRAINING_ORIGINS
from demandcast.models.lightgbm_model import NUM_BOOST_ROUND, TrainingSummary
from demandcast.models.quantile_models import EmpiricalQuantileBaseline, LightGBMQuantileForecaster

QUANTILE_PREDICTIONS_FILE = "quantile_predictions.parquet"
# Columnas del split: las mínimas más el precio, que necesita el coste (regla de redondeo).
QUANTILE_SPLIT_COLUMNS = (*MINIMUM_COLUMNS, "sell_price")
QUANTILE_COLUMNS = ["model", "backtest_window", "id", "date", "quantile", "value", "is_fallback"]


def run_quantiles(
    con: duckdb.DuckDBPyConnection, models: Sequence[object]
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, TrainingSummary]], dict]:
    """Devuelve (cuantiles brutos, reales por ventana, entrenamientos, tiempos por ventana)."""
    quantiles = all_quantiles()
    frames: list[pd.DataFrame] = []
    actual_frames: list[pd.DataFrame] = []
    trainings: dict[str, dict[str, TrainingSummary]] = {}
    seconds: dict[str, dict[str, float]] = {}
    for window in WINDOWS_WITH_CALIBRATION:
        origin = pd.Timestamp(resolve_window_dates(con, window).origin)
        history, actuals = split_window(con, window, columns=QUANTILE_SPLIT_COLUMNS)
        ids = actuals["id"].unique()
        actual_frames.append(actuals.assign(backtest_window=window.name))
        for model in models:
            started = time.perf_counter()
            raw = model.predict_quantiles(history, ids, origin, quantiles)
            elapsed = time.perf_counter() - started
            seconds.setdefault(model.name, {})[window.name] = elapsed
            summary = getattr(model, "last_training", None)
            if summary is not None:
                trainings.setdefault(model.name, {})[window.name] = summary
                boosters = ", ".join(
                    f"{q}: {s:.0f}" for q, s in getattr(model, "booster_seconds", {}).items()
                )
                logging.info("%s %s boosters (s) %s", model.name, window.name, boosters)
            logging.info("%s en %s: %.0f s", model.name, window.name, elapsed)
            frames.append(
                raw.assign(model=model.name, backtest_window=window.name)[QUANTILE_COLUMNS]
            )
        del history, actuals
    return (
        pd.concat(frames, ignore_index=True),
        pd.concat(actual_frames, ignore_index=True),
        trainings,
        seconds,
    )


def save_quantile_predictions(predictions: pd.DataFrame, out_dir: Path) -> Path:
    """Escribe el parquet con DuckDB (D5), fusionando con el previo (sustituye los nuevos)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / QUANTILE_PREDICTIONS_FILE
    if path.is_file():
        with duckdb.connect() as reader:
            old = reader.execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()
        old = old[~old["model"].isin(predictions["model"].unique())]
        predictions = pd.concat([old, predictions], ignore_index=True)
    write_parquet(predictions, path)
    return path


def run_metrics(
    raw: pd.DataFrame,
    actuals: pd.DataFrame,
    origins: dict[str, pd.Timestamp],
    trainings: dict[str, TrainingSummary],
    seconds: dict[str, float],
) -> dict[str, float]:
    """Métricas principales de un modelo: media de W1-W4 (D4) y tiempos por ventana."""
    evaluation = build_evaluation(raw, actuals, origins)
    values: dict[str, float] = {}
    for level in INTERVAL_LEVELS:
        per_window = interval_metrics(evaluation.rows, level, ["backtest_window"])
        label = round(level * 100)
        for column in (
            "coverage_raw",
            "width_raw",
            "coverage_cal",
            "width_cal",
            "coverage_op",
            "width_op",
        ):
            values[f"{column}_{label}_mean"] = float(per_window[column].mean())
    pinball = pinball_by_quantile(evaluation.rows, all_quantiles())
    for quantile, group in pinball.groupby("quantile"):
        values[f"pinball_{quantile}_mean"] = float(group["pinball"].mean())
    for window, elapsed in seconds.items():
        values[f"predict_seconds_{window}"] = elapsed
    for window, summary in trainings.items():
        values[f"n_training_rows_{window}"] = float(summary.n_rows)
        values[f"train_seconds_{window}"] = float(summary.train_seconds)
        values[f"load_seconds_{window}"] = float(summary.load_seconds)
    return values


def main(
    argv: Sequence[str] | None = None,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    n_training_origins: int = N_TRAINING_ORIGINS,
    num_boost_round: int = NUM_BOOST_ROUND,
) -> int:
    """Ejecuta los cuantiles sobre la base real (solo lectura), guarda y registra en MLflow."""
    parser = argparse.ArgumentParser(description="Modelos cuantílicos: W0 + W1-W4.")
    parser.add_argument("--models", nargs="+", help="Modelos a ejecutar (por defecto, todos).")
    parser.add_argument("--no-mlflow", action="store_true", help="No registrar en MLflow.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.no_mlflow:
        try:
            require_mlflow()
        except RuntimeError as error:
            logging.error("%s", error)
            return 1
    if not db_path.is_file():
        logging.error(
            "No existe %s. Ejecuta antes python -m demandcast.features.cargar_duckdb.", db_path
        )
        return 1

    start = time.perf_counter()
    with duckdb.connect(str(db_path), read_only=True) as con:
        con.execute("SET enable_progress_bar = false")
        models = [
            LightGBMQuantileForecaster(
                con, n_training_origins=n_training_origins, num_boost_round=num_boost_round
            ),
            EmpiricalQuantileBaseline(),
        ]
        if args.models:
            known = [model.name for model in models]
            unknown = sorted(set(args.models) - set(known))
            if unknown:
                logging.error("Modelos desconocidos: %s. Disponibles: %s.", unknown, known)
                return 1
            models = [model for model in models if model.name in args.models]
        raw, actuals, trainings, seconds = run_quantiles(con, models)
        origins = {
            window.name: pd.Timestamp(resolve_window_dates(con, window).origin)
            for window in WINDOWS_WITH_CALIBRATION
        }
        extra = {
            model.name: {"n_training_origins": model.n_training_origins}
            for model in models
            if hasattr(model, "n_training_origins")
        }
    path = save_quantile_predictions(raw, out_dir)
    logging.info("Resultados guardados en %s (%.0f s).", path, time.perf_counter() - start)

    if not args.no_mlflow:
        runs = {}
        for model in models:
            values = run_metrics(
                raw[raw["model"] == model.name],
                actuals,
                origins,
                trainings.get(model.name, {}),
                seconds[model.name],
            )
            params = {"windows": ",".join(origins), **extra.get(model.name, {})}
            summary = trainings.get(model.name, {})
            if summary:
                params.update(summary[max(summary)].params)
            runs[model.name] = (params, values)
        register_value_runs(runs, tracking_uri=tracking_uri, artifact_root=artifact_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
