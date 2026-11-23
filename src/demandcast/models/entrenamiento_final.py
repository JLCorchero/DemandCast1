"""Entrenamiento final (tarea 5.2): artefactos pequeños para la inferencia sin base de datos.

Uso: uv run python -m demandcast.models.entrenamiento_final [--out-dir DIR] [--no-mlflow]

Entrena con el origen d_1941 (último día de `sales_daily`, leído de la base):
1. `lightgbm_direct` de media con 52 orígenes de entrenamiento;
2. `LightGBMQuantileForecaster` con los 7 cuantiles, DOS veces: con el origen de calibración
   (W4, d_1913) para calcular los Q̂ de CQR sobre d_1914-d_1941 (F5: se recalcula, no se lee el
   parquet de la 4.3) y con el origen final para predecir el futuro.

Guarda en `--out-dir` (por defecto `artifacts/forecast/`, fuera de Git) boosters de media y
cuantiles, las features del futuro, la historia reciente, `metadata.json` y un
`reference_forecast.parquet` SOLO para verificación (la API nunca debe leerlo). El posproceso de
intervalos y pedido es el de la 4.3 (I1-I4). Registra un run `final_forecast` en el experimento
`demandcast-final` de MLflow (no `lightgbm_direct`: el informe de modelos busca el último run con
ese nombre).
"""

import argparse
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

import duckdb
import lightgbm as lgb
import pandas as pd

from demandcast.evaluation.backtesting import (
    BACKTEST_WINDOWS,
    HORIZON_DAYS,
    resolve_window_dates,
)
from demandcast.evaluation.ejecutar_backtesting import DEFAULT_OUT_DIR
from demandcast.evaluation.ejecutar_cuantiles import QUANTILE_PREDICTIONS_FILE
from demandcast.evaluation.fechas import normalize_dates
from demandcast.evaluation.intervalos import (
    all_quantiles,
    interval_offsets,
    order_offsets,
    order_quantiles,
    rearrange,
)
from demandcast.evaluation.registro_mlflow import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_TRACKING_URI,
    git_tags,
    register_value_runs,
    require_mlflow,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT
from demandcast.features.features_origen import build_future_dataset, build_origin_dataset
from demandcast.models.inferencia import (
    FUTURE_FEATURES_FILE,
    HIGH_QUANTILE,
    INTERVAL_LEVEL,
    LOW_QUANTILE,
    MEAN_MODEL_FILE,
    METADATA_FILE,
    RECENT_HISTORY_FILE,
    REFERENCE_FORECAST_FILE,
    ForecastArtifacts,
    load_artifacts,
    order_quantile_column,
    predict_from_artifacts,
    quantile_filename,
)
from demandcast.models.lightgbm_direct import (
    CATEGORICAL_COLUMNS,
    DIRECT_FEATURE_COLUMNS,
    N_TRAINING_ORIGINS,
    LightGBMDirectForecaster,
    _feature_matrix,
)
from demandcast.models.lightgbm_model import NUM_BOOST_ROUND, TrainingSummary
from demandcast.models.quantile_models import LightGBMQuantileForecaster

# Carpeta por defecto de los artefactos (fuera de Git, ver .gitignore).
DEFAULT_FINAL_OUT_DIR = PROJECT_ROOT / "artifacts" / "forecast"
# Experimento y nombre de run propios: el informe de modelos usa `demandcast-backtesting` y
# busca los runs `lightgbm_direct`/`lightgbm_lag28`, así que este run va aparte.
FINAL_EXPERIMENT_NAME = "demandcast-final"
FINAL_RUN_NAME = "final_forecast"
# Días de historia reciente para la demo (últimas 8 semanas hasta el origen).
RECENT_DAYS = 56
# Límite de tamaño de los artefactos, en MB decimales (100 MB, decidido el 2026-11-23: los
# ~65 MB reales caben en la imagen Docker y en el despliegue). No se comprime ni se toca el modelo.
MAX_ARTIFACT_BYTES = 100 * 10**6
# Regla de redondeo del pedido: `nearest` es la elegida en W0 para `lightgbm_quantile`
# (MEMORY §6). Constante con comentario: NO se recalcula aquí (W0 es de la 4.3).
ROUNDING_RULE = "nearest"

# Columnas del parquet de features del futuro: claves + las que necesita `_feature_matrix`.
FUTURE_ARTIFACT_COLUMNS = ["id", "item_id", "dept_id", "cat_id", "date", "h"] + [
    column
    for column in DIRECT_FEATURE_COLUMNS
    if column not in ("item_id", "dept_id", "cat_id", "h")
]


@dataclass
class FinalTraining:
    """Resultado en memoria del entrenamiento final, antes de escribir a disco."""

    artifacts: ForecastArtifacts
    forecast: pd.DataFrame  # salida de predict_from_artifacts para todas las series
    metadata: dict
    summaries: dict[str, TrainingSummary]
    timings: dict[str, float]
    w4_raw: pd.DataFrame  # cuantiles brutos largos de W4 (para comprobar contra el parquet)
    calibration: pd.DataFrame  # conjunto de calibración (W4) con cuantiles reordenados
    origin: pd.Timestamp
    calibration_origin: pd.Timestamp
    sums: dict[str, float]
    n_training_origins: int
    num_boost_round: int


def _predict_quantiles_long(
    boosters: dict[float, lgb.Booster],
    categories: dict[str, pd.Index],
    rows: pd.DataFrame,
    quantiles: Sequence[float],
) -> pd.DataFrame:
    """Cuantiles BRUTOS (largos) de `rows` con boosters ya entrenados.

    Devuelve [id, date, quantile, value].
    """
    features, _ = _feature_matrix(rows, categories)
    frames = [
        pd.DataFrame(
            {
                "id": rows["id"].to_numpy(),
                "date": rows["date"].to_numpy(),
                "quantile": float(quantile),
                "value": boosters[quantile].predict(features),
            }
        )
        for quantile in quantiles
    ]
    return pd.concat(frames, ignore_index=True)


def _rearranged_wide(raw_long: pd.DataFrame, quantiles: Sequence[float]) -> pd.DataFrame:
    """Ancha con los cuantiles reordenados y recortados (I1), con id/date como columnas."""
    wide = raw_long.pivot(index=["id", "date"], columns="quantile", values="value")
    wide = wide[list(quantiles)]
    return rearrange(wide).reset_index()


def run_entrenamiento(
    con: duckdb.DuckDBPyConnection,
    *,
    n_training_origins: int = N_TRAINING_ORIGINS,
    num_boost_round: int = NUM_BOOST_ROUND,
) -> FinalTraining:
    """Entrena media y cuantiles, calibra con CQR y predice el futuro. Devuelve todo en memoria."""
    quantiles = all_quantiles()
    tau_by_category = order_quantiles()
    timings: dict[str, float] = {}

    [(max_date,)] = con.sql("SELECT MAX(date) FROM sales_daily").fetchall()
    origin = pd.Timestamp(max_date)
    calibration_origin = pd.Timestamp(resolve_window_dates(con, BACKTEST_WINDOWS[3]).origin)
    if origin != calibration_origin + pd.Timedelta(days=HORIZON_DAYS):
        raise ValueError(
            f"El origen de calibración ({calibration_origin.date()}) no es 28 días antes del "
            f"origen final ({origin.date()})."
        )

    # 1. Media (lightgbm_direct con el origen final).
    started = time.perf_counter()
    mean_model = LightGBMDirectForecaster(
        con, n_training_origins=n_training_origins, num_boost_round=num_boost_round
    )
    mean_booster, categories = mean_model.fit(origin)
    timings["mean_train"] = time.perf_counter() - started

    # 2. Cuantiles con el origen de calibración (W4): recalculados, no leídos de la 4.3 (F5).
    started = time.perf_counter()
    w4_model = LightGBMQuantileForecaster(
        con, n_training_origins=n_training_origins, num_boost_round=num_boost_round
    )
    w4_boosters, w4_categories = w4_model.fit(calibration_origin, quantiles)
    timings["quantile_w4_train"] = time.perf_counter() - started

    w4_rows = normalize_dates(
        build_origin_dataset(con, [calibration_origin]).reset_index(drop=True)
    )
    w4_raw = _predict_quantiles_long(w4_boosters, w4_categories, w4_rows, quantiles)
    w4_wide = _rearranged_wide(w4_raw, quantiles)
    # Los reales de W4 salen del propio conjunto (mismas filas que split_window(W4), D6 1:1).
    calibration = w4_wide.merge(
        w4_rows[["id", "date", "sales", "cat_id"]].drop_duplicates(), on=["id", "date"], how="left"
    )
    if len(calibration) != len(w4_wide) or calibration["sales"].isna().any():
        raise ValueError("El conjunto de calibración de W4 no casa 1:1 con los reales (D6).")

    # Q̂ del intervalo 80 % y del pedido, comprobando la no-fuga contra el origen final.
    interval_q = interval_offsets(
        calibration.rename(columns={LOW_QUANTILE: "lo", HIGH_QUANTILE: "hi"})[
            ["cat_id", "date", "lo", "hi", "sales"]
        ],
        INTERVAL_LEVEL,
        origin,
    )
    order_cont = order_quantile_column(calibration, calibration["cat_id"], tau_by_category)
    order_q = order_offsets(
        calibration.assign(order=order_cont)[["cat_id", "date", "order", "sales"]],
        tau_by_category,
        origin,
    )
    n_cal = {
        str(category): int(count)
        for category, count in calibration.groupby("cat_id", sort=True).size().items()
    }

    # 3. Cuantiles con el origen final: sus boosters se guardan para el futuro.
    started = time.perf_counter()
    final_model = LightGBMQuantileForecaster(
        con, n_training_origins=n_training_origins, num_boost_round=num_boost_round
    )
    final_boosters, final_categories = final_model.fit(origin, quantiles)
    # Media y cuantiles se guardan con UNA sola lista de categorías: deben coincidir.
    if any(not categories[c].equals(final_categories[c]) for c in CATEGORICAL_COLUMNS):
        raise ValueError("La media y los cuantiles finales no comparten las categorías.")
    timings["quantile_final_train"] = time.perf_counter() - started

    # 4. Conjunto del futuro y previsión (media + cuantiles + posproceso), en memoria.
    started = time.perf_counter()
    future = normalize_dates(build_future_dataset(con).reset_index(drop=True))
    future_rows = future[FUTURE_ARTIFACT_COLUMNS].copy()
    future_rows["h"] = future_rows["h"].astype("int32")
    recent_history = normalize_dates(
        con.execute(
            "SELECT id, date, sales FROM sales_daily "
            "WHERE date > ? AND date <= ? ORDER BY id, date",
            [origin.date() - timedelta(days=RECENT_DAYS), origin.date()],
        ).df()
    )

    tags = git_tags()
    short_commit = tags["git_commit"][:7]
    dirty = tags["git_dirty"] == "true"
    metadata = {
        "origin": origin.date().isoformat(),
        "calibration_origin": calibration_origin.date().isoformat(),
        "horizon": HORIZON_DAYS,
        "quantiles": list(quantiles),
        "tau_by_category": tau_by_category,
        "interval_offsets_80": {
            str(category): {"q_hat": float(q), "n_cal": n_cal[str(category)]}
            for category, q in interval_q.items()
        },
        "order_offsets": {
            str(category): {"q_hat": float(q), "n_cal": n_cal[str(category)]}
            for category, q in order_q.items()
        },
        "rounding_rule": ROUNDING_RULE,
        "categories": {
            column: [str(value) for value in categories[column]] for column in CATEGORICAL_COLUMNS
        },
        "model_version": f"{short_commit}{'-dirty' if dirty else ''}",
        "created_at": datetime.now(UTC).isoformat(),
        "lightgbm_version": lgb.__version__,
        "n_training_rows": {
            "mean": int(mean_model.last_training.n_rows),
            "quantile_w4": int(w4_model.last_training.n_rows),
            "quantile_final": int(final_model.last_training.n_rows),
        },
    }

    # Media y cuantiles finales comparten el mismo conjunto de entrenamiento: mismas categorías.
    artifacts = ForecastArtifacts(
        mean_booster=mean_booster,
        quantile_boosters=final_boosters,
        categories=categories,
        future_rows=future_rows,
        recent_history=recent_history,
        metadata=metadata,
        interval_offsets=interval_q,
        order_offsets=order_q,
        tau_by_category=tau_by_category,
        rounding_rule=ROUNDING_RULE,
    )
    forecast = predict_from_artifacts(artifacts)
    timings["predict"] = time.perf_counter() - started

    sums = {
        "sum_mean_future": float(forecast["mean"].sum()),
        "sum_sales_w4": float(calibration["sales"].astype("float64").sum()),
        "sum_order_qty": float(forecast["order_qty"].sum()),
        "share_mean_outside_80": float(
            ((forecast["mean"] < forecast["lo_80"]) | (forecast["mean"] > forecast["hi_80"])).mean()
        ),
    }

    return FinalTraining(
        artifacts=artifacts,
        forecast=forecast,
        metadata=metadata,
        summaries={
            "mean": mean_model.last_training,
            "quantile_w4": w4_model.last_training,
            "quantile_final": final_model.last_training,
        },
        timings=timings,
        w4_raw=w4_raw,
        calibration=calibration,
        origin=origin,
        calibration_origin=calibration_origin,
        sums=sums,
        n_training_origins=n_training_origins,
        num_boost_round=num_boost_round,
    )


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Escribe un parquet con DuckDB (D5), como el resto del proyecto."""
    with duckdb.connect() as con:
        con.register("frame", frame)
        con.execute(
            f"COPY frame TO '{path.as_posix().replace(chr(39), chr(39) * 2)}' (FORMAT parquet)"
        )


def write_artifacts(out_dir: Path, training: FinalTraining) -> Path:
    """Escribe todos los artefactos en `out_dir` y devuelve la ruta."""
    out_dir.mkdir(parents=True, exist_ok=True)
    training.artifacts.mean_booster.save_model(str(out_dir / MEAN_MODEL_FILE))
    for quantile, booster in training.artifacts.quantile_boosters.items():
        booster.save_model(str(out_dir / quantile_filename(quantile)))
    _write_parquet(training.artifacts.future_rows, out_dir / FUTURE_FEATURES_FILE)
    _write_parquet(training.artifacts.recent_history, out_dir / RECENT_HISTORY_FILE)
    _write_parquet(training.forecast, out_dir / REFERENCE_FORECAST_FILE)
    (out_dir / METADATA_FILE).write_text(
        json.dumps(training.metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return out_dir


def verify_reload(out_dir: Path, training: FinalTraining) -> None:
    """Recarga los artefactos desde disco y comprueba que la previsión no cambia."""
    reloaded = load_artifacts(out_dir)
    pd.testing.assert_frame_equal(
        predict_from_artifacts(reloaded), training.forecast, check_exact=False, rtol=0, atol=1e-9
    )


def compare_w4(raw: pd.DataFrame, parquet_path: Path) -> tuple[int, int, float]:
    """Compara los cuantiles brutos de W4 recalculados con el parquet de la 4.3.

    Devuelve (nº de filas del parquet, nº recalculadas, diferencia máxima absoluta del value).
    """
    with duckdb.connect() as reader:
        saved = reader.execute(
            "SELECT id, date, quantile, value FROM read_parquet(?) "
            "WHERE model = 'lightgbm_quantile' AND backtest_window = 'W4'",
            [parquet_path.as_posix()],
        ).df()
    saved = normalize_dates(saved)
    raw = normalize_dates(raw)
    merged = saved.merge(raw, on=["id", "date", "quantile"], suffixes=("_saved", "_recalc"))
    if len(merged) != len(saved) or len(merged) != len(raw):
        raise ValueError("El recálculo de W4 no tiene las mismas filas que el parquet de la 4.3.")
    max_diff = float((merged["value_saved"] - merged["value_recalc"]).abs().max())
    return len(saved), len(raw), max_diff


def _mlflow_params_metrics(training: FinalTraining) -> tuple[dict[str, object], dict[str, float]]:
    """Parámetros y métricas del run `final_forecast`."""
    params: dict[str, object] = {
        "origin": training.origin.date().isoformat(),
        "calibration_origin": training.calibration_origin.date().isoformat(),
        "quantiles": ",".join(str(q) for q in training.metadata["quantiles"]),
        "rounding_rule": ROUNDING_RULE,
        "n_training_origins": training.n_training_origins,
        "num_boost_round": training.num_boost_round,
    }
    metrics: dict[str, float] = {
        "n_training_rows_mean": float(training.summaries["mean"].n_rows),
        "train_seconds_mean": float(training.summaries["mean"].train_seconds),
        "n_training_rows_quantile_w4": float(training.summaries["quantile_w4"].n_rows),
        "train_seconds_quantile_w4": float(training.summaries["quantile_w4"].train_seconds),
        "n_training_rows_quantile_final": float(training.summaries["quantile_final"].n_rows),
        "train_seconds_quantile_final": float(training.summaries["quantile_final"].train_seconds),
        **training.sums,
    }
    for category, q in training.artifacts.interval_offsets.items():
        metrics[f"q_hat_interval_80_{category}"] = float(q)
        metrics[f"q_hat_order_{category}"] = float(training.artifacts.order_offsets[category])
        metrics[f"n_cal_{category}"] = float(
            training.metadata["interval_offsets_80"][category]["n_cal"]
        )
    return params, metrics


def main(
    argv: Sequence[str] | None = None,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_FINAL_OUT_DIR,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
    quantile_path: Path | None = None,
    n_training_origins: int | None = None,
    num_boost_round: int | None = None,
) -> int:
    """Entrena, escribe artefactos, verifica y registra en MLflow. Devuelve 0 (o 1 si falla)."""
    parser = argparse.ArgumentParser(description="Entrenamiento final y artefactos (5.2).")
    parser.add_argument("--out-dir", help="Carpeta de artefactos (por defecto artifacts/forecast).")
    parser.add_argument("--no-mlflow", action="store_true", help="No registrar en MLflow.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.out_dir is not None:
        out_dir = Path(args.out_dir)
    n_origins = N_TRAINING_ORIGINS if n_training_origins is None else n_training_origins
    n_rounds = NUM_BOOST_ROUND if num_boost_round is None else num_boost_round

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
        training = run_entrenamiento(con, n_training_origins=n_origins, num_boost_round=n_rounds)
    for step, elapsed in training.timings.items():
        logging.info("%s: %.1f s", step, elapsed)

    write_artifacts(out_dir, training)
    verify_reload(out_dir, training)
    logging.info("Recarga desde disco = cálculo en memoria: OK.")

    total_bytes = sum(path.stat().st_size for path in out_dir.iterdir() if path.is_file())
    logging.info(
        "Artefactos en %s: %d archivos, %.2f MB.",
        out_dir,
        len(list(out_dir.iterdir())),
        total_bytes / 1e6,
    )
    if total_bytes > MAX_ARTIFACT_BYTES:
        logging.error(
            "Los artefactos ocupan %.2f MB, más del límite de %.0f MB.",
            total_bytes / 1e6,
            MAX_ARTIFACT_BYTES / 1e6,
        )
        return 1

    w4_path = (
        (DEFAULT_OUT_DIR / QUANTILE_PREDICTIONS_FILE) if quantile_path is None else quantile_path
    )
    if w4_path.is_file():
        saved_rows, recalc_rows, max_diff = compare_w4(training.w4_raw, w4_path)
        logging.info(
            "W4 frente al parquet de la 4.3: %d filas guardadas, %d recalculadas, "
            "diferencia máxima %.3e.",
            saved_rows,
            recalc_rows,
            max_diff,
        )
        if saved_rows != recalc_rows or max_diff > 1e-9:
            logging.error("El recálculo de W4 no coincide con el parquet de la 4.3.")
            return 1
    else:
        logging.warning("No hay parquet de la 4.3 en %s: se omite la comprobación de W4.", w4_path)

    logging.info("Total: %.0f s.", time.perf_counter() - start)

    if not args.no_mlflow:
        params, metrics = _mlflow_params_metrics(training)
        register_value_runs(
            {FINAL_RUN_NAME: (params, metrics)},
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
            experiment_name=FINAL_EXPERIMENT_NAME,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
