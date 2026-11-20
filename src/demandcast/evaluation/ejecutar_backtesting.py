"""Runner del backtesting: baselines × 4 ventanas, con métricas y predicciones en parquet.

Uso: uv run python -m demandcast.evaluation.ejecutar_backtesting [--models M ...] [--no-mlflow]

Para cada ventana se hace el split UNA vez (split_window) y se pasan por él todos los
modelos; la historia se libera antes de pasar a la ventana siguiente (la de W4 ocupa
~1 GB). Resultados:
- predictions: [model, backtest_window, id, date, forecast, is_fallback]. Se guardan TODAS las
  predicciones del horizonte (también los días sin real de la serie lanzada a mitad de
  horizonte); pesan poco y las métricas ya ignoran los días sin real (D6).
- metrics (formato largo): [model, backtest_window, scope, group, n_obs, wape, mae, rmse] con los
  scopes global, global_without_fallback (D2: sin las series marcadas), cat_id, dept_id
  y demand_class (clases de sql/20, con la fila sin_clase).
- La cifra principal es la media de las 4 WAPE por ventana (D4), no la WAPE combinada.
- D5: los parquet se escriben con DuckDB (COPY), sin pyarrow.
- Con --models parcial los parquet se fusionan: se sustituyen las filas de los modelos ejecutados
  y se conservan las de los demás. El registro en MLflow va DESPUÉS de guardar los parquet.
"""

import argparse
import logging
import time
from collections.abc import Sequence
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.backtesting import (
    BACKTEST_WINDOWS,
    BacktestWindow,
    resolve_window_dates,
    split_window,
)
from demandcast.evaluation.metricas import (
    CLASS_COLUMN,
    METRIC_NAMES,
    global_metrics,
    metrics_by_class,
    metrics_by_group,
)
from demandcast.evaluation.registro_mlflow import (
    DEFAULT_ARTIFACT_ROOT,
    DEFAULT_TRACKING_URI,
    register_runs,
    require_mlflow,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, DEFAULT_SQL_DIR, PROJECT_ROOT
from demandcast.models.baselines import BASELINES, Forecaster
from demandcast.models.lightgbm_direct import LightGBMDirectForecaster
from demandcast.models.lightgbm_model import LightGBMForecaster, TrainingSummary

DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "interim" / "backtesting"
CLASS_QUERY = "20_clase_por_serie.sql"
METRIC_COLUMNS = ["model", "backtest_window", "scope", "group", "n_obs", *METRIC_NAMES]
PREDICTION_COLUMNS = ["model", "backtest_window", "id", "date", "forecast", "is_fallback"]
# Nombre de la fila de media en summarize.
MEAN_WINDOW = "media"
SUMMARY_SCOPES = ("global", "global_without_fallback")


def load_demand_classes(
    con: duckdb.DuckDBPyConnection, sql_dir: Path = DEFAULT_SQL_DIR
) -> pd.Series:
    """Clase ADI/CV² de cada serie (sql/20 sobre sales_eda): Series indexada por id."""
    classes = con.sql((sql_dir / CLASS_QUERY).read_text(encoding="utf-8")).df()
    return classes.set_index("id")[CLASS_COLUMN]


def _metric_row(
    model: str, window: str, scope: str, group: str, n_obs: int, metrics: pd.Series
) -> dict[str, object]:
    """Una fila de métricas en formato largo."""
    return {
        "model": model,
        "backtest_window": window,
        "scope": scope,
        "group": group,
        "n_obs": n_obs,
        **{name: float(metrics[name]) for name in METRIC_NAMES},
    }


def _group_rows(model: str, window: str, scope: str, table: pd.DataFrame) -> list[dict]:
    """Convierte la salida de metrics_by_group / metrics_by_class en filas largas."""
    return [
        _metric_row(model, window, scope, str(group), int(row["n_obs"]), row)
        for group, row in table.iterrows()
    ]


def _window_metrics(
    model: str,
    window: str,
    predictions: pd.DataFrame,
    actuals: pd.DataFrame,
    classes: pd.Series,
) -> list[dict]:
    """Todas las filas de métricas de un modelo en una ventana."""
    rows = [
        _metric_row(
            model, window, "global", "all", len(actuals), global_metrics(predictions, actuals)
        )
    ]
    # D2: mismas métricas sin las series marcadas (en predicciones y en reales).
    marked = predictions.loc[predictions["is_fallback"], "id"].unique()
    kept_actuals = actuals[~actuals["id"].isin(marked)]
    kept_predictions = predictions[~predictions["id"].isin(marked)]
    rows.append(
        _metric_row(
            model,
            window,
            "global_without_fallback",
            "all",
            len(kept_actuals),
            global_metrics(kept_predictions, kept_actuals),
        )
    )
    for column in ("cat_id", "dept_id"):
        rows += _group_rows(model, window, column, metrics_by_group(predictions, actuals, column))
    rows += _group_rows(
        model, window, "demand_class", metrics_by_class(predictions, actuals, classes)
    )
    return rows


def run_backtest(
    con: duckdb.DuckDBPyConnection,
    models: Sequence[Forecaster] = BASELINES,
    windows: Sequence[BacktestWindow] = BACKTEST_WINDOWS,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, dict[str, TrainingSummary]]]:
    """Ejecuta los modelos en cada ventana y devuelve (predictions, metrics, trainings).

    `trainings[modelo][ventana]` es el `last_training` de los modelos que lo tienen (LightGBM);
    los baselines no aparecen.
    """
    trainings: dict[str, dict[str, TrainingSummary]] = {}
    classes = load_demand_classes(con)
    prediction_frames: list[pd.DataFrame] = []
    metric_rows: list[dict] = []
    for window in windows:
        origin = pd.Timestamp(resolve_window_dates(con, window).origin)
        history, actuals = split_window(con, window)
        ids = actuals["id"].unique()
        for model in models:
            started = time.perf_counter()
            predictions = model.predict(history, ids, origin)
            summary = getattr(model, "last_training", None)
            if summary is not None:
                trainings.setdefault(model.name, {})[window.name] = summary
            logging.info("%s en %s: %.0f s", model.name, window.name, time.perf_counter() - started)
            metric_rows += _window_metrics(model.name, window.name, predictions, actuals, classes)
            prediction_frames.append(
                predictions.assign(model=model.name, backtest_window=window.name)[
                    PREDICTION_COLUMNS
                ]
            )
        # Libera la historia (~1 GB en W4) antes del split siguiente.
        del history, actuals
    predictions_all = pd.concat(prediction_frames, ignore_index=True)
    metrics = pd.DataFrame(metric_rows, columns=METRIC_COLUMNS)
    return predictions_all, metrics, trainings


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    """WAPE/MAE/RMSE por modelo y ventana (scopes global y global_without_fallback) más la media.

    La fila backtest_window="media" es la media aritmética de las métricas por ventana (D4:
    media de las WAPE, NO la WAPE combinada). Columnas: scope, model, backtest_window + métricas.
    """
    selected = metrics[metrics["scope"].isin(SUMMARY_SCOPES)]
    per_window = selected[["scope", "model", "backtest_window", *METRIC_NAMES]]
    means = (
        per_window.groupby(["scope", "model"], sort=False)[list(METRIC_NAMES)]
        .mean()
        .reset_index()
        .assign(backtest_window=MEAN_WINDOW)
    )
    summary = pd.concat([per_window, means[per_window.columns]], ignore_index=True)
    # Orden de salida: ámbito, modelo en su orden de aparición y ventanas con la media al final.
    summary["_scope"] = summary["scope"].map({s: i for i, s in enumerate(SUMMARY_SCOPES)})
    summary["_model"] = summary["model"].map(
        {m: i for i, m in enumerate(dict.fromkeys(summary["model"]))}
    )
    summary["_window"] = summary["backtest_window"].eq(MEAN_WINDOW)
    summary = summary.sort_values(["_scope", "_model", "_window", "backtest_window"], kind="stable")
    return summary.drop(columns=["_scope", "_model", "_window"]).reset_index(drop=True)


def save_results(predictions: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path) -> None:
    """Escribe predictions.parquet y metrics.parquet en out_dir con DuckDB (D5, sin pyarrow)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with duckdb.connect() as con:
        # Se registra cada DataFrame como vista para poder volcarlo con COPY.
        for name, frame in (("predictions", predictions), ("metrics", metrics)):
            con.register(name, frame)
            target = (out_dir / f"{name}.parquet").as_posix().replace("'", "''")
            con.execute(f"COPY {name} TO '{target}' (FORMAT parquet)")
            con.unregister(name)


def merge_results(
    predictions: pd.DataFrame, metrics: pd.DataFrame, out_dir: Path
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fusiona lo ejecutado con los parquet previos: sustituye las filas de esos modelos.

    Si no hay parquet previo, devuelve solo lo ejecutado. Las filas de los modelos no
    ejecutados se conservan intactas (y van antes de las nuevas).
    """
    merged = []
    for name, new in (("predictions", predictions), ("metrics", metrics)):
        path = out_dir / f"{name}.parquet"
        if path.is_file():
            with duckdb.connect() as reader:
                old = reader.execute("SELECT * FROM read_parquet(?)", [path.as_posix()]).df()
            old = old[~old["model"].isin(new["model"].unique())]
            new = pd.concat([old, new], ignore_index=True)
        merged.append(new)
    return merged[0], merged[1]


def build_models(con: duckdb.DuckDBPyConnection) -> list[Forecaster]:
    """Todos los modelos, en orden: baselines, lightgbm_lag28 y lightgbm_direct."""
    return [*BASELINES, LightGBMForecaster(con), LightGBMDirectForecaster(con)]


def _format_summary(summary: pd.DataFrame) -> str:
    """Tabla legible: WAPE, MAE y RMSE con 3 decimales."""
    return summary.drop(columns="scope").to_string(
        index=False, float_format=lambda value: f"{value:.3f}"
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    db_path: Path = DEFAULT_DB_PATH,
    out_dir: Path = DEFAULT_OUT_DIR,
    tracking_uri: str = DEFAULT_TRACKING_URI,
    artifact_root: Path = DEFAULT_ARTIFACT_ROOT,
) -> int:
    """Ejecuta el backtesting sobre la base real (solo lectura), guarda y registra en MLflow."""
    parser = argparse.ArgumentParser(description="Backtesting de baselines y LightGBM.")
    parser.add_argument("--models", nargs="+", help="Modelos a ejecutar (por defecto, todos).")
    parser.add_argument("--no-mlflow", action="store_true", help="No registrar en MLflow.")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if not args.no_mlflow:
        # Antes de la ejecución larga: si falta MLflow no se pierden 25 min.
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
        models = build_models(con)
        if args.models:
            known = [model.name for model in models]
            unknown = sorted(set(args.models) - set(known))
            if unknown:
                logging.error("Modelos desconocidos: %s. Disponibles: %s.", unknown, known)
                return 1
            models = [model for model in models if model.name in args.models]
        new_predictions, new_metrics, trainings = run_backtest(con, models)
        extra_params = {
            model.name: {"n_training_origins": model.n_training_origins}
            for model in models
            if hasattr(model, "n_training_origins")
        }
    predictions, metrics = merge_results(new_predictions, new_metrics, out_dir)
    save_results(predictions, metrics, out_dir)
    logging.info("Resultados guardados en %s (%.0f s).", out_dir, time.perf_counter() - start)

    if not args.no_mlflow:
        register_runs(
            new_metrics,
            trainings,
            extra_params=extra_params,
            tracking_uri=tracking_uri,
            artifact_root=artifact_root,
        )

    summary = summarize(metrics)
    titles = {
        "global": "Todas las series (media = media de las 4 WAPE, D4)",
        "global_without_fallback": "Sin las series con fallback (D2)",
    }
    for scope in SUMMARY_SCOPES:
        print(f"\n=== {titles[scope]} ===")
        print(_format_summary(summary[summary["scope"] == scope]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
