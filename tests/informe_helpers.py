"""Datos y conexiones sintéticas compartidos por los tests de los informes (tarea 4.5).

- `views_connection`: conexión en memoria con las vistas `predictions`, `actuals`,
  `window_origins` (y las que se pasen, p. ej. `metrics`) y `evaluated`, como las que crea
  `informe_comun.evaluation_connection` sobre la base real.
- `write_mini_db` y `write_mini_predictions`: base real mínima (mini-dataset + pipeline) y un
  parquet de predicciones para W1 con la media móvil y el modelo directo; permite quitar una
  previsión con real para probar la comprobación D6 de cada informe.
"""

from datetime import date, timedelta
from pathlib import Path

import duckdb
import pandas as pd
from mini_dataset import write_mini_dataset

from demandcast.evaluation.informe_comun import (
    DIRECT_MODEL,
    REFERENCE_MODEL,
    create_evaluated_view,
)
from demandcast.features.cargar_duckdb import run_pipeline

# Orígenes de las ventanas sintéticas de los tests de informes.
ORIGINS = {"W1": date(2020, 1, 31), "W2": date(2020, 3, 1)}
# Origen real de W1 (d_1829) en el mini-dataset, que replica el calendario de M5.
MINI_ORIGIN = date(2016, 1, 31)


def origins_frame(origins: dict[str, date] = ORIGINS) -> pd.DataFrame:
    """Orígenes como los registra `evaluation_connection`: [backtest_window, origin]."""
    return pd.DataFrame(
        [{"backtest_window": window, "origin": origin} for window, origin in origins.items()]
    )


def views_connection(
    predictions: pd.DataFrame,
    actuals: pd.DataFrame,
    origins: pd.DataFrame | None = None,
    **extra_frames: pd.DataFrame,
) -> duckdb.DuckDBPyConnection:
    """Conexión con las vistas de la unión previsión + real (sin comprobación D6)."""
    con = duckdb.connect()
    frames = {
        "predictions": predictions,
        "actuals": actuals,
        "window_origins": origins_frame() if origins is None else origins,
        **extra_frames,
    }
    for name, frame in frames.items():
        con.register(name, frame)
    create_evaluated_view(con)
    return con


def write_mini_db(tmp_path: Path) -> Path:
    """Base real mínima (pipeline sobre el mini-dataset, con `sales_daily` y `sales_eda`)."""
    db_path = tmp_path / "mini.duckdb"
    with duckdb.connect(str(db_path)) as con:
        run_pipeline(con, write_mini_dataset(tmp_path))
    return db_path


def write_mini_predictions(
    tmp_path: Path, db_path: Path, drop: tuple[str, str, date] | None = None
) -> Path:
    """Parquet de predicciones de W1 (media móvil y modelo directo) para las series de la base.

    Hay una previsión (1,0) por modelo, serie y día del horizonte (también de los días sin real
    de la serie lanzada a mitad de horizonte). `drop` = (modelo, id, fecha) quita esa previsión.
    """
    with duckdb.connect(str(db_path), read_only=True) as con:
        ids = [row[0] for row in con.execute("SELECT DISTINCT id FROM sales_daily").fetchall()]
    rows = [
        {
            "model": model,
            "backtest_window": "W1",
            "id": series_id,
            "date": pd.Timestamp(MINI_ORIGIN + timedelta(days=day)),
            "forecast": 1.0,
            "is_fallback": False,
        }
        for model in (REFERENCE_MODEL, DIRECT_MODEL)
        for series_id in ids
        for day in range(1, 29)
    ]
    predictions = pd.DataFrame(rows)
    if drop is not None:
        model, series_id, day = drop
        is_dropped = (
            (predictions["model"] == model)
            & (predictions["id"] == series_id)
            & (predictions["date"] == pd.Timestamp(day))
        )
        assert is_dropped.sum() == 1
        predictions = predictions[~is_dropped]
    name = "predictions.parquet" if drop is None else "predictions_incompleto.parquet"
    path = tmp_path / name
    with duckdb.connect() as con:
        con.register("predictions", predictions)
        target = path.as_posix().replace("'", "''")
        con.execute(f"COPY predictions TO '{target}' (FORMAT parquet)")
    return path
