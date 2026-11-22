"""Pruebas del runner de cuantiles: el camino `run_quantiles` -> `run_metrics` -> MLflow."""

import math

import duckdb
import pandas as pd
import pytest
from mini_dataset import write_mini_dataset

from demandcast.evaluation.backtesting import resolve_window_dates
from demandcast.evaluation.ejecutar_cuantiles import (
    QUANTILE_PREDICTIONS_FILE,
    main,
    run_metrics,
    run_quantiles,
)
from demandcast.evaluation.intervalos import WINDOWS_WITH_CALIBRATION, all_quantiles
from demandcast.features.cargar_duckdb import run_pipeline
from demandcast.models.quantile_models import EmpiricalQuantileBaseline

# Filas de reales por ventana en el mini-dataset: 2 series de 28 días en W0 y 3 en W2-W4; en W1
# la serie tardía solo tiene 16 días (72 = 56 + 16).
EXPECTED_ROWS = {"W0": 56, "W1": 72, "W2": 84, "W3": 84, "W4": 84}


@pytest.fixture(scope="module")
def mini_db(tmp_path_factory: pytest.TempPathFactory):
    """Base en archivo con el pipeline sobre el mini-dataset."""
    root = tmp_path_factory.mktemp("mini_cuantiles")
    raw = root / "raw"
    raw.mkdir()
    path = root / "mini.duckdb"
    connection = duckdb.connect(str(path))
    run_pipeline(connection, write_mini_dataset(raw))
    connection.close()
    return path


@pytest.fixture(scope="module")
def outputs(mini_db):
    """(cuantiles, reales, entrenamientos, tiempos) del baseline empírico, calculados una vez."""
    with duckdb.connect(str(mini_db), read_only=True) as con:
        origins = {
            w.name: pd.Timestamp(resolve_window_dates(con, w).origin)
            for w in WINDOWS_WITH_CALIBRATION
        }
        return (*run_quantiles(con, [EmpiricalQuantileBaseline()]), origins)


def test_run_quantiles_actuals_carry_sell_price_and_one_row_per_actual(outputs) -> None:
    _, actuals, _, _, _ = outputs
    assert "sell_price" in actuals.columns
    assert actuals["sell_price"].notna().all()
    counts = actuals.groupby("backtest_window").size().to_dict()
    assert counts == EXPECTED_ROWS


def test_run_metrics_returns_the_expected_keys_with_finite_values(outputs) -> None:
    raw, actuals, trainings, seconds, origins = outputs
    values = run_metrics(
        raw,
        actuals,
        origins,
        trainings.get("empirical_quantile", {}),
        seconds["empirical_quantile"],
    )
    expected = {
        f"{kind}_{label}_mean"
        for kind in (
            "coverage_raw",
            "coverage_cal",
            "coverage_op",
            "width_raw",
            "width_cal",
            "width_op",
        )
        for label in (80, 95)
    }
    expected |= {f"pinball_{q}_mean" for q in all_quantiles()}
    expected |= {f"predict_seconds_W{i}" for i in range(5)}
    assert set(values) == expected
    assert all(math.isfinite(v) for v in values.values())
    for key, value in values.items():
        if key.startswith("coverage_"):
            assert 0.0 <= value <= 1.0, key


def test_main_with_mlflow_writes_parquet_and_registers_the_run(mini_db, tmp_path) -> None:
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    out_dir = tmp_path / "out"
    code = main(
        ["--models", "empirical_quantile"],
        db_path=mini_db,
        out_dir=out_dir,
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
    )
    assert code == 0
    path = out_dir / QUANTILE_PREDICTIONS_FILE
    assert path.is_file()
    with duckdb.connect() as reader:
        rows = reader.execute(f"SELECT count(*) FROM read_parquet('{path.as_posix()}')").fetchone()[
            0
        ]
    # Se predicen 28 días por serie y ventana, aunque la tardía tenga solo 16 reales en W1:
    # (2 + 3 + 3 + 3 + 3) series × 28 días × 7 cuantiles.
    assert rows == 14 * 28 * len(all_quantiles())
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["demandcast-backtesting"])
    assert list(runs["tags.mlflow.runName"]) == ["empirical_quantile"]
    coverage = runs["metrics.coverage_cal_80_mean"].iloc[0]
    assert 0.0 <= coverage <= 1.0


def test_main_lightgbm_quantile_on_the_mini_dataset(mini_db, tmp_path) -> None:
    pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    code = main(
        ["--models", "lightgbm_quantile"],
        db_path=mini_db,
        out_dir=tmp_path / "out",
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
    )
    assert code == 0
