"""Pruebas de extremo a extremo del entrenamiento final (5.2) con el mini-dataset.

El script/funciones se prueban con `n_training_origins` y `num_boost_round` pequeños para ir
rápido. El mini-dataset tiene 3 series lanzadas (FOODS_1_001, HOUSEHOLD_1_001 y la tardía
FOODS_2_001), así que el futuro tiene 3 × 28 = 84 filas y la calibración W4, 84 filas.
"""

import json
import shutil
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from mini_dataset import write_mini_dataset

from demandcast.evaluation.intervalos import all_quantiles
from demandcast.features.cargar_duckdb import run_pipeline
from demandcast.features.features_origen import build_origin_dataset, training_origins
from demandcast.models.entrenamiento_final import (
    FINAL_EXPERIMENT_NAME,
    FINAL_RUN_NAME,
    FUTURE_ARTIFACT_COLUMNS,
    METADATA_FILE,
    main,
    run_entrenamiento,
)
from demandcast.models.inferencia import (
    OUTPUT_COLUMNS,
    load_artifacts,
    predict_from_artifacts,
    quantile_filename,
)

N_SERIES = 3
N_FUTURE_ROWS = N_SERIES * 28
FIRST_FUTURE = pd.Timestamp("2016-05-23")
LAST_FUTURE = pd.Timestamp("2016-06-19")


@pytest.fixture(scope="module")
def mini_db(tmp_path_factory: pytest.TempPathFactory):
    """Base en archivo con el pipeline sobre el mini-dataset."""
    root = tmp_path_factory.mktemp("final")
    raw = root / "raw"
    raw.mkdir()
    path = root / "mini.duckdb"
    connection = duckdb.connect(str(path))
    run_pipeline(connection, write_mini_dataset(raw))
    connection.close()
    return path


@pytest.fixture(scope="module")
def artifacts_dir(mini_db: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Ejecuta el script (sin MLflow) una vez y devuelve la carpeta de artefactos."""
    out = tmp_path_factory.mktemp("artifacts") / "forecast"
    code = main(
        ["--no-mlflow"],
        db_path=mini_db,
        out_dir=out,
        quantile_path=out / "no_existe.parquet",  # omite la comprobación contra el parquet real
        n_training_origins=2,
        num_boost_round=20,
    )
    assert code == 0
    return out


def test_main_writes_all_artifacts_and_metadata(artifacts_dir: Path) -> None:
    """Todos los archivos están, y metadata.json con origen = último día y calibración = −28."""
    assert (artifacts_dir / "mean_model.txt").is_file()
    for quantile in all_quantiles():
        assert (artifacts_dir / quantile_filename(quantile)).is_file()
    assert (artifacts_dir / "future_features.parquet").is_file()
    assert (artifacts_dir / "recent_history.parquet").is_file()
    assert (artifacts_dir / "reference_forecast.parquet").is_file()

    metadata = json.loads((artifacts_dir / METADATA_FILE).read_text(encoding="utf-8"))
    assert metadata["origin"] == "2016-05-22"
    assert metadata["calibration_origin"] == "2016-04-24"
    assert metadata["horizon"] == 28
    assert metadata["rounding_rule"] == "nearest"
    assert metadata["quantiles"] == list(all_quantiles())
    assert set(metadata["tau_by_category"]) == {"FOODS", "HOUSEHOLD", "HOBBIES"}
    # El mini-dataset no tiene HOBBIES: los Q̂ solo cubren las categorías presentes.
    assert set(metadata["interval_offsets_80"]) == {"FOODS", "HOUSEHOLD"}
    assert set(metadata["order_offsets"]) == {"FOODS", "HOUSEHOLD"}
    for category, info in metadata["interval_offsets_80"].items():
        assert info["n_cal"] == (56 if category == "FOODS" else 28)


def test_future_features_parquet_columns(artifacts_dir: Path) -> None:
    """El parquet de features del futuro lleva las claves y las DIRECT_FEATURE_COLUMNS."""
    with duckdb.connect() as con:
        frame = con.execute(
            "SELECT * FROM read_parquet(?)",
            [(artifacts_dir / "future_features.parquet").as_posix()],
        ).df()
    assert list(frame.columns) == FUTURE_ARTIFACT_COLUMNS
    assert len(frame) == N_FUTURE_ROWS


def test_output_invariants(artifacts_dir: Path) -> None:
    """85.372 filas en la base real; aquí 84: fechas, h, sin NaN y las cotas de la salida."""
    forecast = predict_from_artifacts(load_artifacts(artifacts_dir))
    assert list(forecast.columns) == OUTPUT_COLUMNS
    assert len(forecast) == N_FUTURE_ROWS
    assert forecast["date"].min() == FIRST_FUTURE
    assert forecast["date"].max() == LAST_FUTURE
    assert sorted(forecast["h"].unique()) == list(range(1, 29))
    assert forecast[["mean", "lo_80", "hi_80", "order_qty"]].notna().all().all()
    assert (forecast["mean"] >= 0).all()
    assert (forecast["lo_80"] >= 0).all()
    assert (forecast["lo_80"] <= forecast["hi_80"]).all()
    assert forecast["order_qty"].dtype == "int64"
    assert (forecast["order_qty"] >= 0).all()


def test_reload_equals_memory(artifacts_dir: Path) -> None:
    """Recargar desde disco y predecir da exactamente el reference_forecast guardado."""
    with duckdb.connect() as con:
        reference = con.execute(
            "SELECT * FROM read_parquet(?)",
            [(artifacts_dir / "reference_forecast.parquet").as_posix()],
        ).df()
    reloaded = predict_from_artifacts(load_artifacts(artifacts_dir))
    pd.testing.assert_frame_equal(
        reloaded,
        reference,
        check_exact=False,
        rtol=0,
        atol=1e-9,
        check_dtype=False,
    )


def test_predict_partial_ids_and_unknown_id(artifacts_dir: Path) -> None:
    """`ids` parcial devuelve solo esas series (orden estable) y un id desconocido es error."""
    artifacts = load_artifacts(artifacts_dir)
    ids = sorted(artifacts.future_rows["id"].unique())
    assert len(ids) == N_SERIES

    subset = predict_from_artifacts(artifacts, ids=[ids[1], ids[0]])
    assert sorted(subset["id"].unique()) == sorted([ids[0], ids[1]])
    assert len(subset) == 2 * 28
    assert list(subset["id"].unique()) == sorted([ids[0], ids[1]])  # ordenado por id

    with pytest.raises(ValueError, match="desconocidas"):
        predict_from_artifacts(artifacts, ids=["NO_EXISTE"])


def test_no_leakage_calibration_and_training(mini_db: Path) -> None:
    """Ninguna fecha de calibración ni objetivo de entrenamiento pasa del origen final."""
    with duckdb.connect(str(mini_db), read_only=True) as con:
        training = run_entrenamiento(con, n_training_origins=2, num_boost_round=20)
        assert training.calibration["date"].max() <= training.origin
        assert training.w4_raw["date"].max() <= training.origin
        # Objetivos de entrenamiento del modelo final: o + 28 <= origen, por construction.
        dataset = build_origin_dataset(con, training_origins(training.origin, 2))
        assert dataset["date"].max() <= training.origin


def test_origin_must_be_28_days_after_calibration_origin(mini_db: Path, tmp_path: Path) -> None:
    """Si el último día de ventas no es calibración + 28, el script falla (mutación de no-fuga)."""
    mutated = tmp_path / "mutated.duckdb"
    shutil.copyfile(mini_db, mutated)
    with duckdb.connect(str(mutated)) as con:
        [(max_date,)] = con.execute("SELECT MAX(date) FROM sales_daily").fetchall()
        con.execute("DELETE FROM sales_daily WHERE date = ?", [max_date])
        with pytest.raises(ValueError, match="no es 28 días antes"):
            run_entrenamiento(con, n_training_origins=2, num_boost_round=20)


def test_main_with_mlflow_registers_final_run(mini_db: Path, tmp_path: Path) -> None:
    """Con MLflow en un directorio temporal: run `final_forecast` en `demandcast-final`."""
    pytest.importorskip("mlflow")
    uri = f"sqlite:///{(tmp_path / 'mlruns' / 'mlflow.db').as_posix()}"
    out_dir = tmp_path / "out"
    code = main(
        [],
        db_path=mini_db,
        out_dir=out_dir,
        tracking_uri=uri,
        artifact_root=tmp_path / "mlruns" / "artifacts",
        quantile_path=out_dir / "no_existe.parquet",
        n_training_origins=2,
        num_boost_round=20,
    )
    assert code == 0

    import mlflow

    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=[FINAL_EXPERIMENT_NAME])
    assert list(runs["tags.mlflow.runName"]) == [FINAL_RUN_NAME]
    assert "metrics.n_training_rows_mean" in runs.columns
    assert float(runs["metrics.n_training_rows_mean"].iloc[0]) > 0
