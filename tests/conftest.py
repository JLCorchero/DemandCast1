"""Fixtures compartidas por los tests de los artefactos finales (5.2) y de SHAP (5.3).

Se mueven aquí desde `test_entrenamiento_final.py` para reutilizarlas sin importar un módulo de
test: `mini_db` (base en archivo con el pipeline sobre el mini-dataset) y `artifacts_dir`
(artefactos de juguete del entrenamiento final, sin MLflow). El mini-dataset tiene 3 series
lanzadas (FOODS_1_001, HOUSEHOLD_1_001 y la tardía FOODS_2_001): 84 filas de futuro.
"""

from pathlib import Path

import duckdb
import pytest
from mini_dataset import write_mini_dataset

from demandcast.features.cargar_duckdb import run_pipeline
from demandcast.models.entrenamiento_final import main


# Scope de sesión: se construyen una vez por pytest. Ningún test escribe en `mini_db` ni en
# `artifacts_dir` (las conexiones son de solo lectura o en memoria, y los tests que modifican
# una copia la hacen en su `tmp_path`).
@pytest.fixture(scope="session")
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


@pytest.fixture(scope="session")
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
