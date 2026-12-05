"""Comprueba que el notebook de exploración se ejecuta de principio a fin con la base real."""

import nbformat
import pytest
from nbclient import NotebookClient

from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_exploracion.ipynb"


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_exploration_notebook_runs() -> None:
    """nbclient detecta cualquier error de las consultas, tablas o gráficos del notebook."""
    # El notebook importa matplotlib (extra `notebooks`): sin él, se omite en vez de fallar.
    pytest.importorskip("matplotlib")
    notebook = nbformat.read(NOTEBOOK_PATH, as_version=4)

    # Se ejecuta en memoria: el test no altera las salidas que se publican en GitHub.
    client = NotebookClient(
        notebook,
        timeout=300,
        kernel_name="python3",
        resources={"metadata": {"path": str(NOTEBOOK_PATH.parent)}},
    )
    client.execute()

    code_cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
    assert all(cell.execution_count is not None for cell in code_cells)
