"""Pruebas básicas de la estructura del repositorio."""

from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KEY_DIRECTORIES = (
    "data",
    "sql",
    "src",
    "src/features",
    "src/models",
    "src/evaluation",
    "src/api",
    "notebooks",
    "app",
    "tests",
    "docs",
)


@pytest.mark.parametrize("relative_path", KEY_DIRECTORIES)
def test_key_directory_exists(relative_path: str) -> None:
    """Comprueba que cada directorio previsto en AGENTS.md está disponible."""
    directory = PROJECT_ROOT / relative_path

    assert directory.is_dir(), f"Falta el directorio del proyecto: {relative_path}"
