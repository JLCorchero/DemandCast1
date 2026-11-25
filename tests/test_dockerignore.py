"""Protege el antiobjetivo «datos en la imagen» (6.1): el `.dockerignore`.

Sin Docker ni artefactos (pasa en la CI): lee `.dockerignore` y comprueba que excluye los datos, la
base, los secretos y las cachés, y que NO excluye `artifacts/forecast` (la API lo necesita).
"""

from pathlib import Path

DOCKERIGNORE = Path(__file__).resolve().parents[1] / ".dockerignore"


def _patterns() -> list[str]:
    return [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_dockerignore_excluye_datos_y_secretos() -> None:
    patterns = _patterns()
    for required in ("data/", "mlruns/", ".venv/", "docs/diario/", ".env", "*.duckdb"):
        assert required in patterns, f"falta excluir {required!r} en .dockerignore"


def test_dockerignore_no_excluye_los_artefactos() -> None:
    patterns = _patterns()
    assert not any(p.startswith("artifacts") for p in patterns), (
        "artifacts/forecast no debe excluirse: la API lo necesita"
    )
