"""Protege el antiobjetivo «datos en la imagen» (6.1): el `.dockerignore`.

Sin Docker ni artefactos (pasa en la CI): lee `.dockerignore` y comprueba que excluye los datos, la
base, los secretos y las cachés, y que NO excluye `artifacts/forecast` (la API lo necesita).
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCKERIGNORE = ROOT / ".dockerignore"
PYPROJECT = ROOT / "pyproject.toml"


def _patterns() -> list[str]:
    return [
        line.strip()
        for line in DOCKERIGNORE.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_dockerignore_excluye_datos_y_secretos() -> None:
    patterns = _patterns()
    required_patterns = (
        "data/",
        "mlruns/",
        ".venv/",
        "frontend/node_modules/",
        "docs/diario/",
        ".env",
        "*.duckdb",
        "artifacts/forecast/reference_forecast.parquet",
    )
    for required in required_patterns:
        assert required in patterns, f"falta excluir {required!r} en .dockerignore"


def test_dockerignore_excluye_env_con_variantes_y_video() -> None:
    patterns = _patterns()
    for required in (".env", "**/.env", "**/.env.*", "!**/.env.example", "video/"):
        assert required in patterns, f"falta {required!r} en .dockerignore"
    # Las negaciones de Docker dependen del orden: la excepción va después del patrón que excluye.
    assert patterns.index("!**/.env.example") > patterns.index("**/.env.*")


def test_dockerignore_no_excluye_los_artefactos() -> None:
    patterns = _patterns()
    whole_folder = (
        "artifacts",
        "artifacts/",
        "artifacts/*",
        "artifacts/forecast",
        "artifacts/forecast/",
        "artifacts/forecast/*",
        "artifacts/**",
    )
    for pattern in whole_folder:
        assert pattern not in patterns, (
            f"{pattern!r} excluye artifacts/forecast entero: la API lo necesita"
        )


def test_pyproject_base_sin_lightgbm_ni_duckdb() -> None:
    """El paquete base no debe arrastrar LightGBM ni DuckDB (viven en el extra `modelo`)."""
    data = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))
    project = data["project"]
    extras = project["optional-dependencies"]

    def names(deps: list[str]) -> set[str]:
        return {re.split(r"[\[<>=!~ ;]", dep, maxsplit=1)[0].lower() for dep in deps}

    assert not {"lightgbm", "duckdb"} & names(project["dependencies"])
    for extra in ("api", "dev"):
        assert "demandcast" in names(extras[extra])
        assert "demandcast[modelo]" in extras[extra]
    assert names(extras["modelo"]) == {"duckdb", "lightgbm"}
