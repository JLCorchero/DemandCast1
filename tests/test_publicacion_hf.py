"""Publicación de la API en Hugging Face Spaces (ticket 8.3, ADR 0001).

Sin red ni Docker (pasa en la CI): comprueba que `docker/hf.Dockerfile` no mete los artefactos de M5
en la imagen y que `docker/publicar_hf.sh --dry-run` arma un repo de Space sin datos ni secretos.
"""

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HF_DOCKERFILE = ROOT / "docker" / "hf.Dockerfile"
PUBLICAR = ROOT / "docker" / "publicar_hf.sh"


def _instrucciones(dockerfile: Path) -> list[str]:
    return [
        line.strip()
        for line in dockerfile.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def test_hf_dockerfile_no_copia_artefactos_y_usa_directorio_escribible() -> None:
    instrucciones = _instrucciones(HF_DOCKERFILE)
    copias = [line for line in instrucciones if line.startswith("COPY")]
    assert copias, "el Dockerfile debe copiar el código"
    assert not any("artifacts" in line for line in copias)
    assert "ENV DEMANDCAST_ARTIFACTS_DIR=/tmp/artifacts" in instrucciones
    assert "USER appuser" in instrucciones
    assert any("--uid 1000" in line for line in instrucciones)
    assert any(line.startswith("EXPOSE 8000") for line in instrucciones)


@pytest.fixture(scope="module")
def staging(tmp_path_factory: pytest.TempPathFactory):
    if shutil.which("bash") is None:
        pytest.skip("hace falta bash")
    destino = tmp_path_factory.mktemp("space") / "repo"
    resultado = subprocess.run(
        ["bash", str(PUBLICAR), "--dry-run", str(destino)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    return destino, resultado


def _repo(staging) -> Path:
    destino, resultado = staging
    assert resultado.returncode == 0, resultado.stderr
    return destino


def test_dry_run_arma_el_repo_del_space(staging) -> None:
    repo = _repo(staging)
    for relativo in (
        "Dockerfile",
        "README.md",
        "pyproject.toml",
        "uv.lock",
        "src/demandcast/api/app.py",
        "docs/resultados/resumen_backtesting.json",
    ):
        assert (repo / relativo).is_file(), f"falta {relativo}"
    assert (repo / "Dockerfile").read_text(encoding="utf-8") == HF_DOCKERFILE.read_text(
        encoding="utf-8"
    )


def test_dry_run_readme_con_cabecera_de_space(staging) -> None:
    repo = _repo(staging)
    lineas = (repo / "README.md").read_text(encoding="utf-8").splitlines()
    assert lineas[0] == "---"
    cierre = lineas.index("---", 1)
    cabecera = lineas[1:cierre]
    assert "sdk: docker" in cabecera
    assert "app_port: 8000" in cabecera


def test_dry_run_sin_datos_secretos_ni_artefactos(staging) -> None:
    repo = _repo(staging)
    rutas = [path.relative_to(repo).as_posix() for path in repo.rglob("*")]
    prohibidas = [
        ruta
        for ruta in rutas
        if ruta.startswith(("artifacts", "data", "tests", "notebooks", "video", "frontend"))
        or ruta.endswith((".parquet", ".duckdb", ".pyc"))
        or Path(ruta).name.startswith(".env")
        or "__pycache__" in ruta
    ]
    assert prohibidas == []


def test_dry_run_rechaza_destino_existente_no_vacio(tmp_path: Path) -> None:
    (tmp_path / "otro.txt").write_text("x", encoding="utf-8")
    resultado = subprocess.run(
        ["bash", str(PUBLICAR), "--dry-run", str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert resultado.returncode != 0
    assert (tmp_path / "otro.txt").exists()
