"""Descarga de artefactos desde Hugging Face."""

import json
import os
import tempfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote
from urllib.request import Request, build_opener

_HUGGINGFACE_BASE_URL = "https://huggingface.co"
_REQUEST_TIMEOUT = 30
_HUB_METADATA_FILES = {".gitattributes", "README.md"}


def ensure_artifacts(
    directory: str | Path,
    repo_id: str,
    revision: str,
    token: str | None,
    *,
    opener=None,
) -> list[str]:
    """Descarga de forma segura los artefactos que faltan en `directory`.

    Devuelve las rutas relativas de los ficheros descargados, ordenadas
    lexicográficamente. El token se añade como cabecera no reenviable para que
    urllib no lo copie a la URL de destino de una redirección de LFS.
    """
    if not token or not token.strip():
        raise RuntimeError(
            "Se necesita configurar el token HF_TOKEN para descargar los artefactos."
        )

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    http_opener = opener if opener is not None else build_opener()
    encoded_repo = quote(repo_id, safe="/")
    encoded_revision = quote(revision, safe="/")
    tree_url = f"{_HUGGINGFACE_BASE_URL}/api/models/{encoded_repo}/tree/{encoded_revision}"

    try:
        tree_data = _request_bytes(http_opener, tree_url, token)
        entries = json.loads(tree_data)
    except Exception:
        raise RuntimeError(
            f"No se pudo consultar el repositorio {repo_id} en Hugging Face."
        ) from None

    if not isinstance(entries, list):
        raise RuntimeError(f"El árbol del repositorio {repo_id} no tiene un formato válido.")

    paths = sorted(
        entry["path"]
        for entry in entries
        if isinstance(entry, dict)
        and entry.get("type") == "file"
        and isinstance(entry.get("path"), str)
        and entry["path"] not in _HUB_METADATA_FILES
    )
    if not paths:
        raise RuntimeError(f"El repositorio {repo_id} no contiene artefactos descargables.")

    downloaded: list[str] = []
    for relative_path in paths:
        target = _resolve_target(root, relative_path, repo_id)
        if target.is_file():
            continue

        encoded_path = quote(relative_path, safe="/")
        file_url = (
            f"{_HUGGINGFACE_BASE_URL}/{encoded_repo}/resolve/{encoded_revision}/{encoded_path}"
        )
        try:
            content = _request_bytes(http_opener, file_url, token)
            target.parent.mkdir(parents=True, exist_ok=True)
            _write_atomically(target, content)
        except Exception:
            raise RuntimeError(
                f"No se pudo descargar el fichero {relative_path} del repositorio {repo_id}."
            ) from None
        downloaded.append(relative_path)

    return downloaded


def _request_bytes(opener, url: str, token: str) -> bytes:
    """Realiza una petición GET autenticada con tiempo máximo explícito."""
    request = Request(url)
    request.add_unredirected_header("Authorization", f"Bearer {token}")
    with opener.open(request, timeout=_REQUEST_TIMEOUT) as response:
        return response.read()


def _resolve_target(root: Path, relative_path: str, repo_id: str) -> Path:
    """Valida que una ruta del árbol permanezca dentro de la carpeta destino."""
    normalized = relative_path.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    windows_path = PureWindowsPath(relative_path)
    if (
        not relative_path
        or posix_path.is_absolute()
        or windows_path.is_absolute()
        or ".." in posix_path.parts
    ):
        raise RuntimeError(
            f"El repositorio {repo_id} incluye una ruta no permitida: {relative_path}."
        )

    target = root.joinpath(*posix_path.parts)
    try:
        target.resolve().relative_to(root.resolve())
    except ValueError:
        raise RuntimeError(
            f"El repositorio {repo_id} incluye una ruta no permitida: {relative_path}."
        ) from None
    return target


def _write_atomically(target: Path, content: bytes) -> None:
    """Escribe en un temporal hermano y lo publica con `os.replace`."""
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(content)
        os.replace(temporary_path, target)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
