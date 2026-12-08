"""Descarga de artefactos desde Hugging Face."""

from pathlib import Path

_HUGGINGFACE_BASE_URL = "https://huggingface.co"


def ensure_artifacts(
    directory: str | Path,
    repo_id: str,
    revision: str,
    token: str | None,
    *,
    opener=None,
) -> list[str]:
    """Asegura que los artefactos estén disponibles localmente."""
    return []
