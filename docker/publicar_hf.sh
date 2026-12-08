#!/usr/bin/env bash
# Publica la API en un Space Docker de Hugging Face (bloque 8, ADR 0001).
#
# Arma en un directorio aparte el repo del Space (Dockerfile, pyproject.toml, uv.lock, src/, el JSON
# del resumen y un README.md con la cabecera YAML del Space) y lo sube con `uvx hf` (herramienta, no
# dependencia del proyecto). Nunca incluye artifacts/, data/, tests/ ni ficheros .env: los artefactos
# viven en un repo privado de modelos y la API los descarga al arrancar.
#
# Uso (desde la raíz del repo):
#   docker/publicar_hf.sh --dry-run <destino>   # solo arma el repo en <destino> (vacío o inexistente)
#   docker/publicar_hf.sh                        # arma en un temporal y sube al Space
# Variables: HF_SPACE_ID (por defecto JLCorchero/demandcast-api). Requiere `hf auth login` previo.
set -Eeuo pipefail

readonly SPACE_ID="${HF_SPACE_ID:-JLCorchero/demandcast-api}"
readonly HF_UV_VERSION="huggingface_hub"

log() { printf '[publicar_hf] %s\n' "$*" >&2; }
die() { log "ERROR: $*"; exit 1; }

repo_root() {
  local root
  root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  [[ -f "$root/pyproject.toml" && -d "$root/src/demandcast" ]] || die "no encuentro la raíz del repo"
  printf '%s\n' "$root"
}

stage() {
  local root="$1" dest="$2"
  if [[ -e "$dest" ]]; then
    [[ -d "$dest" ]] || die "el destino existe y no es una carpeta: $dest"
    [[ -z "$(ls -A "$dest")" ]] || die "el destino no está vacío: $dest"
  fi
  mkdir -p "$dest/src" "$dest/docs/resultados"

  cp "$root/docker/hf.Dockerfile" "$dest/Dockerfile"
  cp "$root/pyproject.toml" "$root/uv.lock" "$dest/"
  cp "$root/docs/resultados/resumen_backtesting.json" "$dest/docs/resultados/"
  # Solo el paquete, sin cachés de Python.
  (cd "$root/src" && find demandcast -type f -name '*.py' -print0) |
    while IFS= read -r -d '' file; do
      mkdir -p "$dest/src/$(dirname "$file")"
      cp "$root/src/$file" "$dest/src/$file"
    done

  cat > "$dest/README.md" <<'README'
---
title: DemandCast API
emoji: 📈
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
pinned: false
license: mit
short_description: API de previsión de ventas a 28 días (FastAPI + LightGBM)
---

# DemandCast API

API de previsión de ventas diarias a 28 días (M5, tienda CA_1). Código y documentación en
<https://github.com/JLCorchero/DemandCast1>; dashboard en <https://demand-cast1.vercel.app>.
Los artefactos del modelo no están en este repo: la API los descarga al arrancar de un repo privado.
README
}

main() {
  local root dest dry_run=0
  root="$(repo_root)"
  case "${1:-}" in
    --dry-run)
      [[ -n "${2:-}" ]] || die "uso: $0 --dry-run <destino>"
      dry_run=1
      dest="$2"
      ;;
    "")
      dest="$(mktemp -d)"
      trap 'rm -rf -- "$dest"' EXIT
      dest="$dest/space"
      ;;
    *) die "argumento desconocido: $1" ;;
  esac

  stage "$root" "$dest"
  log "repo del Space armado en $dest"
  if (( dry_run )); then
    return 0
  fi

  command -v uvx >/dev/null || die "hace falta uv (uvx)"
  log "subiendo a spaces/$SPACE_ID"
  uvx --from "$HF_UV_VERSION" hf upload "$SPACE_ID" "$dest" . --repo-type space \
    --commit-message "Publica la API de DemandCast"
}

main "$@"
