#!/usr/bin/env bash
# Construye la imagen de la API de DemandCast y la sube a GHCR (6.2).
#
# Uso:
#   docker/publicar.sh              construye, etiqueta y sube (requiere sesión en ghcr.io)
#   docker/publicar.sh --no-push    solo construye y etiqueta en local
#   docker/publicar.sh --help       muestra esta ayuda
#
# Variable opcional: GHCR_OWNER (por defecto "jlcorchero"; se fuerza a minúsculas).
#
# Etiquetas de la imagen: <sha corto de Git> y latest. Este script no guarda ni imprime
# ningún token: la sesión en ghcr.io la inicia el usuario antes (ver el mensaje de error).
set -euo pipefail

REPO_URL="https://github.com/JLCorchero/DemandCast1"
PLATFORM="linux/amd64"

mostrar_ayuda() {
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
}

PUSH=1
for arg in "$@"; do
    case "$arg" in
        --no-push) PUSH=0 ;;
        -h | --help)
            mostrar_ayuda
            exit 0
            ;;
        *)
            echo "Opción desconocida: $arg (usa --help)." >&2
            exit 2
            ;;
    esac
done

cd "$(dirname "$0")/.."

# Comprobación 1: árbol de Git limpio, para que la etiqueta SHA sea fiel al código construido.
if [ -n "$(git status --porcelain)" ]; then
    echo "Error: el árbol de Git no está limpio; la etiqueta SHA no sería fiel al código." >&2
    echo "Haz commit o descarta estos cambios antes de publicar:" >&2
    git status --short >&2
    exit 1
fi

# Comprobación 2: artefactos del modelo presentes (la imagen los copia).
METADATA="artifacts/forecast/metadata.json"
if [ ! -f "$METADATA" ]; then
    echo "Error: falta $METADATA (los artefactos de la previsión final, fuera de Git)." >&2
    exit 1
fi
MODEL_VERSION="$(sed -n 's/.*"model_version": *"\([^"]*\)".*/\1/p' "$METADATA" | head -n 1)"
if [ -z "$MODEL_VERSION" ]; then
    echo "Error: no se encontró model_version en $METADATA." >&2
    exit 1
fi

# Comprobación 3: Docker responde.
if ! docker info > /dev/null 2>&1; then
    echo "Error: Docker no responde. Arráncalo (en el Mac, Docker Desktop) y revisa el PATH:" >&2
    echo '  export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"' >&2
    exit 1
fi

# Comprobación 4 (solo al subir): hay sesión en ghcr.io.
if [ "$PUSH" -eq 1 ]; then
    if ! grep -q '"ghcr.io"' "${DOCKER_CONFIG:-$HOME/.docker}/config.json" 2> /dev/null; then
        echo "Error: no hay sesión de Docker en ghcr.io. Inicia sesión con:" >&2
        echo "  gh auth refresh -s write:packages" >&2
        echo "  gh auth token | docker login ghcr.io -u <usuario> --password-stdin" >&2
        exit 1
    fi
fi

OWNER="$(printf '%s' "${GHCR_OWNER:-jlcorchero}" | tr '[:upper:]' '[:lower:]')"
SHA_FULL="$(git rev-parse HEAD)"
SHA_SHORT="$(git rev-parse --short HEAD)"
CREATED="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

IMAGE="ghcr.io/${OWNER}/demandcast-api"

echo "==> Construyendo ${IMAGE}:${SHA_SHORT} (${PLATFORM})"
docker build \
    --platform "$PLATFORM" \
    -f docker/api.Dockerfile \
    -t "${IMAGE}:${SHA_SHORT}" \
    -t "${IMAGE}:latest" \
    --label "org.opencontainers.image.revision=${SHA_FULL}" \
    --label "org.opencontainers.image.created=${CREATED}" \
    --label "org.opencontainers.image.source=${REPO_URL}" \
    --label "demandcast.model_version=${MODEL_VERSION}" \
    .

if [ "$PUSH" -eq 1 ]; then
    echo "==> Subiendo ${IMAGE}"
    docker push "${IMAGE}:${SHA_SHORT}"
    docker push "${IMAGE}:latest"
fi

echo
if [ "$PUSH" -eq 1 ]; then
    echo "Imagen publicada:"
else
    echo "Imagen construida en local (no subida, --no-push):"
fi
echo "  ${IMAGE}:${SHA_SHORT}"
echo "  ${IMAGE}:latest"
echo
echo "Comprueba que el paquete es PRIVADO (debe decir \"private\"):"
echo "  gh api /users/${OWNER}/packages/container/demandcast-api --jq .visibility"
