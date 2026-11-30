#!/bin/sh
set -eu

# El dashboard es una SPA: la URL la usa el navegador, así que por defecto es la API en el host.
API_URL="${DEMANDCAST_API_URL:-http://localhost:8000}"
cat <<EOF > /usr/share/nginx/html/config.js
window.__DEMANDCAST_CONFIG__ = { API_URL: "${API_URL}" };
EOF

exec "$@"
