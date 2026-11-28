#!/bin/sh
set -eu

API_URL="${DEMANDCAST_API_URL:-http://localhost:8000}"
cat <<EOF > /usr/share/nginx/html/config.js
window.__DEMANDCAST_CONFIG__ = { API_URL: "${API_URL}" };
EOF

exec "$@"
