# Imagen del dashboard React + Vite de DemandCast (multi-stage con Nginx, ~45 MB).
# Compila la SPA estática y sirve el bundle con configuración de API inyectada en runtime.
FROM node:22-alpine AS builder

WORKDIR /web
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci

COPY frontend ./
RUN npm run build

# Imagen sin root: nginx-unprivileged corre como el usuario `nginx` y escucha en 8080.
FROM nginxinc/nginx-unprivileged:1.27-alpine

COPY docker/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /web/dist /usr/share/nginx/html
COPY docker/entrypoint.sh /entrypoint.sh

# El entrypoint reescribe config.js al arrancar: ese archivo debe ser del usuario de nginx.
USER root
RUN chmod +x /entrypoint.sh \
    && chown nginx:nginx /usr/share/nginx/html/config.js
USER nginx

ENV DEMANDCAST_API_URL=http://localhost:8000
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1:8080/healthz || exit 1

ENTRYPOINT ["/entrypoint.sh"]
CMD ["nginx", "-g", "daemon off;"]
