# Diseño de la fase 6: Docker, despliegue en Azure, README, vídeo y post

Aprobado por el usuario el 2026-11-25, incluidas las llamadas del Arquitecto. Lo usa el Arquitecto para escribir los encargos
6.1-6.3. La 6.4 (vídeo y post) se diseñará aparte con la skill que aportará el usuario.

## Intención

Que el proyecto se pueda **enseñar con un enlace**: quien lea el CV abre la demo en el navegador,
elige un producto y ve la previsión, el intervalo, el pedido recomendado y el SHAP, servidos por la
API real. El repositorio tiene que explicarse solo (README en español con resultados) y poder
arrancarse en local con un comando (`docker compose up`).

## Objetivos

- Dos imágenes Docker (API y demo) que reproducen lo que ya funciona en local, sin cambiar código
  de producto.
- `docker compose up` levanta ambas en local; una prueba de humo lo comprueba.
- Despliegue en **Azure Container Apps** (plan Consumption, escala a cero) con imágenes privadas en
  GHCR, documentado paso a paso para repetirlo sin ayuda.
- README final en español: qué es, resultados (tabla), arquitectura, enlace a la demo, cómo
  ejecutarlo.

## No objetivos

- Construir o desplegar desde GitHub Actions (la CI sigue siendo solo ruff + pytest).
- Infraestructura como código (Bicep/Terraform), dominio propio, HTTPS propio, autenticación.
- Cambios en modelos, métricas, artefactos o contrato de la API/demo.
- Capa LLM, Evidently, reentrenamiento programado (fuera de alcance).

## Antiobjetivos (sería un fracaso aunque funcione)

- Que los artefactos, datos de M5 o secretos acaben en Git o en una imagen pública.
- Que el despliegue genere coste recurrente apreciable (objetivo: 0 €/mes dentro de la cuota
  gratuita; alerta de presupuesto de 5 €/mes).
- Que la imagen de la API arranque sin artefactos o con otros distintos a los de la 5.2 (la
  previsión servida debe coincidir con `reference_forecast.parquet`).

## Enfoques considerados

1. **Azure Container Apps, escala a cero (elegido).** Dos apps en un entorno Consumption. Coste ~0 €
   dentro de la cuota mensual (180.000 vCPU-s, 360.000 GiB-s, 2M peticiones). Admite websockets
   (Streamlit). Precio: arranque en frío de 10-30 s tras inactividad.
2. App Service (plan B1): siempre encendido, sin arranque en frío, pero ~12 €/mes fijos.
3. Fuera de Azure (Hugging Face Spaces, Render): gratis y sencillo, pero el proyecto pedía Azure y
   aporta menos al CV.

## Decisiones del usuario

- **G1** Enfoque 1 (Container Apps, escala a cero).
- **G2** Imágenes **privadas** en GHCR: los artefactos incluyen historia de ventas de M5 (licencia
  de competición de Kaggle). Azure las descarga con un token de solo lectura.
- **G3** La 6.4 (guion del vídeo y post) se diseña con una skill que aportará el usuario.
- **G4** (implícita en G2 y en que los artefactos no están en Git) Las imágenes se construyen y
  suben desde el Mac (Intel → amd64 nativo); el despliegue se hace a mano con `az` siguiendo
  `docs/despliegue.md`, sin credenciales de Azure en la CI.

## Tareas

| Tarea | Qué deja | Quién |
|---|---|---|
| 6.1 | `docker/api.Dockerfile`, `docker/demo.Dockerfile`, `compose.yaml`, `.dockerignore`, prueba de humo local. | Ejecutor |
| 6.2 | Script de construcción y subida a GHCR (etiqueta = SHA corto de Git + `latest`) y guía `docs/despliegue.md` con los comandos `az`. | Ejecutor; el despliegue real, usuario + Arquitecto |
| 6.3 | README final en español (tabla de resultados, arquitectura, enlace a la demo, ejecución local y Docker). | Ejecutor |
| 6.4 | Guion del vídeo y borrador del post. | Se diseña con la skill del usuario |
| Final | Pasada corta de sobreingeniería sobre todo el repo antes de publicar. | Arquitecto |

Dependencias: 6.1 → 6.2 → despliegue real → 6.3 (necesita la URL) → 6.4. La cuenta de Azure solo
bloquea el despliegue real.

## Restricciones técnicas (para los encargos)

- **Base:** `python:3.12-slim` (Debian) + binario de `uv` copiado de la imagen oficial; instalar
  con `uv sync --frozen --no-dev` y solo el extra necesario (`api` o `demo`). LightGBM necesita
  `libgomp1`.
- **Plataforma:** `linux/amd64` (la que usa Azure).
- **API:** copia `artifacts/forecast/` dentro de la imagen y fija `DEMANDCAST_ARTIFACTS_DIR`; puerto
  8000; `HEALTHCHECK` contra `/health`. Sin DuckDB en uso, MLflow, shap ni datos.
- **Demo:** sin artefactos; copia `app/` y `docs/resultados/resumen_backtesting.json` (fija
  `DEMANDCAST_SUMMARY_PATH`); `DEMANDCAST_API_URL` por variable de entorno; puerto 8501,
  `--server.address 0.0.0.0`, `--server.headless true`.
- **Ambas:** usuario sin privilegios, sin `.env` ni secretos, `.dockerignore` que excluya `data/`,
  `mlruns/`, `.venv/`, `docs/diario/`, notebooks y tests.
- **Prueba de humo (6.1):** con compose arrancado, `/health` responde 200, `POST /forecast` de un id
  real devuelve 28 filas iguales a `reference_forecast.parquet`, y la demo responde en
  `/_stcore/health`. Script fuera de pytest/CI (la CI no tiene artefactos).
- **Azure (6.2):** grupo de recursos, entorno Container Apps (Consumption), dos apps con
  `min-replicas 0`, registro GHCR con token de lectura guardado como secreto de la app, alerta de
  presupuesto. Ninguna credencial en el repo; la guía usa variables de shell.
- **Comprobar antes de entregar:** tamaño de cada imagen y tiempo de arranque en frío de la API
  (carga de 62 MB de artefactos) anotados en el informe.

## Llamadas del Arquitecto (corregibles)

- **API con acceso público** (no interna): permite enseñar `/docs` (Swagger) en la entrevista. Coste
  extra nulo; inconveniente: doble arranque en frío si ambas estaban dormidas.
- Región `westeurope` salvo que la 6.2 encuentre Container Apps en `spaincentral`.
- Recursos por app: 0,5 vCPU y 1 GiB (la API lo verifica con el arranque real).
- Tabla del README escrita a mano con las cifras de `resumen_backtesting.json`; el Arquitecto las
  contrasta en la revisión (sin generador automático).
- Archivos Docker en `docker/` y `compose.yaml` en la raíz.

## Lo que queda al Ejecutor

Orden de capas y caché de los Dockerfile, nombre y lenguaje del script de humo y de subida (bash o
Python), redacción y estructura del README y de la guía, dentro de lo que fije cada encargo.
