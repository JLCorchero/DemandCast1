# DemandCast

[![CI](https://github.com/JLCorchero/DemandCast1/actions/workflows/ci.yml/badge.svg)](https://github.com/JLCorchero/DemandCast1/actions/workflows/ci.yml)

Previsión de ventas diarias a 28 días para retail, con el error del modelo traducido a euros
perdidos por roturas de stock y por sobrestock. Usa el subconjunto de M5 Forecasting (Walmart) de la
tienda **CA_1** y las categorías **FOODS**, **HOUSEHOLD** y **HOBBIES**: 3.049 series diarias de
1.941 días (2011-01-29 a 2016-05-22). DuckDB y SQL preparan los datos y parte de las features; un
modelo global LightGBM predice, con intervalos y una política de pedido, y todo se valida con
backtesting temporal de origen móvil.

## Pruébalo

- Dashboard: <https://demand-cast1.vercel.app>
- API (Swagger): <https://demandcast-api.blackocean-2254d834.spaincentral.azurecontainerapps.io/docs>
- Vídeo de presentación (45 s, en LinkedIn): <https://lnkd.in/p/eRfTbwZa>

![DemandCast — Resumen ejecutivo y política de inventario óptima](docs/assets/demandcast-dashboard.png)

El dashboard (React) tiene cuatro vistas: resumen de la tienda con las alertas, producto con
previsión, banda del 80 %, pedido y SHAP, simulador del cuantil de pedido y backtesting con el
bootstrap. La API escala a cero para costar 0 €: tras un rato sin visitas, la primera petición
tarda unos 25-30 s (26 s en la prueba en frío) y después responde en menos de 1 s; el dashboard
carga al instante con el resumen del backtesting y muestra «Despertando la API…» mientras arranca.

## Resultados

Media de 4 ventanas de backtesting de 28 días con origen móvil e historia expansiva (nunca un split
aleatorio). Coste en € por ventana para toda la tienda, con los supuestos de
[coste](docs/resultados/coste.md).

| Modelo | WAPE | MAE | RMSE | Coste medio (€/ventana) |
| :--- | ---: | ---: | ---: | ---: |
| naive | 1,034 | 1,542 | 3,309 | 74.249 |
| naive estacional (7 días) | 0,875 | 1,306 | 2,778 | 77.742 |
| media móvil (28 días) | 0,748 | 1,118 | 2,280 | 66.825 |
| LightGBM con lag 28 | 0,743 | 1,109 | 2,188 | 65.972 |
| **LightGBM directo** | **0,725** | **1,083** | **2,159** | **64.649** |

Política de pedido (cuantil de coste óptimo τ_c de LightGBM cuantílico + calibración CQR): **44.797
€/ventana**, un **30,7 %** menos que pedir la previsión del LightGBM directo.

- **Intervalos** (LightGBM cuantílico con CQR, media de las 4 ventanas): el intervalo nominal del
  80 % cubre el 87,2 % y el del 95 %, el 96,3 %. Redondeados a enteros hacia fuera, cubren el 95,4 %
  y el 98,5 %. Detalle en [intervalos](docs/resultados/intervalos.md).
- **Bootstrap** (pareado por serie, 10.000 remuestreos, IC 95 %; [bootstrap](docs/resultados/bootstrap.md)):
  - LightGBM directo frente a la media móvil: **mejora real** en WAPE (−0,023) y en € (2.176
    €/ventana). Ver [modelos](docs/resultados/modelos.md).
  - LightGBM con lag 28 frente a la media móvil: **no concluyente** en WAPE (el IC incluye 0) y
    mejora real en € (853 €/ventana).
  - Pedir el cuantil τ_c frente al LightGBM directo: **mejora real** (19.852 €/ventana).

Cifras tomadas de [`resumen_backtesting.json`](docs/resultados/resumen_backtesting.json) *(los informes en Markdown pueden diferir en ≤ 3 € por plataforma de entrenamiento de LightGBM)*.

## Hallazgos

- **La política de pedido importa mucho más que afinar el modelo:** pedir el cuantil τ_c ahorra un
  30,7 % del coste (19.852 €/ventana), frente a los 2.176 €/ventana de cambiar la media móvil por
  LightGBM ([coste](docs/resultados/coste.md)).
- **El naive estacional gana en series de poca venta e intermitentes**, y no por la estacionalidad
  semanal: copia los ceros, que es la mediana de esas series y lo que premia el error absoluto
  ([naive estacional](docs/resultados/naive_estacional.md)).
- **SHAP y detección de series obsoletas:** las ventas hasta el origen explican el 58,9 % de |φ| e
  `item_id` es la segunda variable (16,4 %), porque memoriza el nivel histórico de cada serie
  ([SHAP](docs/resultados/shap.md)). Este análisis destapó 62 series sin ventas durante ≥ 28 días
  que seguían recibiendo previsión alta: la API emite una alerta (`warning`) explícita para que el
  comprador decida, sin alterar a mano la política validada en el backtesting.

## Supuestos del coste

Los costes son supuestos documentados, no datos de Walmart. Rotura = margen bruto × precio (FOODS
30 %, HOUSEHOLD 35 %, HOBBIES 40 %); sobrestock = merma y almacenaje como % del precio (10 %, 3 % y
3 %); se calcula por día y serie, sin compensar errores entre días. Detalle y sensibilidad en
[coste](docs/resultados/coste.md).

## Arquitectura

```mermaid
flowchart LR
    M5[M5 Kaggle<br/>4,78M filas] --> DB[DuckDB + SQL<br/>features desde origen]
    DB --> BT[Backtesting W1–W4<br/>baselines · LightGBM · CQR]
    BT --> ML[MLflow + Informes<br/>WAPE · € · Bootstrap · SHAP]
    DB --> TR[Entrenamiento final<br/>8 boosters · 65 MB]
    TR --> API[API FastAPI<br/>Azure ACA · escala a 0]
    API --> UI[Dashboard React + What-If<br/>Vercel]
```

El dashboard es una SPA estática (React, TypeScript, Vite, Tailwind y Recharts) que llama a la API
desde el navegador (CORS). Dónde corre cada pieza, en [Despliegue](#despliegue).

```text
.github/workflows/    CI (ruff, pytest, build y tests de contrato del dashboard)
data/                 Script de descarga (raw/, interim/ y la base DuckDB no van a Git)
docker/               Dockerfiles de la API y del dashboard (nginx), humo y publicación en GHCR
frontend/             Dashboard React (Vite); vercel.json para el despliegue
docs/                 Guía de despliegue, resultados/ (informes, JSON y gráficos) y diseños
notebooks/            Exploración
sql/                  Consultas numeradas de DuckDB (carga, features y análisis)
src/demandcast/
  api/                API (/health, /overview, /series, /forecast, /explain, /summary)
  evaluation/         Backtesting, métricas, coste, intervalos, bootstrap e informes
  features/           Carga en DuckDB y features
  models/             Baselines, LightGBM, entrenamiento final, inferencia y SHAP
tests/                Pruebas automatizadas
compose.yaml          API y dashboard en local con Docker
```

`artifacts/` (modelos finales) y `mlruns/` se generan en local y no van a Git.

## Ejecutar en local

### Con Docker

La API necesita `artifacts/forecast/` (ver más abajo cómo generarlo) porque se copia a la imagen.

```bash
docker compose up -d --build --wait   # API en :8000 y dashboard en :8501
uv run python docker/humo.py          # prueba de humo
docker compose down
```

### Sin Docker

```bash
uv sync --all-extras
uv run --extra api uvicorn demandcast.api.app:app            # API en :8000
cd frontend && npm ci && VITE_API_URL=http://localhost:8000 npm run dev   # dashboard en :5173
```

El dashboard toma la URL de la API de `VITE_API_URL` al compilar (en Docker, de
`DEMANDCAST_API_URL` al arrancar). La API busca los artefactos en `DEMANDCAST_ARTIFACTS_DIR` (por
defecto `artifacts/forecast`), el resumen en `DEMANDCAST_SUMMARY_PATH` y admite los orígenes de
`DEMANDCAST_CORS_ORIGINS` (lista por comas; si falta, solo `http://localhost:5173` y
`http://localhost:8501`; `*` hay que pedirlo explícitamente).

### De dónde salen los artefactos

Del entrenamiento final, que necesita la base DuckDB (sección Datos) y tarda unos 23 min:

```bash
uv run python -m demandcast.models.entrenamiento_final       # --no-mlflow para no registrar el run
```

Para reproducir el backtesting y los informes:

```bash
uv run python -m demandcast.evaluation.ejecutar_backtesting  # 5 modelos x 4 ventanas (~14 min)
uv run python -m demandcast.evaluation.ejecutar_cuantiles    # cuantílicos para intervalos y pedido
uv run python -m demandcast.evaluation.informe_modelos       # también informe_baselines, _coste, _intervalos y _bootstrap
```

## Datos

1. Autentícate en Kaggle con OAuth (se abre el navegador):
   `uv run kaggle auth login`. Alternativas: un token de *Settings → API* en la variable
   `KAGGLE_API_TOKEN` o en `~/.kaggle/access_token`. El antiguo `~/.kaggle/kaggle.json`
   sigue funcionando, pero Kaggle lo considera legacy y tiene prioridad sobre OAuth.
2. Acepta las reglas de la competición
   [M5 Forecasting - Accuracy](https://www.kaggle.com/competitions/m5-forecasting-accuracy).
3. Descarga y filtra:

```bash
uv run python data/descargar_m5.py                  # descarga y filtra
uv run python data/descargar_m5.py --paso filtrar   # solo regenera el subconjunto
uv run python data/descargar_m5.py --forzar         # vuelve a descargar los originales
```

El script es idempotente: si los originales ya están en `data/raw/`, no se conecta a Kaggle.

4. Carga en DuckDB (crea `data/demandcast.duckdb`):

```bash
uv run python -m demandcast.features.cargar_duckdb
```

Ejecuta en orden las consultas `sql/01` a `sql/06` (~35 s). `sales_daily` tiene una fila por
producto y día, con calendario, SNAP de California y precio semanal, y empieza en la primera semana
con precio de cada producto; `features_daily` y `future_features` añaden las variables del modelo.
Las consultas de análisis están en `sql/10` a `sql/19` y la exploración, en `notebooks/`.

## Despliegue

La API se empaqueta en Docker y corre en Azure Container Apps (plan Consumption, escala a cero) a
partir de una imagen privada en GHCR; se construye y se sube desde un equipo local y se despliega a
mano con `az`. El dashboard está en Vercel (plan gratuito, se despliega con cada push a `main`). El
coste objetivo es 0 €/mes, con una alerta de presupuesto de 5 €. Guía paso a paso en
[docs/despliegue.md](docs/despliegue.md).

## Desarrollo

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
cd frontend && npm run build && node --test --experimental-strip-types src/lib/contrato.test.ts
```

Los tests de contrato comprueban que los tipos del dashboard (`types/api.ts`) coinciden campo a
campo, y con la misma nulabilidad, con los esquemas de la API (`api/esquemas.py`), y que el resumen
de respaldo (`fallbackSummary.ts`) es copia exacta de `resumen_backtesting.json`.

La CI de GitHub Actions ejecuta lo mismo en cada push y PR a `main`, en un clon limpio sin datos.
Los tests marcados `datos_reales` verifican las cifras del subconjunto real y se omiten si no se ha
descargado M5.

## Limitaciones

- Una sola tienda (CA_1) y tres categorías: no se sabe si los resultados se mantienen en otras.
- CQR supone intercambiabilidad, que en series temporales no se cumple: es una corrección empírica,
  y la cobertura se mide fuera de la calibración.
- Los datos y los artefactos no van a Git por la licencia de M5.

## Licencia

El código se publica bajo la licencia [MIT](LICENSE). Los datos de M5 no se incluyen y siguen
sujetos a las condiciones de la competición en Kaggle.
