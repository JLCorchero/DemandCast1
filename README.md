# DemandCast

DemandCast es un proyecto de previsión de ventas diarias a 28 días para retail. Utiliza el
subconjunto de M5 Forecasting correspondiente a la tienda **CA_1** y a las categorías **FOODS**,
**HOUSEHOLD** y **HOBBIES**: 3.049 series diarias de 1.941 días (2011-01-29 a 2016-05-22).
DuckDB, SQL y pandas forman el núcleo del tratamiento de datos.

## Estado

**Fase 1: datos y SQL.** Datos descargados, subconjunto generado y cargado en DuckDB
(`sales_daily`: 4.788.267 filas). Siguiente paso: exploración y consultas de análisis.

## Estructura

```text
data/                 Script de descarga (los datos no se incluyen en Git)
  raw/                Originales de Kaggle, sin modificar
  interim/            Subconjunto CA_1 derivado de raw/
sql/                  Consultas numeradas de DuckDB
src/demandcast/
  features/           Creación de variables
  models/             Modelos de previsión
  evaluation/         Backtesting y evaluación
  api/                API de previsión
notebooks/            Exploración
app/                  Demo
tests/                Pruebas automatizadas
docs/                 Documentación técnica
```

## Instalación

Requiere **Python 3.12** y [uv](https://docs.astral.sh/uv/), que instala las versiones exactas
de `uv.lock`:

```bash
uv sync --all-extras
```

Extras: `datos` (cliente de Kaggle, solo para descargar) y `dev` (ruff y pytest).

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

Ejecuta en orden `sql/01_cargar_tablas.sql`, `02_ventas_largo.sql` y `03_ventas_diarias.sql`.
La tabla final `sales_daily` tiene una fila por producto y día, con calendario, SNAP de
California y precio semanal, y empieza en la primera semana con precio de cada producto.

## Comprobaciones de desarrollo

```bash
uv run ruff check .
uv run pytest
```

El test marcado `datos_reales` verifica las cifras del subconjunto real y se omite si no se ha
descargado.
