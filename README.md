# DemandCast

DemandCast es un proyecto de previsión de ventas diarias a 28 días para retail. Utiliza el
subconjunto de M5 Forecasting correspondiente a la tienda **CA_1** y a las categorías **FOODS**,
**HOUSEHOLD** y **HOBBIES**. DuckDB, SQL y pandas forman el núcleo del tratamiento de datos.

## Estado

**Fase 1: datos y SQL.** Este bloque contiene únicamente el esqueleto del repositorio; la descarga
y el tratamiento de datos se implementarán en bloques posteriores.

## Estructura

```text
data/                 Scripts y datos locales (los datos no se incluyen en Git)
sql/                  Consultas numeradas de DuckDB
src/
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

Se requiere **Python 3.11 o superior**.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Comprobaciones de desarrollo:

```bash
ruff check .
pytest
```
