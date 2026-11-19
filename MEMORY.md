# MEMORY — DemandCast

Documento de traspaso para que cualquier modelo o persona retome el proyecto sin contexto previo.
Se actualiza al cerrar cada bloque (regla en `AGENTS.md`). Para el detalle de cada pieza y las
preguntas de entrevista, ver `docs/DIARIO_TECNICO.md`; aquí va solo lo operativo.

**Última actualización:** 2026-11-19, tras el bloque 1.3.

---

## 1. Estado actual

- **Fase 1 (datos y SQL) en curso.** Bloques cerrados: 1.1, 1.2, 1.2b y 1.3.
- La tabla `sales_daily` en `data/demandcast.duckdb` está lista para explorar y modelar.
- ruff limpio y pytest en verde: 16 tests, incluidos 2 `datos_reales` que se omiten si no hay datos.
- **Siguiente paso:** bloque 1.4 (ver sección 6), pendiente de que el usuario lo apruebe.

## 2. Bloques cerrados

| Bloque | Qué dejó | Commits |
|---|---|---|
| 1.1 | Esqueleto del repo, `pyproject.toml`, `.gitignore` (datos fuera de Git). | 7ec73ec |
| 1.2 | `data/descargar_m5.py`: descarga de Kaggle y filtrado a CA_1 + FOODS/HOUSEHOLD/HOBBIES. | 3ce78d0, d090168 |
| 1.2b | Auditoría: paquete `src/demandcast/`, ventas de `evaluation`, separación `raw/` e `interim/`, `kaggle` como extra opcional, Python 3.12 + `uv.lock`, revisor con terminal limitada. | 989ba6e, 95899fe, 48eb181, 1b498b8, 8144287 |
| 1.3 | `sql/01-03` + `demandcast.features.cargar_duckdb`: carga en DuckDB, unpivot y `sales_daily` con recorte previo al lanzamiento. | 92713c1 |

## 3. Decisiones aprobadas por el usuario (no reabrir sin consultarle)

| Fecha | Decisión |
|---|---|
| 2026-11-19 | Subconjunto: tienda **CA_1**, categorías **FOODS, HOUSEHOLD, HOBBIES**. |
| 2026-11-19 | Ventas de **`sales_train_evaluation.csv`** (d_1..d_1941), no `validation`. |
| 2026-11-19 | Paquete con **src layout**: `src/demandcast/`, se importa como `demandcast.*`. |
| 2026-11-19 | **Python 3.12** + **uv** con `uv.lock` versionado. |
| 2026-11-19 | DuckDB en **archivo persistente** `data/demandcast.duckdb`. |
| 2026-11-19 | **Recorte**: cada serie empieza en su primera semana con precio en CA_1. |
| 2026-11-19 | Todo en **español** (código, commits, README, diario); identificadores en inglés. |
| 2026-11-19 | **Sin mini-retos** tras los bloques: solo ficha de entrevista + diario + MEMORY.md. |

## 4. Datos (cifras verificadas)

- `data/raw/`: originales de Kaggle sin tocar (`sales_train_evaluation.csv`, `sell_prices.csv`,
  `calendar.csv`).
- `data/interim/`: `ventas_ca1.csv` (3.049 series × 1.941 días) y `precios_ca1.csv`
  (698.412 filas semanales).
- Series: FOODS 1.437, HOUSEHOLD 1.047, HOBBIES 565. Fechas: 2011-01-29 a 2016-05-22.
  El calendario llega hasta d_1969 (2016-06-19), más allá de las ventas.
- DuckDB, tablas:
  - `raw_sales`, `raw_prices`, `raw_calendar`: copia tipada de los CSV.
  - `sales_long`: 5.918.109 filas (serie × día, sin recorte).
  - `sales_daily`: **4.788.267 filas**. Columnas: `id, item_id, dept_id, cat_id, store_id,
    date, d, wm_yr_wk, weekday, wday, month, year, event_name_1, event_type_1, event_name_2,
    event_type_2, snap_ca, sell_price, sales`. Sin duplicados (id, date) ni precios nulos.
- El recorte elimina 1.129.842 filas (19,1 %). Los ceros bajan del 63,8 % al ~55 %
  (FOODS 46,8 %, HOUSEHOLD 60,8 %, HOBBIES 66,2 %).
- Los precios no tienen huecos desde la semana de lanzamiento de cada producto hasta el final.

## 5. Entorno y comandos

```bash
export PATH="$HOME/.local/bin:$PATH"                  # uv está en ~/.local/bin
uv sync --all-extras                                  # entorno .venv con Python 3.12.16
uv run python data/descargar_m5.py                    # descarga (token en ~/.kaggle/kaggle.json) y filtra
uv run python -m demandcast.features.cargar_duckdb    # construye data/demandcast.duckdb (~20 s)
uv run ruff check . && uv run pytest
```

Estructura: `data/` (script de descarga, `raw/`, `interim/`) · `sql/` (consultas numeradas: 01-09
construyen tablas, 10+ son de análisis) · `src/demandcast/{features,models,evaluation,api}/` ·
`notebooks/` (solo exploración) · `app/` · `tests/` · `docs/`.

**Cosas que conviene saber:**
- **DuckDB 2.0:** las relaciones ya no tienen `fetchone()`. Usa `con.sql(...).fetchall()`.
- **LightGBM en macOS** necesita `libomp` (`brew install libomp`). El usuario lo está instalando;
  hay que comprobar `import lightgbm` antes de la fase 3. En Linux no hace falta.
- `kaggle` es un extra opcional (`[datos]`) y se importa dentro de `create_kaggle_api()`. No lo
  importes a nivel de módulo.
- Las rutas de los CSV llegan al SQL como variables de DuckDB (`getvariable('sales_path')`).
- Equipo de agentes opencode en `.opencode/agents/`. Los permisos del revisor (formato v2,
  donde manda la última regla que coincide) aún no se han probado en una sesión real.

## 6. Próximos pasos (propuesta, pendiente de aprobación)

Lo que falta de la fase 1, según `AGENTS.md`: exploración y 10 consultas de análisis.
- **1.4 Exploración:** notebook en `notebooks/` sobre `sales_daily` (ventas por categoría y día
  de la semana, intermitencia, efecto de eventos y SNAP, precios).
- **1.5 Diez consultas de análisis** en `sql/10_*.sql`–`sql/19_*.sql`, con tests sobre el
  mini-dataset.
- Después, la **fase 2**: baselines (naive, naive estacional de 7 días, media móvil) y el
  esqueleto del backtesting con origen móvil (3-4 ventanas de 28 días).

**Decisiones pendientes del usuario** (se le plantearon el 2026-11-19 y responde el 2026-11-20):
1. Qué 10 de las 12 preguntas candidatas. Recomendadas: ventas por categoría y departamento
   (unidades y €), Pareto 80 % de ingresos, tendencia mensual e interanual, día de la semana,
   eventos y días de tienda cerrada, SNAP por categoría, clasificación ADI/CV², rachas sin
   ventas, cambios de precio, lanzamientos e historia antes del backtesting. Fuera por defecto:
   elasticidad (mejor con SHAP en la fase 5) y variabilidad semanal (se solapa con ADI/CV²).
2. Periodo de la exploración: recomendado hasta 2016-02-28 (d_1829), sin mirar las 4 ventanas
   de backtesting; la alternativa es todo el periodo.
3. Reparto: recomendado 1.4 = consultas `sql/10_*`–`19_*` con tests; 1.5 = notebook que las
   ejecuta y grafica.
4. Además: comprobar que `import lightgbm` funciona cuando el usuario instale `libomp`.
