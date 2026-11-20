# MEMORY — DemandCast

Documento de traspaso para que cualquier modelo o persona retome el proyecto sin contexto previo.
Se actualiza al cerrar cada bloque (regla en `AGENTS.md`). Para el detalle de cada pieza y las
preguntas de entrevista, ver `docs/DIARIO_TECNICO.md`; aquí va solo lo operativo.

**Última actualización:** 2026-11-20, tras el bloque 1.4.

---

## 1. Estado actual

- **Fase 1 (datos y SQL) en curso.** Bloques cerrados: 1.1, 1.2, 1.2b, 1.3 y 1.4.
- `data/demandcast.duckdb` tiene `sales_daily` (todo el periodo) y `sales_eda` (hasta el corte),
  y las 10 consultas de análisis `sql/10_*`–`19_*` funcionan sobre la base real.
- ruff limpio y pytest en verde: 31 tests, incluidos 3 `datos_reales` que se omiten si no hay datos.
- **Siguiente paso:** bloque 1.5, el notebook que ejecuta y grafica las 10 consultas (ver sección 6).

## 2. Bloques cerrados

| Bloque | Qué dejó | Commits |
|---|---|---|
| 1.1 | Esqueleto del repo, `pyproject.toml`, `.gitignore` (datos fuera de Git). | 7ec73ec |
| 1.2 | `data/descargar_m5.py`: descarga de Kaggle y filtrado a CA_1 + FOODS/HOUSEHOLD/HOBBIES. | 3ce78d0, d090168 |
| 1.2b | Auditoría: paquete `src/demandcast/`, ventas de `evaluation`, separación `raw/` e `interim/`, `kaggle` como extra opcional, Python 3.12 + `uv.lock`, revisor con terminal limitada. | 989ba6e, 95899fe, 48eb181, 1b498b8, 8144287 |
| 1.3 | `sql/01-03` + `demandcast.features.cargar_duckdb`: carga en DuckDB, unpivot y `sales_daily` con recorte previo al lanzamiento. | 92713c1 |
| 1.4 | `sql/04_ventas_eda.sql` (corte y `store_closed`), `sql/10-19` (10 consultas de análisis), `demandcast.features.consultas_analisis` y tests con mini-dataset. | 6dd3b69 |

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
| 2026-11-20 | **Corte de la EDA en 2016-01-31 (d_1829)**: las 4 ventanas de backtesting (d_1830..d_1941) no se miran al explorar. Constante `EDA_CUTOFF`. |
| 2026-11-20 | **Backtesting con 4 ventanas** de 28 días: d_1830-1857, 1858-1885, 1886-1913, 1914-1941. |
| 2026-11-20 | **10 preguntas de análisis**: categoría, Pareto, tendencia, día de la semana, eventos, SNAP, ADI/CV², rachas sin ventas, cambios de precio y lanzamientos. Fuera: elasticidad (SHAP en fase 5) y variabilidad semanal. |
| 2026-11-20 | **Reparto**: 1.4 = consultas SQL con tests; 1.5 = notebook que las ejecuta y grafica. |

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
- `sales_eda`: **4.446.791 filas** hasta 2016-01-31, 3.048 series (1 de FOODS se lanza después
  del corte), columnas de `sales_daily` + `store_closed`. **5 días de tienda cerrada** (Navidades).
- Hallazgos de la EDA (detalle en el diario, bloque 1.4): el 39 % de los productos hace el 80 %
  de los ingresos; fin de semana +25-34 %; SNAP +12 % en FOODS; los eventos bajan las ventas
  (salvo Sporting en FOODS); 58-87 % de series intermitentes; 337 series acaban con ≥ 28 días
  sin ventas; 3 series de FOODS tienen < 56 días de historia.

## 5. Entorno y comandos

```bash
export PATH="$HOME/.local/bin:$PATH"                  # uv está en ~/.local/bin
uv sync --all-extras                                  # entorno .venv con Python 3.12.16
uv run python data/descargar_m5.py                    # descarga (token en ~/.kaggle/kaggle.json) y filtra
uv run python -m demandcast.features.cargar_duckdb    # construye data/demandcast.duckdb (~20 s)
uv run python -m demandcast.features.consultas_analisis  # imprime las 10 consultas de análisis
uv run ruff check . && uv run pytest
```

Estructura: `data/` (script de descarga, `raw/`, `interim/`) · `sql/` (consultas numeradas: 01-09
construyen tablas, 10+ son de análisis) · `src/demandcast/{features,models,evaluation,api}/` ·
`notebooks/` (solo exploración) · `app/` · `tests/` · `docs/`.

**Cosas que conviene saber:**
- **DuckDB 2.0:** las relaciones ya no tienen `fetchone()`. Usa `con.sql(...).fetchall()`.
- **LightGBM en macOS** necesita `libomp`. El Mac de desarrollo es **Intel** (x86_64) y Homebrew
  ya no admite Intel, así que se instaló con **MacPorts** (`sudo port install libomp`, queda en
  `/opt/local/lib/libomp/`, ruta que LightGBM busca por defecto). Verificado el 2026-11-20:
  LightGBM 4.7.0 entrena en un entorno temporal. `lightgbm` aún no está en las dependencias
  (se añade en la fase 3; `lightgbm.sklearn` necesita además `scikit-learn`). En Linux no hace
  falta nada de esto.
- Las consultas de análisis leen de **`sales_eda`**, nunca de `sales_daily`: así no se mira el
  periodo de backtesting. La fecha llega a SQL como `getvariable('eda_cutoff')`.
- Se descubrió que la propuesta del 2026-11-19 tenía mal la fecha (d_1829 es el 2016-01-31, no
  el 2016-02-28). Comprueba siempre los días M5 contra `raw_calendar`.
- `kaggle` es un extra opcional (`[datos]`) y se importa dentro de `create_kaggle_api()`. No lo
  importes a nivel de módulo.
- Las rutas de los CSV llegan al SQL como variables de DuckDB (`getvariable('sales_path')`).
- Equipo de agentes opencode en `.opencode/agents/`. Los permisos del revisor (formato v2,
  donde manda la última regla que coincide) aún no se han probado en una sesión real.

## 6. Próximos pasos (propuesta, pendiente de aprobación)

- **1.5 Notebook de exploración** en `notebooks/`: ejecuta las 10 consultas con
  `consultas_analisis` y grafica los resultados, con conclusiones breves. Cierra la fase 1.
- **Fase 2**: baselines (naive, naive estacional de 7 días, media móvil) y esqueleto del
  backtesting con las 4 ventanas aprobadas. Del 1.4 salen dos cosas a tener en cuenta: las 3
  series con < 56 días de historia y las 337 que acaban con ≥ 28 días sin ventas.
- Al empezar la fase 3: añadir `lightgbm` (y `scikit-learn` si se usa su API sklearn) con
  `uv add` y comprobar `import lightgbm` en el `.venv` del proyecto.
