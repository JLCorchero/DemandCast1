# MEMORY — DemandCast

Documento de traspaso para que cualquier modelo o persona retome el proyecto sin contexto previo.
Se actualiza al cerrar cada bloque (regla en `AGENTS.md`). Para el detalle de cada pieza y las
preguntas de entrevista, ver `docs/diario/DIARIO_TECNICO.md`; aquí va solo lo operativo.

**Última actualización:** 2026-11-20, tras cerrar el bloque 2.4 (runner de backtesting). Siguiente paso: el 2.5.

---

## 1. Estado actual

- **Fase 1 CERRADA** (1.1–1.5). **Fase 2 en curso**: 2.1, 2.2, 2.3 y 2.4 cerrados; siguiente, el 2.5.
- `data/demandcast.duckdb` tiene `sales_daily` (todo el periodo) y `sales_eda` (hasta el corte),
  las 10 consultas `sql/10_*`–`19_*` funcionan sobre la base real y
  `notebooks/01_exploracion.ipynb` las ejecuta y grafica (commiteado con salidas, se ve en GitHub).
- `demandcast.evaluation.backtesting`: ventanas W1-W4, fechas del calendario con validación
  de tramo completo, splits sin fuga, fecha `datetime64[ns]` de punta a punta y columnas
  mínimas por defecto (ver avisos).
- `demandcast.evaluation.fechas`: `normalize_dates`, la única función que fija el tipo de fecha
  (la usan el split y las métricas).
- `demandcast.evaluation.metricas`: `global_metrics`, `metrics_by_group` y `metrics_by_class`
  (WAPE/MAE/RMSE). Estrictas (D6): todo real debe tener predicción y forecast/sales NaN dan
  error; sin E/S ni DuckDB.
- `demandcast.models.baselines`: `Naive`, `SeasonalNaive7`, `MovingAverage28` (tupla
  `BASELINES`) con la interfaz común `predict(history, ids, origin, horizon=28)` y fallback D2.
- ruff check + ruff format --check limpios y pytest en verde: **115 tests**, incluidos
  `datos_reales` que se omiten si no hay datos (suite completa ~30 s con base real).
- `demandcast.evaluation.ejecutar_backtesting`: runner 4 ventanas × 3 baselines; resultados en
  `data/interim/backtesting/{predictions,metrics}.parquet` (fuera de Git).
- **Siguiente paso:** bloque 2.5, documentar los resultados de los baselines (ver sección 6).

## 2. Bloques cerrados

| Bloque | Qué dejó | Commits |
|---|---|---|
| 1.1 | Esqueleto del repo, `pyproject.toml`, `.gitignore` (datos fuera de Git). | 7ec73ec |
| 1.2 | `data/descargar_m5.py`: descarga de Kaggle y filtrado a CA_1 + FOODS/HOUSEHOLD/HOBBIES. | fecc1b1, 7172665 |
| 1.2b | Auditoría: paquete `src/demandcast/`, ventas de `evaluation`, separación `raw/` e `interim/`, `kaggle` como extra opcional, Python 3.12 + `uv.lock`, revisor con terminal limitada. | f1a1ee4, b157c9b, 850c7f3, 7142462, c6251a8 |
| 1.3 | `sql/01-03` + `demandcast.features.cargar_duckdb`: carga en DuckDB, unpivot y `sales_daily` con recorte previo al lanzamiento. | fbb5a69 |
| 1.4 | `sql/04_ventas_eda.sql` (corte y `store_closed`), `sql/10-19` (10 consultas de análisis), `demandcast.features.consultas_analisis` y tests con mini-dataset. | 3b8bc41 |
| 1.5 | `notebooks/01_exploracion.ipynb` (10 secciones + resumen, con salidas), grupo `notebooks` (jupyter, matplotlib), `nbclient` en dev y test `datos_reales` del notebook. Cierra la fase 1. | 26f4bee, aa76beb |
| 2.1 | `demandcast.evaluation.backtesting`: ventanas W1-W4, `resolve_window_dates` (valida tramo completo de 29 días), `split_window`/`split_by_origin` (historia ≤ origen, reales 28 días). 22 tests con mini-dataset y base real. | 8f95542, 3dd2eeb, 4969c7d (auditoría) |
| 2.2 | `demandcast.evaluation.metricas` (`global_metrics`, `metrics_by_group`, `metrics_by_class`) y `evaluation/fechas.py`. Métricas estrictas tras la auditoría: real sin predicción y forecast/sales NaN dan error, fila `sin_clase`, fechas normalizadas antes de validar duplicados, identificadores en inglés. 21 tests de métricas + 6 de fechas. Sin pasar por el agente Revisor, por indicación del usuario (verificado con auditoría del usuario, tests de mutación y humo con datos reales). | 737caa3, aca9845 |
| 2.3 | `demandcast.models.baselines`: naive, naive estacional 7 y media móvil 28 (D1), `Protocol` `Forecaster`, salida `[id, date, forecast, is_fallback]`, fallback D2, error si la historia pasa del origen. Vectorizado sobre los últimos 28 días (~1,2 s por baseline en W4). 15 tests. Implementado por Claude Sonnet 5.5; revisado por el usuario con Claude Opus (cálculos contrastados con datos reales), sin agente Revisor. | 181194a |
| 2.4 | `sql/20_clase_por_serie.sql` (D7) y `demandcast.evaluation.ejecutar_backtesting` (`load_demand_classes`, `run_backtest`, `summarize`, `save_results`, `main`): métricas global, sin fallback (D2), por cat_id, dept_id y clase; media de las 4 WAPE (D4); parquet con DuckDB (D5). `ANALYSIS_PATTERN` restringido a 10-19. Mini-dataset de tests en `tests/mini_dataset.py`. 12 tests. ~28 s con la base real. Implementado por Claude Sonnet 5.5; revisado por el usuario con Claude Opus (WAPE recalculada en SQL de forma independiente: coincide), sin agente Revisor. | a91b9d8, ef24746 |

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
| 2026-11-20 | **D1**: grupo opcional `notebooks = [jupyter, matplotlib]` (estático, se ve en GitHub); `nbclient` en dev. Descartado plotly (GitHub no lo renderiza). |
| 2026-11-20 | **D2**: notebook commiteado **con salidas** (tablas `head()` si son largas, sin datos sensibles). |
| 2026-11-20 | **D3**: test `datos_reales` que ejecuta el notebook en memoria con `nbclient`, skip sin DB. |
| 2026-11-20 | **Diario técnico personal**: `docs/diario/DIARIO_TECNICO.md`, fuera del repo del proyecto (`docs/diario/` en `.gitignore`); `docs/diario/` es un repo privado propio (`JLCorchero/DemandCast1-diario`) para sincronizarlo entre Mac y Windows. Ya eliminado también del historial de Git (git filter-repo + push forzado, 2026-11-20). |
| 2026-11-20 | **Fase 2 D1**: media móvil de **28 días** (un solo baseline; MA7 descartada por solaparse con el naive estacional). |
| 2026-11-20 | **Fase 2 D2**: series sin historia suficiente → media de los días disponibles, 0 si no hay ninguno; marcadas en resultados y WAPE con/sin ellas. El split no rellena ni filtra: el fallback es de los baselines. |
| 2026-11-20 | **Fase 2 D3**: los 5 días de tienda cerrada (25/12 de 2011-2015) no caen en ventanas ni en la historia de 28 días (verificado). Sin tratamiento en fase 2; anotar para fase 3: los alcanzan **lags ≥ 56 y medias móviles sobre el lag 28** (p. ej. para predecir el 01/02, el lag 28 es el 04/01 y su ventana de 28 días incluye el 25/12/2015). |
| 2026-11-20 | **Fase 2 D4**: WAPE por ventana (todas las series × días) y **media de las 4 WAPE** como cifra principal, no la combinada. |
| 2026-11-20 | **Fase 2 D5**: predicciones y métricas en **parquet escrito con DuckDB** (COPY, sin pyarrow) en `data/interim/backtesting/`. MLflow entra en fase 3. |
| 2026-11-20 | **Fase 2 D6**: métricas solo sobre (id, fecha) con real observado, con regla **asimétrica** (precisada en la auditoría del 2.2, ver más abajo): los días sin real no se evalúan, pero **todo real debe tener predicción** (join left desde los reales; si falta alguna o hay forecast NaN, ValueError). La serie lanzada a mitad de horizonte (FOODS_3_595 en W1, 16 días) queda marcada; sin ceros pre-lanzamiento inventados ni exclusiones. |
| 2026-11-20 | **Fase 2 D7**: el mapeo id → clase ADI/CV² para el runner saldrá de una **consulta auxiliar nueva `sql/20_clase_por_serie.sql`** (misma fórmula que la 16, sobre `sales_eda`, sin fuga). No se modifican las 10 consultas aprobadas ni el notebook. Pendiente de implementar en el 2.4. |
| 2026-11-20 | **Auditoría del usuario (2.1/2.2)**: tipo de fecha único `datetime64[ns]`; columnas mínimas en el split; `_split_by_origin` privada; simplificación de ventanas y validación; tests sin duplicidades. Aplicada en 4969c7d. |
| 2026-11-20 | **Auditoría del 2.2 (usuario)**: D6 es asimétrica: se evalúan los días con real, pero **todo real debe tener predicción** (error si falta); forecast NaN = error; identificadores en inglés (`global_metrics`, `predictions`, `actuals`); ids sin clase ADI/CV² en una fila `sin_clase`; fechas normalizadas antes de validar duplicados; una sola función de normalización (`fechas.py`). Aplicada en aca9845, sin subagentes por indicación del usuario. |
| 2026-11-20 | Pausa tras el 2.2 (levantada el mismo día al cerrar el bloque). |
| 2026-11-20 | **Interfaz de previsión (2.3)**: `predict(history, ids, origin, horizon=28) -> [id, date, forecast, is_fallback]`. Amplía la aprobada `predict(history, horizon)`: sin `ids` no se pueden predecir las series sin historia (FOODS_3_595 en W1) que D2 y D6 exigen. Los `ids` son el catálogo de la ventana (ids de los reales), no ventas futuras. LightGBM la reutilizará. |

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
- Hallazgos de la EDA (detalle en el diario, bloques 1.4 y 1.5): el 39,44 % de los productos
  hace el 80 % de los ingresos; SNAP +11,98 % en FOODS (+4,06-4,71 % en el resto); los eventos
  bajan las ventas (salvo Sporting en FOODS, +1,7 %); 58-87 % de series intermitentes;
  337 series acaban con ≥ 28 días sin ventas (FOODS 175, HOUSEHOLD 111, HOBBIES 51);
  3 series de FOODS tienen < 56 días de historia (mínimo 16).
- **Fin de semana, con matiz** (no usar un "+25-34 %" genérico): sábado +24,8-27,6 %;
  domingo +28,6 % en FOODS y +34,1 % en HOUSEHOLD, pero solo **+10,4 % en HOBBIES**.
- Precio: 60,27-74,23 % de las series cambian de precio (mediana del cambio 6,44-7,76 %;
  3.558 subidas vs 2.372 bajadas). 1.844 series lanzadas tras el primer día; 31 con < 365 días.
- Splits del backtesting (verificados por el revisor contra la base real):
  - W1: historia 4.446.791 filas / 3.048 series (= `sales_eda`); reales 85.360 / 3.049 / 28 fechas.
    Única serie nueva: `FOODS_3_595_CA_1_evaluation`, lanzada 2016-02-13, 16 días de reales.
  - W2-W4: reales 85.372 = 3.049 × 28. Historias 4.532.151 / 4.617.523 / 4.702.895; tras W4,
    total `sales_daily` = 4.788.267. Cada historia = la anterior + sus reales (expansiva exacta).

## 5. Entorno y comandos

```bash
export PATH="$HOME/.local/bin:$PATH"                  # uv está en ~/.local/bin
uv sync --all-extras                                  # .venv con Python 3.12.16 (incluye notebooks)
uv run python data/descargar_m5.py                    # descarga (token en ~/.kaggle/kaggle.json) y filtra
uv run python -m demandcast.features.cargar_duckdb    # construye data/demandcast.duckdb (~20 s)
uv run python -m demandcast.features.consultas_analisis  # imprime las 10 consultas de análisis
uv run python -m demandcast.evaluation.ejecutar_backtesting  # backtesting de baselines (~30 s)
uv run jupyter nbconvert --to notebook --execute --inplace notebooks/01_exploracion.ipynb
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
- Al re-ejecutar el notebook, DuckDB 2.0 detecta el kernel de IPython y cuela un output de
  barra de progreso (widget `FloatProgress`). El notebook lo evita con
  `con.execute("SET enable_progress_bar = false")` tras abrir la conexión; repetirlo en
  cualquier notebook nuevo que use DuckDB.
- El notebook resuelve la raíz del repo subiendo directorios (nbconvert ejecuta con cwd en
  `notebooks/`). No usar rutas absolutas de la máquina.
- Backtesting (tras la auditoría, commit 4969c7d): la entrada pública es `split_window`
  (valida contra el calendario); `_split_by_origin` es PRIVADA y sin validar (solo tests).
  El runner del 2.4 debe usar exclusivamente `BACKTEST_WINDOWS`. `BacktestWindow` guarda
  solo name y origin_d (horizonte derivado con HORIZON_DAYS=28). `resolve_window_dates`
  valida anclas consecutivas + tramo completo de 29 días y nombra los días que falten.
- **Contrato de fecha: `datetime64[ns]` de punta a punta.** `normalize_dates` (`fechas.py`) es
  la única función que lo fija; el split y las métricas la usan. En pandas 3.1, `date` de
  Python vs `datetime64` compara/une **en silencio mal** (False o merge vacío): nunca mezclar
  tipos; hay tests que lo vigilan. Las métricas normalizan ANTES de buscar duplicados.
- **Columnas del split**: por defecto `MINIMUM_COLUMNS = (id, date, sales, cat_id, dept_id)`;
  más columnas con `columns=` (validadas con isidentifier, sin duplicados; contrato
  id/date/sales obligatorio). cat_id/dept_id van en el mínimo porque metrics_by_group
  los lee de reales. Fase 3 (LightGBM) pedirá precio/calendario con `columns=`.
- **Rendimiento W4 con base real** (auditoría → corrección): split 27,0 s caliente (40 frío)
  → **10,25 s**; historia 2,719 GB → **0,956 GB** (−65 %); pico RSS 3,5 GB → **1,76 GB**.
- **API de métricas** (para el runner): `global_metrics(predictions, actuals) -> Series[wape,mae,rmse]`;
  `metrics_by_group(predictions, actuals, group_column) -> DataFrame[n_obs,wape,mae,rmse]`;
  `metrics_by_class(predictions, actuals, classes: Series indexada por id)`.
  predictions=[id,date,forecast], actuals=[id,date,sales(+cat_id,dept_id)].
  - **D6 estricta**: se evalúan solo los días con real; las predicciones sin real se ignoran,
    pero un real SIN predicción es `ValueError` (con ejemplos). `forecast` o `sales` NaN y
    etiquetas de grupo NaN también son `ValueError`. Columnas ausentes, claves (id,date)
    duplicadas (tras normalizar fechas) e ids duplicados en `classes` → `ValueError`.
  - WAPE NaN si Σy=0; sin ningún real → tres NaN y resultado por grupo vacío con sus columnas.
  - Los ids que `classes` no conoce forman la fila **`sin_clase`** (p. ej. FOODS_3_595 en W1):
    Σ n_obs siempre = total evaluado (85.360 en W1).
  - **Consecuencia para el 2.3**: los baselines deben devolver predicción para TODO (id, date)
    de los reales, también las series sin historia (D2: media de lo disponible, 0 si nada).
    Humo en W1: un naive que ignora FOODS_3_595 falla con error nombrando sus 16 días.
- **API de baselines** (para el runner): `for model in BASELINES: model.predict(history,
  actuals["id"].unique(), origin)`, con `origin` de `resolve_window_dates(con, window).origin`.
  Salida `[id, date, forecast, is_fallback]` (date datetime64[ns], forecast float sin NaN);
  `global_metrics` ignora la columna extra. `is_fallback` = menos historia de la necesaria
  (1/7/28 días); sirve para el WAPE con y sin series marcadas (D2). En W1 marcan 1, 1 y 2
  series. Historia con fechas > origen → `ValueError`.
- **Runner (2.4)**: `metrics.parquet` en formato largo `[model, backtest_window, scope, group,
  n_obs, wape, mae, rmse]` con scopes `global`, `global_without_fallback`, `cat_id`, `dept_id`
  y `demand_class` (con `sin_clase`); `predictions.parquet` = `[model, backtest_window, id, date,
  forecast, is_fallback]` con TODO el horizonte (también días sin real). La columna se llama
  `backtest_window` porque `window` es palabra reservada en DuckDB. Σ n_obs por scope = reales
  de la ventana (verificado). `summarize` añade la fila `backtest_window="media"`.
- `sql/20` repite la fórmula de la 16 a propósito (la 16 devuelve agregados); un test compara
  ambas. Las consultas de análisis son SOLO 10-19 (`ANALYSIS_PATTERN = "1[0-9]_*.sql"`); 20+
  son auxiliares. Los helpers del mini-dataset viven en `tests/mini_dataset.py`.

## 6. Próximos pasos (propuesta, pendiente de aprobación)

- **Fase 2, bloques restantes** (decisiones D1-D7 e interfaz de previsión aprobadas, ver sección 3):
  1. **2.5 Resultados**: tabla final en MEMORY.md y diario (por modelo, ventana, categoría y
     clase ADI/CV², con la fila `sin_clase`). Solo describir; el análisis de cuándo gana el
     naive estacional es fase 4.
- Al empezar la fase 3: añadir `lightgbm` (y `scikit-learn` si se usa su API sklearn) con
  `uv add` y comprobar `import lightgbm` en el `.venv` del proyecto. Recordar D3: los días de
  tienda cerrada (25/12/2015) los alcanzan lags ≥ 56 y medias móviles sobre el lag 28 en W1.
