# MEMORY — DemandCast

Documento de traspaso: lo mínimo para retomar el proyecto sin contexto previo. Lo mantiene el
Arquitecto al cerrar cada bloque (flujo en `AGENTS.md`). El detalle de cada bloque y las
preguntas de entrevista están en el diario privado (`docs/diario/`); los encargos, en `docs/tareas/`.

**Última actualización:** 2026-11-23, tras cerrar el bloque 5.1 (features del futuro). Fase 5 en curso
(diseño en `docs/superpowers/specs/2026-11-22-fase5-design.md`); siguiente: implementar la 5.2 (encargo publicado).

---

## 1. Estado actual

- **Fases 1-4 CERRADAS** (1.1–1.5, 2.1–2.5, 3.1–3.6, 4.1–4.5, 4.3b). Fase 5 en curso: 5.1 cerrada.
- `evaluation.informe_comun`: formato, rutas, nombres de modelo (desde los `.name` de las clases),
  `evaluation_connection` (unión previsión + real con D6) y `run_report_main`; lo usan los 6 informes.
- `data/demandcast.duckdb`: `sales_daily` (todo el periodo) y `sales_eda` (hasta el corte).
  Consultas de análisis `sql/10-19` y notebook `notebooks/01_exploracion.ipynb` (con salidas).
- Fase 2 en código:
  - `evaluation.backtesting`: ventanas W1-W4 y `split_window` (sin fuga).
  - `evaluation.fechas`: `normalize_dates`, único punto que fija el tipo de fecha.
  - `evaluation.metricas`: `global_metrics`, `metrics_by_group`, `metrics_by_class` (estrictas).
  - `models.baselines`: `Naive`, `SeasonalNaive7`, `MovingAverage28` (tupla `BASELINES`).
  - `evaluation.ejecutar_backtesting`: runner; resultados en
    `data/interim/backtesting/{predictions,metrics}.parquet` (fuera de Git).
  - `evaluation.informe_baselines`: genera `docs/resultados/baselines.md` (commiteado).
- `evaluation.analisis_naive_estacional` + `sql/22_perfil_series.sql` → `docs/resultados/naive_estacional.md`.
- `evaluation.coste` (supuestos C1-C2 y `daily_cost`) + `evaluation.informe_coste` →
  `docs/resultados/coste.md` (generado en Windows).
- `models.quantile_models` (`LightGBMQuantileForecaster`, `EmpiricalQuantileBaseline`),
  `evaluation.intervalos` (posproceso, CQR, métricas), `evaluation.ejecutar_cuantiles` (runner W0-W4,
  ~24 min en Windows, ~50 en el Mac → `data/interim/backtesting/quantile_predictions.parquet`, brutos; pide `sell_price` en el split) e
  `evaluation.informe_intervalos` → `docs/resultados/intervalos.md` (generado en Windows).
- `evaluation.bootstrap` + `evaluation.informe_bootstrap` → `docs/resultados/bootstrap.md` (~11 s).
- `future_features` (`sql/05_dias_futuros.sql` + `sql/06_features.sql`) y
  `features_origen.build_future_dataset`: conjunto de la previsión real (origen d_1941, h 1-28).
- ruff check + ruff format --check limpios; pytest en verde: **375 tests** (los `datos_reales`
  se omiten si no hay base).
- **Resultados de los baselines** (`docs/resultados/baselines.md`), media de las 4 WAPE:
  media móvil 28 **0,748** · naive estacional 7 0,875 · naive 1,034. La media móvil gana en las
  4 ventanas y en todas las categorías, departamentos y clases (mejor: `smooth` 0,486; peor:
  HOBBIES_2 1,405). Sin las series con fallback no cambia nada a 3 decimales (≤ 44 obs. de 85.360).

## 2. Bloques cerrados

| Bloque | Qué dejó | Commits |
|---|---|---|
| 1.1 | Esqueleto del repo, `pyproject.toml`, `.gitignore`. | 7ec73ec |
| 1.2 | `data/descargar_m5.py`: descarga y filtrado a CA_1 + 3 categorías. | fecc1b1, 7172665 |
| 1.2b | src layout, ventas de `evaluation`, `raw/` e `interim/`, extra `datos`, Python 3.12 + `uv.lock`. | f1a1ee4, b157c9b, 850c7f3, 7142462, c6251a8 |
| 1.3 | `sql/01-03` + `features.cargar_duckdb`: carga, unpivot y `sales_daily` recortada. | fbb5a69 |
| 1.4 | `sql/04` (`sales_eda`, `store_closed`), `sql/10-19` y `features.consultas_analisis`. | 3b8bc41 |
| 1.5 | Notebook de exploración con salidas y su test. Cierra la fase 1. | 26f4bee, aa76beb |
| 2.1 | `evaluation.backtesting`: ventanas, validación del calendario y splits. | 8f95542, 3dd2eeb, 4969c7d |
| 2.2 | `evaluation.metricas` y `evaluation.fechas` (métricas estrictas). | 737caa3, aca9845 |
| 2.3 | `models.baselines` con interfaz común y fallback D2. | 181194a |
| 2.4 | `sql/20` y `evaluation.ejecutar_backtesting` (parquet, resumen D4). | a91b9d8, ef24746 |
| 2.5 | `evaluation.informe_baselines` y `docs/resultados/baselines.md`. Cierra la fase 2. Primera tarea del flujo Arquitecto/Ejecutor (`docs/tareas/2.5.md`). | e9cc7eb, 06f8872 |
| 3.1 | `sql/05_features.sql` → `features_daily` (lags ≥ 28, medias y desviación sobre el lag 28, precio, calendario, antigüedad, `store_closed`). | c6e2eba, 2c1ec42 |
| 3.2 | `models.lightgbm_model.LightGBMForecaster` (lags ≥ 28, Tweedie, reentreno por origen). W1: WAPE 0,761, **no bate** a la media móvil 28 (0,747). | 60bafd9, 4ed74fc |
| 3.3 | `sql/21_features_origen.sql` + `features.features_origen` (`build_origin_dataset`, `training_origins`): filas (origen, serie, h) con features hasta el origen. W1 + 52 orígenes: 4,5 M filas, 14 s, 721 MB. Reabierta: tests de no-fuga multi-origen y cifras a mano del origen 42 (verificados con mutaciones). | 8f068e2, 94487c2, 2733ffc, c23da92 |
| 3.4 | `models.lightgbm_direct.LightGBMDirectForecaster` (`lightgbm_direct`): reentreno por origen con 52 orígenes de `build_origin_dataset`, `h` como feature; `lightgbm_model` pasa a `name = "lightgbm_lag28"`. **W1: WAPE 0,735, bate a la media móvil 28 (0,747) en las 4 semanas**; gana en el 52 % de las series. | 14223c8, 8d74001 |
| 3.5 | `evaluation.registro_mlflow` (MLflow local, un run por modelo) y runner con los 5 modelos (`--models`, `--no-mlflow`, fusión de parquet); `informe_baselines` filtra a los baselines. **Media de las 4 WAPE: `lightgbm_direct` 0,725 · `lightgbm_lag28` 0,743 · media móvil 28 0,748** (el directo gana en W1-W4). | 15ab0b8, d61d9aa, 746b85a, 5a9b046 |
| 3.6 | `evaluation.informe_modelos` → `docs/resultados/modelos.md` (commiteado): 5 modelos, mejora frente a la media móvil, WAPE por semana, grupos, % de series ganadas, sesgo e importancias (de MLflow, `registro_mlflow.load_feature_importance`). Cierra la fase 3. | 31bad70, 8e267e9, b13d68f |
| 4.1 | `sql/22_perfil_series.sql` (perfil por serie desde `sales_eda`: nivel, ceros, ε² semanal, tendencia) + `evaluation.analisis_naive_estacional` → `docs/resultados/naive_estacional.md`. El naive estacional gana en el 23 % de las series frente a la media móvil, **por los ceros** (el pronóstico 0 también gana en el 91,5 % de ellas), no por el patrón semanal; ahorra solo el 1,8 % del error. Correcciones de la revisión aplicadas por el Arquitecto. | 720ff51, 9d15c21, 193b7b6 |
| 4.2 | `evaluation.coste` + `evaluation.informe_coste` → `docs/resultados/coste.md`. Coste medio por ventana: `lightgbm_direct` **64.652 €**, media móvil 28 66.825 € (**ahorro 2.173 €, 3,3 %**, 4/4 ventanas); rotura ≈ 85 % del coste; el ganador no cambia con cocientes 1-10 (C4). Ejecutor: Claude Sonnet 5.5 (subagente). | 673555e, b744672, 6228f4f, 37858cd |
| 4.3 | LightGBM cuantílico (7 cuantiles) + baseline empírico, CQR por categoría con el origen anterior → `docs/resultados/intervalos.md`. **Pedido por cuantil τ_c: 44.797 € por ventana (−30,7 % frente a `lightgbm_direct`, −33,0 % frente a la media móvil)**, 4/4. Cobertura continua 87,2 % (80 %) / 96,3 % (95 %): sobrecobertura por la masa en 0 (53,6 % de ceros; `smooth` 82,9 %); CQR con Q̂ = 0. Pinball +8 % frente al baseline. Dos fallos de diseño del Arquitecto corregidos en revisión (redondeo floor/ceil; límites ≈ 1e-22). | 2321d82, 71c5041, eb84282, 3c48ea3, edb4f1c, 8c7f9cb |
| 4.4 | `evaluation.bootstrap` + `informe_bootstrap` → `docs/resultados/bootstrap.md` (pareado, series + bloques semanales, 10.000, IC 95 %). **Mejora real**: directo − media móvil Δ WAPE −0,023 [−0,027; −0,019], 2.173 € [1.647; 2.780]; pedido cuantílico − directo 19.854 € [18.646; 21.098]. lag28 − media móvil: WAPE **no concluyente**, € real. | 9f5c6e9, de8cbbe, 8da26bc |
| 4.5 | Refactor sin cambios de resultados: `evaluation.informe_comun` (formato, rutas, nombres de modelo, unión con D6 en los 6 informes, `main` común), MLflow sin duplicar, ayudantes de tests. Informes idénticos byte a byte (contrastado con worktree previo). Líneas: `src/` +71, `tests/` +364 (la estimación de −470 del Arquitecto era errónea). Cierra la fase 4. | a8a04b0, b0db149, bffc78c |
| 4.3b | Arreglo: `ejecutar_cuantiles` pide `sell_price` en el split (`QUANTILE_SPLIT_COLUMNS`); fallaba en `run_metrics` desde `edb4f1c`. `tests/test_ejecutar_cuantiles.py` (4 tests: `run_quantiles` → `run_metrics` → `main` con MLflow). Ejecución real en el Mac: 50 min, parquet idéntico al previo, runs de MLflow registrados. Ejecutor: Claude Sonnet 5.5 (subagente). | cdc6dd8, 07fde34 |
| 5.1 | Features del futuro: `sql/05_dias_futuros.sql` (`future_days`, esqueleto) + `sql/06_features.sql` (antes `05_features.sql`; covariables una sola vez sobre historia + futuro → `features_daily` idéntica y `future_features`, 85.372 filas) + `sql/21` con vista `target_days` + `build_future_dataset`. Ejecutor: Claude Sonnet 5.5 (subagente; el intento de OpenCode se descartó). Correcciones menores del Arquitecto. | 815ba85, 2f51302, aa51db4 |

## 3. Decisiones aprobadas por el usuario (no reabrir sin consultarle)

**Proyecto**
- Subconjunto: tienda **CA_1**, categorías **FOODS, HOUSEHOLD, HOBBIES**; ventas de
  `sales_train_evaluation.csv` (d_1..d_1941).
- src layout (`demandcast.*`), **Python 3.12 + uv** con `uv.lock`, DuckDB en archivo persistente.
- Recorte: cada serie empieza en su primera semana con precio en CA_1.
- Todo en español; identificadores en inglés. Sin mini-retos.
- **Flujo de trabajo (2026-11-20)**: Arquitecto (Claude Opus) planifica, diseña y revisa;
  Ejecutor (OpenCode, cualquier modelo) implementa y hace push; el repo es la capa de
  comunicación (`docs/tareas/`); decisiones críticas y dudas, siempre al usuario.
- Diario técnico privado en `docs/diario/` (repo `JLCorchero/DemandCast1-diario`, ignorado por
  el proyecto y eliminado del historial). Los encargos de `docs/tareas/` sí van en el proyecto.

**Fase 1**
- Corte de la EDA en **2016-01-31 (d_1829)** (`EDA_CUTOFF`): la EDA no mira las ventanas.
- 10 preguntas de análisis (`sql/10-19`). Notebook con matplotlib, commiteado con salidas y
  ejecutado por un test con `nbclient`.

**Fase 2**
- **Ventanas**: 4 de 28 días con origen móvil e historia expansiva: d_1830-1857, 1858-1885,
  1886-1913, 1914-1941.
- **D1**: baselines naive, naive estacional 7 y media móvil **28**.
- **D2**: serie sin historia suficiente → media de los días disponibles, 0 si no hay ninguno;
  marcada (`is_fallback`) y WAPE con y sin ellas.
- **D3**: los 5 días de tienda cerrada (25/12) no afectan a la fase 2. **Para la fase 3**: los
  alcanzan los lags ≥ 56 y las medias móviles sobre el lag 28 en W1.
- **D4**: cifra principal = **media de las 4 WAPE** por ventana, no la WAPE combinada.
- **D5**: resultados en parquet escrito con DuckDB (`COPY`, sin pyarrow). MLflow desde la 3.5.
- **D6 (asimétrica)**: solo se evalúan los días con real, pero **todo real debe tener
  predicción**; si falta o hay NaN → `ValueError`.
- **D7**: mapeo id → clase ADI/CV² con `sql/20` (misma fórmula que la 16).
- **Interfaz de previsión**: `predict(history, ids, origin, horizon=28) -> [id, date, forecast,
  is_fallback]`; `ids` = catálogo de la ventana (ids de los reales). LightGBM la reutilizará.

**Fase 3** (aprobadas el 2026-11-20)
- ~~Horizonte: un solo modelo con features de lag ≥ 28 días~~ → **reabierta y sustituida**: con
  lags ≥ 28 LightGBM perdía en W1 (0,761 frente a 0,747), sobre todo en la semana 1, porque no ve
  las 4 semanas previas al origen. **Nueva decisión (2026-11-20): features calculadas desde el
  origen** (ventas hasta el origen) **+ día del horizonte `h` como feature**, un solo modelo directo
  (sin recursión) entrenado con varios orígenes pasados cuyos objetivos caen en o antes del origen.
  `features_daily` se mantiene para las covariables del día objetivo y para el modelo
  `lightgbm_lag28`, que queda como comparación.
- **Covariables futuras conocidas**: precio (y su cambio) y calendario/eventos/SNAP del día
  predicho se pueden usar (la tienda los fija de antemano, como en M5).
- **Tienda cerrada (D3)**: esos días no son filas de entrenamiento y en lags/medias móviles sus
  ventas cuentan como NULL.
- **Hiperparámetros fijos y razonables** (Tweedie, sin ajuste sobre W1-W4); ajuste fino solo si
  sobra tiempo y en una ventana anterior a W1.
- Por defecto del Arquitecto (sin objeción del usuario): modelo **global** único, objetivo
  Tweedie, features en SQL (DuckDB), MLflow local en `mlruns/`.

**Fase 4** (aprobadas el 2026-11-21)
- **4.1**: análisis por serie del naive estacional frente a la media móvil 28 y `lightgbm_direct`
  (error = Σ|e| de las 4 ventanas; gana si es estrictamente menor; perfil solo con `sales_eda`).
- **Coste de negocio (C1-C4)**:
  - **C1 rotura** (previsión < real): cada unidad que falta cuesta el margen bruto × `sell_price`
    del día: FOODS 30 %, HOUSEHOLD 35 %, HOBBIES 40 %.
  - **C2 sobrestock** (previsión > real): cada unidad sobrante cuesta merma + almacenaje = % del
    `sell_price` del día: FOODS 10 %, HOUSEHOLD 3 %, HOBBIES 3 %.
  - **C3 granularidad diaria**: coste = c_rotura × max(y − ŷ, 0) + c_sobra × max(ŷ − y, 0) por día
    y serie (reposición diaria; los errores no se compensan entre días). Solo días con real (D6).
  - **C4 sensibilidad**: repetir con varios cocientes rotura/sobra y ver si cambia el ranking.
- **Intervalos y pedido (I1-I6, aprobadas el 2026-11-22; encargo `docs/tareas/4.3.md`)**:
  - **I1 método**: LightGBM cuantílico (mismas features y orígenes que `lightgbm_direct`) +
    reordenación de cuantiles + **calibración conformal CQR por categoría** con las previsiones
    del origen anterior (O − 28; W0 = origen de W1 − 28, solo para calibrar).
    **Revisado el 2026-11-22**: intervalos y CQR sobre cuantiles **continuos** (floor/ceil inflaba
    la cobertura del 78,8 % al 95,5 % y dejaba CQR inerte); los enteros solo como tabla
    "operativa". Pedido: regla de redondeo (`ceil` o al más cercano) **elegida en W0**, aplicada
    después de CQR.
  - **I2 niveles**: 80 % (0,10-0,90) y 95 % (0,025-0,975).
  - **I3 métricas**: cobertura (extremos incluidos), ancho medio y pinball por cuantil; media de las
    4 ventanas.
  - **I4 pedido por cuantil** en el mismo bloque: τ_c = margen / (margen + tasa) (FOODS 0,75,
    HOUSEHOLD 0,921, HOBBIES 0,930), coste C3 frente a la previsión de media.
  - **I5** (del Arquitecto): baseline cuantil empírico de 56 días; sin MAPIE (CQR a mano).
  - **I6**: sin ajuste de hiperparámetros ni CQR por h o por serie.
- **Bootstrap (B1-B4, aprobadas el 2026-11-22; encargo `docs/tareas/4.4.md`)**, siempre pareado:
  - **B1 unidad**: series completas (cifra principal, WAPE media D4) + bloques semanales (16
    semanas, contraste; WAPE agregada).
  - **B2 métricas**: diferencia de WAPE y ahorro en € (C3).
  - **B3 parejas**: `lightgbm_direct` − media móvil 28, `lightgbm_lag28` − media móvil 28 (WAPE y
    €), pedido cuantílico calibrado − `lightgbm_direct` (solo €).
  - **B4**: 10.000 remuestreos, semilla 42, IC 95 % percentil, % de remuestreos ganados.

**Fase 5** (aprobadas el 2026-11-22; diseño completo en
`docs/superpowers/specs/2026-11-22-fase5-design.md`)
- **F1**: previsión del **futuro real** (origen d_1941, días d_1942-d_1969, 3.049 series) con
  **inferencia real**: un script offline entrena y guarda artefactos pequeños (boosters de media y
  cuantiles, desplazamientos CQR calibrados con W4, features del futuro); la API los carga y hace
  `predict` por petición, **sin DuckDB**. Devuelve **media, intervalo del 80 % y pedido
  recomendado** (τ_c calibrado y redondeado como en la 4.3). Descartados: tabla precalculada,
  servir el backtesting, solo media.
- **F2**: SHAP (TreeExplainer) sobre `lightgbm_direct` final: `docs/resultados/shap.md` global +
  desglose por producto.
- **F3**: demo Streamlit por producto (historia, previsión con banda 80 %, pedido, SHAP; pestaña de
  backtesting) que **llama a la API**.
- ~~**F4**: la 5.2 se ejecuta en el PC con Windows~~ → **cambiada el 2026-11-23: la 5.2 se ejecuta en
  el Mac** (tiempos reales de MLflow en el Mac: `lightgbm_direct` ~1,7 min por origen, 7 cuantílicos
  ~10 min por origen; total estimado ~25 min, no ~1 h).
- **F5 (2026-11-23)**: la calibración CQR de la previsión final usa los cuantiles de W4 (origen
  d_1913, el anterior, I1) **recalculados por el propio script de la 5.2**, sin leer el parquet de la
  4.3: el entrenamiento final es autónomo y reproducible solo con la base.
- Restricción: las features del futuro no pueden cambiar `sales_daily`/`features_daily` ni ningún
  resultado del backtesting. M5 trae calendario y precios hasta d_1969 para las 3.049 series
  (verificado: semana Walmart 11621).

## 4. Datos (cifras verificadas)

- `sales_daily`: **4.788.267 filas**, 3.049 series (FOODS 1.437, HOUSEHOLD 1.047, HOBBIES 565),
  2011-01-29 a 2016-05-22, sin duplicados ni precios nulos, sin huecos tras el lanzamiento.
- `sales_eda`: 4.446.791 filas, 3.048 series (FOODS_3_595 se lanza el 2016-02-13, tras el corte).
- EDA: 39,4 % de los productos = 80 % de los ingresos; 58-87 % de series intermitentes;
  SNAP +12 % en FOODS; sábado +25-28 %, domingo +29 % FOODS / +34 % HOUSEHOLD / +10 % HOBBIES;
  337 series acaban con ≥ 28 días sin ventas; 3 series con < 56 días de historia.
- Splits: reales W1 = 85.360 (FOODS_3_595 aporta 16 días); W2-W4 = 85.372 = 3.049 × 28.

## 5. Entorno y comandos

```bash
uv sync --all-extras                                         # .venv con Python 3.12
uv run kaggle auth login                                     # OAuth de Kaggle (una vez por equipo)
uv run python data/descargar_m5.py                           # descarga y filtra
uv run python -m demandcast.features.cargar_duckdb           # construye la base con features y future_features (~35 s; 471 MB)
uv run python -m demandcast.features.consultas_analisis      # 10 consultas de análisis
uv run python -m demandcast.evaluation.ejecutar_backtesting  # 5 modelos × 4 ventanas + MLflow (~14 min)
#   --models naive lightgbm_direct ...  relanza solo esos (fusiona los parquet) · --no-mlflow
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db  # ver los runs
uv run python -m demandcast.evaluation.informe_baselines     # regenera docs/resultados/baselines.md
uv run python -m demandcast.evaluation.informe_modelos       # regenera docs/resultados/modelos.md (lee MLflow)
uv run python -m demandcast.evaluation.analisis_naive_estacional  # docs/resultados/naive_estacional.md
uv run python -m demandcast.evaluation.informe_coste         # docs/resultados/coste.md
uv run python -m demandcast.evaluation.ejecutar_cuantiles    # 2 modelos cuantílicos × W0-W4 + MLflow (~24 min en Windows, ~50 en el Mac)
uv run python -m demandcast.evaluation.informe_intervalos    # docs/resultados/intervalos.md
uv run python -m demandcast.evaluation.informe_bootstrap     # docs/resultados/bootstrap.md (~11 s)
uv run ruff check . && uv run ruff format --check . && uv run pytest
```

Dos equipos: Mac Intel y PC con Windows 11; se sincronizan por GitHub (`git pull` al empezar,
`git push` al terminar), en los dos repos (proyecto y `docs/diario`). Hasta el 2026-11-21 todo se
hizo en el Mac; **el 2026-11-22 es el primer día en Windows** (clon sin entorno ni datos). Datos, base, parquet y `mlruns/` NO están en Git: en un equipo
nuevo hay que regenerarlos, en este orden: `uv sync --all-extras` → `kaggle auth login` →
`descargar_m5.py` → `cargar_duckdb` → `ejecutar_backtesting` (~15 min; crea parquet y runs de
MLflow) → `ejecutar_cuantiles` (~24 min) → comprobar que los 6 informes no cambian los `.md`
(`git diff`): es la prueba de que el equipo reproduce los resultados (LightGBM difiere entre Mac y
Windows en el 3.er decimal y en unos euros). Los dos equipos tienen ya todos los parquet y runs de MLflow (el Mac,
desde la 4.3b: el parquet de cuantiles relanzado es idéntico al que ya tenía; `intervalos.md` se
reproduce salvo ~30 € en las filas de `lightgbm_direct`, la diferencia Mac/Windows conocida). Diario: `git clone
https://github.com/JLCorchero/DemandCast1-diario.git docs/diario`.

## 6. Contratos y avisos técnicos

- **Fechas**: `datetime64[ns]` de punta a punta vía `normalize_dates`. En pandas 3.1, mezclar
  `date` de Python y `datetime64` compara y une mal **en silencio**.
- **Split**: entrada pública `split_window(con, window, columns=MINIMUM_COLUMNS)`; usar solo
  `BACKTEST_WINDOWS`. Columnas mínimas `id, date, sales, cat_id, dept_id` (W4 ~1 GB, ~10 s);
  la fase 3 pedirá precio y calendario con `columns=`. `_split_by_origin` es privada.
- **Métricas**: entradas `predictions=[id, date, forecast]` y `actuals=[id, date, sales, ...]`.
  WAPE NaN si Σy = 0. Los ids sin clase forman la fila `sin_clase`; Σ n_obs = total evaluado.
- **Baselines**: `model.predict(history, actuals["id"].unique(), origin)`, con `origin` de
  `resolve_window_dates`. Historia con fechas > origen → `ValueError`.
- **Resultados**: `metrics.parquet` largo `[model, backtest_window, scope, group, n_obs, wape,
  mae, rmse]`, scopes `global`, `global_without_fallback`, `cat_id`, `dept_id`, `demand_class`.
  `predictions.parquet` = `[model, backtest_window, id, date, forecast, is_fallback]`.
  (`window` es palabra reservada en DuckDB: por eso `backtest_window`.)
- **SQL**: 01-09 construyen tablas, **10-19 análisis** (`ANALYSIS_PATTERN = "1[0-9]_*.sql"`),
  20+ auxiliares del backtesting. Las de análisis leen `sales_eda`, nunca `sales_daily`.
  Comprueba siempre los días M5 contra `raw_calendar`.
- **DuckDB 2.0**: sin `fetchone()` en relaciones (usar `fetchall()`); en notebooks,
  `SET enable_progress_bar = false`.
- **Comparar errores acumulados** (sumas de floats) siempre con tolerancia (`TIE_TOLERANCE = 1e-6`
  en `analisis_naive_estacional`): con `==` hay empates que dependen del orden de suma.
- **Fuerza semanal = ε²**, no η² (η² tiene sesgo ≈ (k − 1)/(n − 1) sin patrón).
- **Cuantiles de LightGBM**: devuelve ≈ 1e-22 en vez de 0; `intervalos.ZERO_TOLERANCE = 1e-6` los
  pasa a 0 antes de reordenar. Con demanda discreta y > 50 % de ceros, la cobertura no puede ser la
  nominal (el límite inferior es 0 e incluye todos los ceros): evaluar por clase de demanda.
  Comprobar siempre qué pasa con y = 0. Regla de redondeo del pedido: por modelo, elegida en W0
  (`lightgbm_quantile` → al más cercano, `floor(x + 0.5)`; empírico → `ceil` por empate).
- `informe_coste.savings_data` acepta `reference_model`; `registro_mlflow.register_value_runs`
  registra runs de métricas ya calculadas (duplica la creación del experimento: candidato de la 4.5).
- **Efecto de la mediana**: con error absoluto, prever 0 en series intermitentes "gana"; redondear la
  media móvil baja su WAPE de 0,748 a 0,727. Tenerlo presente al interpretar mejoras (4.2, cuantiles).
- `kaggle` es un extra opcional que se importa dentro de `create_kaggle_api()`.
- **`features_daily`** (`sql/06_features.sql`, la construye `cargar_duckdb`): misma clave y filas que
  `sales_daily` (4.788.267). Features: `wday, month, year, day_of_month, week_of_year, snap_ca,
  event_name_1, event_type_1, is_event, sell_price, price_change_pct` (%, vs semana Walmart
  anterior), `price_rel_max, days_since_launch, lag_28/35/42/49/56, rmean_7/28/56_lag28,
  rstd_28_lag28`. Ventanas por fecha (`RANGE`); días cerrados = NULL; NULL al inicio de la serie.
  **`sales` es el objetivo y `store_closed` solo filtra filas de entrenamiento: ninguno es feature**
  (`store_closed` usa información del propio día).
- **Conjunto desde el origen** (`build_origin_dataset(con, origins, ids=None)`, `sql/21`):
  columnas `origin, id, item_id, dept_id, cat_id, date, h, sales, store_closed` + features de
  ventas hasta el origen (`last_sales, mean_7/28/56, std_28, zero_share_28, days_since_last_sale,
  same_wday_last, same_wday_mean_4, history_days`) + covariables del día objetivo (de
  `features_daily`) + `days_since_launch`. Solo filas cuyo día objetivo existe (series lanzadas).
  `training_origins(origin, n_origins=52, step_days=7)`: el más reciente es `origin − 28`, así
  ningún objetivo de entrenamiento pasa del origen. `same_wday_last` = previsión del naive
  estacional; `mean_28` en h = 28 = media móvil 28 (verificados).
- **Futuro (5.1)**: `future_days` (`sql/05_dias_futuros.sql`, serie × día de `raw_calendar` posterior
  a `MAX(date)` de `sales_daily`) y `future_features` (`sql/06`, mismas covariables que
  `features_daily` sin lags, `sales` NULL, `store_closed` FALSE): 85.372 filas, d_1942-d_1969.
  `sql/06` calcula las covariables en la tabla temporal `covariates_all` (historia + futuro) y
  repite a propósito la detección de tienda cerrada en `features_daily` (leer de `covariates_all`
  cambia `rstd_28_lag28` en ~1e-14). `sql/21` lee los días objetivo de la vista temporal
  `target_days` (la registra el llamador). `build_future_dataset(con, ids=None)`: origen = último
  día de `sales_daily` (2016-05-22), h 1-28, mismas columnas y dtypes que `build_origin_dataset`,
  `sales` NaN. Las categóricas (`event_name_1`...) llevan las categorías de cada llamada:
  `lightgbm_direct._feature_matrix` las alinea con las del entrenamiento (hay que hacerlo siempre).
- **Tests de no-fuga**: deben construir **varios orígenes a la vez** (como el entrenamiento); con uno
  solo, el filtro `date <= MAX(origen)` de `sql/21` oculta el futuro y el test no puede fallar. En la
  revisión, verificar con mutaciones (meter una fuga en el SQL y ver que algún test falla).
- Mini-dataset de los tests en `tests/mini_dataset.py`.
- **MLflow** (extra `experimentos`, 3.18): backend SQLite en `mlruns/mlflow.db`, artefactos en
  `mlruns/artifacts` (fuera de Git). Se importa solo dentro de `registro_mlflow`. Un run por modelo
  y ejecución: métricas por ventana (`wape_W1`...), medias D4 (`wape_mean`,
  `wape_mean_without_fallback`), filas/tiempos de entrenamiento, `feature_importance.csv`,
  `metrics.csv`, tags `git_commit`/`git_dirty`. El registro va después de guardar los parquet.
  `cryptography<49` fijado en el extra: la 49+ no tiene rueda para Mac Intel.
- **Reproducción entre equipos (Windows, 2026-11-22)**: baselines idénticos; LightGBM (`seed` +
  `deterministic`) es determinista en un mismo equipo pero **no entre Mac y Windows**: difiere en
  el 3.er decimal (p. ej. RMSE de `lightgbm_lag28` 2,188 → 2,189; series ganadas en W2 1661 →
  1663). WAPE medias sin cambios (0,725 / 0,743 / 0,748). `docs/resultados/*.md` siguen siendo los
  del Mac; en Windows, la comprobación con `git diff` admite esas diferencias en LightGBM.
  Excepción: `coste.md` se generó en Windows (en el Mac, LightGBM puede variar unos euros).
- **Windows**: `uv` en `~/.local/bin` (añadirlo al PATH o reiniciar la terminal); en PowerShell 5.1
  los logs por stderr salen como `NativeCommandError` sin ser errores.
- **LightGBM en el Mac Intel** necesita `libomp` de MacPorts (ya instalado). En Windows y Linux
  no hace falta.

## 7. Próximos pasos

**Fase 3 cerrada.** Resultado (media de las 4 WAPE): `lightgbm_direct` **0,725** (−3,1 % frente a
la media móvil 28, 0,748; gana en 4/4 ventanas y en las 4 semanas del horizonte; gana en el 54 % de
las series: FOODS 59 %, HOUSEHOLD 52 %, HOBBIES 48 %). Sesgo medio Σŷ/Σy: directo 0,971, media móvil
0,969 (en W1 era 0,935: no hay infraprevisión sistemática). `item_id` es la 3.ª feature por gain
(16,5 %): posible memorización por serie.

**Fase 4 cerrada** (2026-11-22). Resultado principal: **pedir el cuantil de coste óptimo ahorra
19.854 € por ventana (−30,7 %) frente a `lightgbm_direct`**, mejora real según el bootstrap; el
directo mejora a la media móvil un 3,1 % en WAPE y 2.173 € (real). **Fase 5 planificada** (F1-F4). Al final del proyecto, pasada corta de sobreingeniería
sobre lo nuevo. Historial de la fase 4:
1. ~~Coste de negocio en €~~ → decidido (C1-C4). Aviso: con esos cocientes (3 en FOODS, ~12-13 en
   HOUSEHOLD/HOBBIES) el stock óptimo es un cuantil alto (≈ 0,75 / 0,92 / 0,93), no la media:
   enlaza con los intervalos/cuantiles.
2. ~~Intervalos de predicción~~ → hecho en la 4.3.
3. ~~Bootstrap~~ → hecho en la 4.4.
4. ~~En qué series gana el naive estacional~~ → hecho en la 4.1.
5. ~~Revisión de sobreingeniería~~ → hecha en la 4.5 (puntos 1-5; el 6, conclusiones, descartado).
   Pendiente menor: mover `DEFAULT_OUT_DIR` a un módulo de rutas cuando se toquen los runners.

**Fase 5 (en curso).** Tareas, en orden: ~~5.1 features del futuro~~ (cerrada 2026-11-23) →
**5.2** entrenamiento final + artefactos + MLflow (**en el Mac**, F4 cambiada; CQR con W4 recalculado,
F5) → **5.3** SHAP e informe → **5.4** API FastAPI (`/health`, `POST /forecast`, `GET /explain/{id}`;
puede empezar con artefactos de juguete) → **5.5** demo Streamlit → **5.6** tests y CI (GitHub
Actions). Encargo 5.2 publicado (`docs/tareas/5.2.md`) para OpenCode.
