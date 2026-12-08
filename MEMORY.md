# MEMORY — DemandCast

Documento de traspaso: lo mínimo para retomar el proyecto sin contexto previo. Lo mantiene el
Orquestador al cerrar cada bloque (protocolo SDD + TDD v2.3.1 en `AGENTS.md`). El detalle de cada bloque y las
preguntas de entrevista están en el diario privado (`docs/diario/`); los encargos, en `docs/tareas/`.

**Última actualización:** 2026-12-08, bloque 8 (API en Hugging Face Spaces) en curso; ver §7. DemandCast terminado (2026-11-30).
**Fase 6 CERRADA** (diseño en `docs/superpowers/specs/2026-11-25-fase6-design.md`): proyecto terminado. Repo **público** con licencia MIT. **Desplegado**: API en Azure, dashboard en Vercel
(https://demand-cast1.vercel.app; ver §6). Ver §7.

---

## 1. Estado actual

- **Fases 1-5 CERRADAS**; **fase 6 CERRADA** (6.1-6.5c). CI en GitHub Actions (`.github/workflows/ci.yml`) en verde.
- Docker (6.1, 6.2c): `docker/api.Dockerfile`, `docker/demo.Dockerfile` (dashboard con nginx),
  `compose.yaml`, `.dockerignore` y `docker/humo.py` (ver §6). Publicación: `docker/publicar.sh`;
  guía: `docs/despliegue.md`.
- **Dashboard (6.2c)** en `frontend/`: SPA React 19 + TypeScript + Vite 6 + Tailwind v4 + Recharts
  (sustituye a la demo Streamlit, borrada con `app/`, `demandcast.demo` y el extra `demo`).
- Base `data/demandcast.duckdb` (471 MB, fuera de Git): `sales_daily`, `sales_eda` (hasta el corte),
  `features_daily`, `future_features`. Análisis `sql/10-19` + `notebooks/01_exploracion.ipynb`.
- Código (`src/demandcast/`):
  - `evaluation`: `backtesting` (W1-W4, `split_window`), `fechas.normalize_dates`, `metricas`,
    `ejecutar_backtesting` (5 modelos → `data/interim/backtesting/{predictions,metrics}.parquet`),
    `coste`, `intervalos` (posproceso, CQR, métricas), `ejecutar_cuantiles` (W0-W4 →
    `quantile_predictions.parquet`, brutos), `bootstrap`, `registro_mlflow`, `informe_comun` y los 6
    informes → `docs/resultados/{baselines,modelos,naive_estacional,coste,intervalos,bootstrap}.md`;
    `informe_shap` → `docs/resultados/shap.md` + `shap/*.png` (desde artefactos, sin DuckDB);
    `exportar_resumen` → `docs/resultados/resumen_backtesting.json` (versionado, para la demo).
  - `models`: `baselines` (`Naive`, `SeasonalNaive7`, `MovingAverage28`), `lightgbm_model`
    (`lightgbm_lag28`), `lightgbm_direct` (`lightgbm_direct`), `quantile_models`
    (`LightGBMQuantileForecaster`, `EmpiricalQuantileBaseline`), `inferencia`, `entrenamiento_final`,
    `explicacion` (TreeSHAP nativo, `explain_from_artifacts`).
  - `api`: `app` (FastAPI, `create_app`, `lifespan`, CORS), `esquemas` (Pydantic, `response_model`),
    `servicio` (resolución de ids, aviso, respuestas, `/overview`). Ver contrato en §6.
  - `features`: `cargar_duckdb`, `consultas_analisis`, `features_origen` (`build_origin_dataset`,
    `training_origins`, `build_future_dataset`).
- Artefactos de la previsión final en `artifacts/forecast/` (65 MB, fuera de Git; ver §6).
- ruff limpio; pytest **481 tests** en verde (los `datos_reales` se omiten si no hay base; los que
  necesitan un extra opcional, si falta). Venv solo con `dev` y datos locales: 394 passed, 14 skipped.
  `npm run build` del dashboard en verde y tests de contrato con
  `node --test --experimental-strip-types src/lib/contrato.test.ts` (8, también en la CI con Node 22).

## 2. Bloques cerrados

| Bloque | Qué dejó | Commits |
|---|---|---|
| 1.1-1.5 | Repo, descarga M5 (CA_1 + 3 categorías), src layout + uv, `sql/01-04` y `sales_daily`/`sales_eda`, `sql/10-19`, notebook con test. | 7ec73ec … aa76beb |
| 2.1-2.5 | Ventanas y splits, métricas estrictas, baselines con fallback D2, runner + parquet, `informe_baselines`. Primera tarea Arquitecto/Ejecutor. | 8f95542 … 06f8872 |
| 3.1 | `features_daily` (lags ≥ 28, precio, calendario, antigüedad). | c6e2eba, 2c1ec42 |
| 3.2 | `lightgbm_lag28`: W1 0,761, no bate a la media móvil (0,747). | 60bafd9, 4ed74fc |
| 3.3 | `sql/21` + `build_origin_dataset`/`training_origins` (features desde el origen); tests de no-fuga multi-origen. | 8f068e2 … c23da92 |
| 3.4 | `lightgbm_direct` (52 orígenes, `h` como feature): W1 0,735, bate a la media móvil. | 14223c8, 8d74001 |
| 3.5 | MLflow local + runner con 5 modelos. WAPE media: directo **0,725**, lag28 0,743, media móvil 0,748. | 15ab0b8 … 5a9b046 |
| 3.6 | `informe_modelos` → `modelos.md`. Cierra la fase 3. | 31bad70 … b13d68f |
| 4.1 | Naive estacional gana en el 23 % de las series **por los ceros**, no por el patrón semanal. | 720ff51 … 193b7b6 |
| 4.2 | Coste en €: directo 64.652 €/ventana, media móvil 66.825 € (−3,3 %); rotura ≈ 85 % del coste. | 673555e … 37858cd |
| 4.3 | Cuantílico + CQR por categoría: **pedido τ_c 44.797 €/ventana (−30,7 % frente al directo)**; cobertura continua 87,2 % (80 %) por la masa en 0; Q̂ = 0. | 2321d82 … 8c7f9cb |
| 4.4 | Bootstrap pareado: directo − media móvil −0,023 WAPE y 2.173 € (reales); pedido − directo 19.854 € (real). | 9f5c6e9 … 8da26bc |
| 4.5 | Refactor sin cambios de resultados (`informe_comun`). Cierra la fase 4. | a8a04b0 … bffc78c |
| 4.3b | `ejecutar_cuantiles` pide `sell_price` en el split; tests del runner. | cdc6dd8, 07fde34 |
| 5.1 | `sql/05_dias_futuros.sql` + `sql/06_features.sql` → `future_features` (85.372 filas) sin cambiar `features_daily`; `build_future_dataset`. | 815ba85 … aa51db4 |
| 5.2 | `entrenamiento_final` (media + cuantiles con origen d_1941, CQR con W4 recalculado = 4.3 con diferencia 0) → artefactos de 65 MB; `inferencia` (`load_artifacts`, `predict_from_artifacts`) sin DuckDB; run `final_forecast` en MLflow. Ejecutor: OpenCode (DeepSeek V4 Pro); 2 correcciones menores del Arquitecto. | fbc047f … 6b3fb42 |
| 5.3 | `explicacion` (TreeSHAP nativo con `pred_contrib`, escala log, aditividad comprobada; `explain_from_artifacts` → `daily` + `summary`) e `informe_shap` (8 secciones, 5 PNG; ventas hasta el origen 58,9 % de \|φ\|, `item_id` 2.ª con 16,4 %). Ejecutor: OpenCode (DeepSeek V4 Pro); 1 ronda de correcciones (columna `h` duplicada → prefijo `phi_`). | 57db62b … 831cd74 |
| 5.4 | API FastAPI (`/health`, `POST /forecast`, `GET /explain/{id}`) sobre `predict_from_artifacts`/`explain_from_artifacts`; aviso de series sin ventas ≥ 28 días (62 series) sin tocar el pedido; límite de 100 ids. 17 tests. Ejecutor: OpenCode (DeepSeek V4 Pro); aprobado sin correcciones. | 6af3b0e |
| 5.5 | Demo Streamlit (pestañas Producto y Backtesting) que solo habla con la API; `GET /series`; `exportar_resumen` → JSON versionado del backtesting. 445 tests. Ejecutor: OpenCode (DeepSeek V4 Pro); 1 ronda de 5 correcciones (la clave: `test_demo` rompía la suite sin el extra `demo`). | 1311820 … 9cbd9d9 |
| 5.6 | CI en GitHub Actions (ruff + pytest en `ubuntu-latest`, clon limpio sin datos): 436 passed, 9 skipped `datos_reales`. `importorskip` coherente en todo `tests/` (nada rompe la colección sin un extra); 404 con `detail` exacto y ordenado. Ejecutor: OpenCode (DeepSeek V4 Pro); 1 corrección (`setup-uv` no publica etiqueta mayor → `@v10.4.0`). Cierra la fase 5. | 5f120d9 … 1e5d77e |
| 6.1 | Imágenes Docker `linux/amd64` de la API (740 MB, con artefactos sin `reference_forecast`) y la demo (822 MB, sin modelo), `compose.yaml`, humo que iguala la 5.2. Extra nuevo `modelo` (duckdb + lightgbm) fuera de la demo. Ejecutor: OpenCode (DeepSeek V4 Pro); correcciones (5) por Claude Sonnet 5.5 con Haiku 5.5 para los entornos de pytest. | 8424215, f17c83e |
| 6.2 | `docker/publicar.sh` (árbol limpio, `linux/amd64`, etiquetas SHA + `latest` y OCI, `--no-push`) y `docs/despliegue.md` (9 secciones, cada `az` con su fuente). Rama de subida sin probar. Ejecutor: Claude Sonnet 5.5 (subagente); 1 ronda de 2 correcciones de la guía. | a84ea7c, 7895828 |
| 6.2b | La demo despierta la API: `WAKE_TIMEOUT = 60.0` solo en la primera llamada a `/health` (timeout por petición de httpx) con `st.spinner`; el resto, 10 s. 451 tests. Ejecutor: Claude Sonnet 5.5 (+ Haiku); aprobado sin correcciones. | 756487f |
| 6.2c | Dashboard React (`frontend/`, 4 vistas: resumen, producto + SHAP, simulador τ*, backtesting) sustituye a Streamlit; API 0.2.0 con `GET /overview`, `GET /summary`, CORS y `response_model`; imagen nginx sin root (`config.js` en runtime); job `frontend` en la CI. Trabajo inicial del usuario; revisión: quitar cifras inventadas (ahorro del simulador, desglose 48/52 del pedido, respaldos de `/overview`), reconexión por producto, `config.js` en Vercel. 436 tests. Ejecutor: Claude Sonnet 5.5 (+ Haiku); 1 ronda de 2 correcciones. | 7d6eff7, 7c9393f |
| 6.2d | What-If con € reales: `build_evaluation(tau_by_category=None, rounding_rule=None)`; barrido de políticas (`mean` + q 0,75/0,90/0,921/0,930/0,975 con CQR y `nearest`) en `exportar_resumen` → `order_policy_sweep` (sumas de faltante/sobrante × precio por política, categoría y ventana) y desglose de `order_policy` (rotura 20.988 €, sobrestock 23.810 €); el navegador recalcula el coste lineal con los sliders (`lib/policyCost.ts`). Reproduce 64.649 € y 44.797 € al céntimo. Con los supuestos base el cuantil más barato es el τ_c de cada categoría. 447 tests. Ejecutor: Claude Sonnet 5.5 (+ Haiku); aprobado sin correcciones. | 36c67df |
| 6.3 | README final en español: demo y Swagger, tabla a mano desde `resumen_backtesting.json` (cifras contrastadas por Haiku y por el Arquitecto), hallazgos, supuestos de coste, arquitectura, ejecución local, datos, despliegue y limitaciones; viñeta del corte tras `az containerapp update` en la guía. Ejecutor: Claude Sonnet 5.5 (+ Haiku); 2 retoques del Arquitecto (`compose up -d --wait`, diagrama). | ea3a949, cierre |
| 6.4 | Vídeo con HyperFrames (plugin `hyperframes@hyperframes`): guion en `SPEC.md` (A + B + medio de C), horizontal 1920×1080 56 s y vertical 1080×1920 45 s con capturas reales del dashboard; música «Corporate Tower» (mareproduction, CC BY 4.0) de fondo que baja a 0 en el pop del logo (HeyGen descartada por licencia y el montaje por pulsos por sonar raro). `video/` en el repo **privado** `JLCorchero/video-DemandCast`. Repo principal **público** (historial revisado: sin secretos ni datos) con **licencia MIT**. Borrador del post en `video/POST_LINKEDIN.md`; lo publica el usuario. Arquitecto con la skill; preview al usuario en cada paso. | 89fcc46, 15cf944 (video), cierre |
| 6.5a-c | Pasada final de sobreingeniería con **Orca** (4 workers de revisión en paralelo + 3 Ejecutores en worktrees propios, Claude Sonnet 5.5). **a** backend: `evaluation/parquet.write_parquet` único, `FinalTraining` sin duplicados, `informe_shap` y `exportar_resumen` (una sola lectura) recortados, API sin `id_to_item`/`n_series`/fallback de historia y con `_resolve`; tests 447 → 443 sin perder casos; JSON, `shap.md` y PNG idénticos (`cmp`). **b** dashboard: `TOOLTIP_STYLE`, una guarda en `format.ts`, firmas de `api.ts`; 2.233 → 2.184 líneas, costes idénticos. **c** infra: **arreglo del humo de la guía** (`DEMO_URL` = Vercel), `publicar.sh` solo sube la API, guía 435 → 399 líneas, README sin repeticiones; 1 ronda de 3 correcciones. | 01d3727, 0708c75, 00be817 |
| 6.6a-b | Pasada con **skills del proyecto** (`.agents/skills/`, versionadas con `skills-lock.json`; `python-executor` quitada por enviar código fuera; campo «Skills a usar» en `PLANTILLA.md`). 4 workers de revisión de Orca con Haiku 5.5 y 2 Ejecutores Haiku en worktrees. **a** backend: 404 y límites de `ids`/`series_id` documentados en el OpenAPI (contrato igual), `validate=` en 4 merges, runner de cuantiles con `n_training_origins`/`num_boost_round` inyectables y fixtures de sesión (443 → 450 tests, 293 → 222 s). **b** dashboard: WCAG 2.2 (etiquetas, `aria-pressed`/`aria-current`, `accessibilityLayer` + `<figure aria-label>`, enlace de salto, `scroll-padding-top`), contraste AA en claro (hook `useIsDark`), Open Graph, `robots.txt`, `sitemap.xml` y favicon; 1 ronda. Al cerrar se regeneraron `coste.md`, `intervalos.md` y `bootstrap.md` (desfasados desde el 2026-11-22; ahora 2.176 € y 19.852 €, veredictos iguales). | 7cea8f7, e30dbc8 |
| 7 | **Contratos y nulos** (primer bloque con SDD + TDD v2.1; auditoría Neon APROBADO). Reglas nuevas en `AGENTS.md`: carril rápido con escape, test de propiedad con semilla en módulos críticos, guarda interna de la API ≠ ruta protegida. **T1a** (Luna vía GitHub Copilot): `days_since_last_sale` nulo si la serie nunca vendió (`int \| None`; `avg_days_since_last_sale` sin nulos, `null` si todos lo son; «Nunca ha vendido» / etiqueta «Sin ventas»). **T1b** (Haiku): tests de contrato `esquemas.py` ↔ `types/api.ts` (lista de exclusión), `fallbackSummary.ts` ↔ JSON (ahora copia exacta: había 132 cifras redondeadas), `DEFAULT_CATEGORIES` ↔ `coste.py` (tau completos) y `policyCosts` ↔ C3 con fixture versionado; paso `node --test` en la CI. Sin redespliegue de la API (compatible en ambos sentidos). | 0169104, ae1df2d, cd5b066, 523e12c |
| 7.2 | **Endurecimiento AppSec** (auditoría AppSec: APTO PARA PUBLICAR, 0 P0, 2 P1). Ids de 1..64 caracteres en `/forecast` y `/explain` (422 estándar; `MAX_ID_LENGTH`), CORS cerrado por defecto (`localhost:5173` y `:8501`; `*` solo explícito) y `.dockerignore` con `**/.env.*` y `video/`. Rate limiting aplazado a Cloudflare (bloque 8); cabeceras HTTP y validación de `entrypoint.sh` descartadas (YAGNI). Haiku en rojo (12 tests), verde del Orquestador (rutas protegidas). 481 tests. Neon: APROBADO (2 P2 aplicados). Sin redespliegue. | 817ad2b, 2684ad3 |

## 3. Decisiones aprobadas por el usuario (no reabrir sin consultarle)

**Proyecto**
- CA_1 + FOODS, HOUSEHOLD, HOBBIES; `sales_train_evaluation.csv` (d_1..d_1941). Cada serie empieza
  en su primera semana con precio. src layout, Python 3.12 + uv, DuckDB en archivo.
- Todo en español (identificadores en inglés). Sin mini-retos.
- Protocolo SDD + TDD v2.3.1 (`AGENTS.md`; v2.1 desde 2026-12-05, que sustituyó al flujo Arquitecto/Ejecutor;
  Core v2.3.1 desde 2026-12-07, con las reglas propias de DemandCast):
  Orquestador (Opus) + implementadores (Haiku, Luna) + auditor (Neon) vía `docs/tareas/`; decisiones
  críticas y dudas, al usuario; cerrar solo con su visto bueno.
- Diario privado en `docs/diario/` (repo `JLCorchero/DemandCast1-diario`, ignorado).

**Fases 1-2**
- Corte de la EDA: **2016-01-31 (d_1829)**; la EDA no mira las ventanas.
- **Ventanas**: 4 × 28 días, origen móvil e historia expansiva: d_1830-1857, 1858-1885, 1886-1913,
  1914-1941 (W0 = W1 − 28, solo para calibrar).
- **D1** baselines naive, naive estacional 7, media móvil 28. **D2** sin historia suficiente →
  media de lo disponible (0 si nada), `is_fallback`. **D3** días de tienda cerrada (25/12): no son
  filas de entrenamiento y cuentan como NULL en lags/medias. **D4** cifra principal = media de las 4
  WAPE. **D5** parquet escrito con DuckDB (`COPY`). **D6** solo se evalúan días con real, pero todo
  real debe tener predicción (si no, `ValueError`). **D7** clase ADI/CV² con `sql/20`.
- Interfaz: `predict(history, ids, origin, horizon=28) -> [id, date, forecast, is_fallback]`.

**Fase 3**
- Features **desde el origen** + `h` como feature, un modelo directo global (Tweedie) entrenado con
  52 orígenes pasados cuyos objetivos caen ≤ origen. `lightgbm_lag28` queda como comparación.
- Covariables futuras conocidas (precio, calendario, eventos, SNAP) sí se usan.
- Hiperparámetros fijos (sin ajuste sobre W1-W4). Features en SQL; MLflow local.

**Fase 4**
- **Coste C1-C4**: rotura = margen × `sell_price` (FOODS 30 %, HOUSEHOLD 35 %, HOBBIES 40 %);
  sobrestock = % de `sell_price` (10 %, 3 %, 3 %); por día y serie, sin compensar; sensibilidad con
  cocientes 1-10.
- **Intervalos I1-I6**: LightGBM cuantílico (7 cuantiles) + reordenación + **CQR por categoría con
  el origen anterior**, sobre cuantiles **continuos**; niveles 80 % (principal) y 95 %; pedido
  τ_c = margen/(margen + tasa) (FOODS 0,75, HOUSEHOLD 0,921, HOBBIES 0,930) + Q̂, redondeo elegido en
  W0 (`lightgbm_quantile` → `nearest`); baseline empírico de 56 días; sin MAPIE ni CQR por h/serie.
- **Bootstrap B1-B4**: pareado, series completas (principal) + bloques semanales; Δ WAPE y €;
  10.000 remuestreos, semilla 42, IC 95 % percentil.

**Fase 5** (diseño en `docs/superpowers/specs/2026-11-22-fase5-design.md`)
- **F1**: previsión del futuro real (d_1942-d_1969, 3.049 series) con inferencia real desde
  artefactos pequeños, sin DuckDB: media, intervalo 80 % y pedido.
- **F2**: SHAP (TreeExplainer) sobre `lightgbm_direct` final → `docs/resultados/shap.md`, global y
  por producto. **F3**: demo Streamlit que llama a la API.
- **F4**: el entrenamiento final se ejecuta en el Mac (~23 min). **F5**: CQR con W4 recalculado
  por el propio script (autónomo, solo con la base).
- Límite de artefactos **100 MB** (2026-11-23; los boosters en texto ocupan ~63 MB, sin comprimir).
- Las features del futuro no pueden cambiar `sales_daily`/`features_daily` ni el backtesting.
- **API (2026-11-24)**: series con `days_since_last_sale ≥ 28` en el origen → `warning` informativo;
  **la previsión y el pedido no cambian** (hallazgo 5.3). Máximo **100 ids** por `/forecast` (422,
  contados antes de deduplicar).
- **Demo (2026-11-25)**: resumen del backtesting en JSON versionado generado reutilizando los
  informes; gráficos Plotly; SHAP como barras del `summary` con `exp(φ)` (sin `shap` en la demo);
  endpoint `GET /series` para el selector (categoría + búsqueda por `item_id`); un producto a la vez;
  extra `demo` (`streamlit`, `plotly`, `httpx`); URL en `DEMANDCAST_API_URL`.
- **CI (2026-11-25)**: GitHub Actions con todos los extras menos `datos` y `notebooks`; solo
  `ubuntu-latest`; push y PR a `main` + `workflow_dispatch`; `uv sync --locked` con caché; sin
  cobertura ni badge (fase 6 si acaso).

**Fase 6** (diseño en `docs/superpowers/specs/2026-11-25-fase6-design.md`, aprobado 2026-11-25)
- **G1** Azure Container Apps (Consumption, escala a cero); **G2** imágenes **privadas** en GHCR
  (los artefactos llevan historia de M5); **G3** la 6.4 (vídeo y post) con una skill del usuario;
  **G4** construir y subir desde el Mac, despliegue a mano con `az` siguiendo `docs/despliegue.md`,
  sin credenciales de Azure en la CI. API pública (Swagger), `westeurope` salvo `spaincentral`,
  0,5 vCPU / 1 GiB por app, tabla del README a mano. Objetivo 0 €/mes, alerta de presupuesto 5 €.
- **6.2 (2026-11-25)**: `--max-replicas 1` en las dos apps; entorno con `--logs-destination none`;
  `publicar.sh` aborta con el árbol sucio; desplegar **siempre con el SHA** (con la misma etiqueta
  Container Apps no crea revisión). Alerta de 5 € **por el portal** (`az consumption budget` no
  avisa por correo). Token de Azure para GHCR: **PAT classic** solo `read:packages`, con caducidad.
- **Arranque en frío (2026-11-25)**: «despertar con aviso»: la demo llama a `/health` con 60 s y
  `st.spinner`; el resto, 10 s (tarea 6.2b). Descartados: timeout global, `min-replicas 1`, nada.
- **Demo sin modelo (2026-11-25)**: extra `modelo` (duckdb + lightgbm); las dependencias principales
  son solo `pandas`.
- **Dashboard React (2026-11-28)**: sustituye a la demo Streamlit (F3 y la 5.5 quedan superadas):
  SPA en `frontend/` publicada en **Vercel** (Root Directory `frontend`, `VITE_API_URL`), API en
  Azure con CORS (`DEMANDCAST_CORS_ORIGINS`, restringir al dominio de Vercel al desplegar); la app
  `demandcast-demo` de Azure se borra. **Ninguna cifra inventada en la interfaz**: todo sale de la
  API o del JSON (respaldo copiado en `fallbackSummary.ts`). Simulador (6.2d): τ* exacto + coste
  real por política con los cuantiles existentes, sin reentrenar; si τ* < 0,75, aviso de comparación
  aproximada. Ampliaciones futuras: más cuantiles, interpolación, recalcular τ_c en la API.
- **Publicación (2026-11-30)**: repo `DemandCast1` **público** con licencia **MIT** (los datos de M5 no se
  incluyen); `video/` fuera del repo, en el privado `JLCorchero/video-DemandCast`. Música del vídeo solo
  con licencia libre (CC BY con crédito en el post), de fondo y sin montaje por pulsos.
- **Pasada final (2026-11-30)**: `publicar.sh` **solo publica la API** (el paquete GHCR
  `demandcast-demo` queda sin actualizar); `AGENTS.md` sin Streamlit; fuera los dos recortes de
  riesgo medio (construcción común de `ForecastArtifacts` y preparado común de LightGBM).

## 4. Datos (cifras verificadas)

- `sales_daily`: 4.788.267 filas, 3.049 series (FOODS 1.437, HOUSEHOLD 1.047, HOBBIES 565),
  2011-01-29 a 2016-05-22. `sales_eda`: 3.048 series (FOODS_3_595 se lanza el 2016-02-13).
- 53,6 % de ceros; 58-87 % de series intermitentes. Reales W1 = 85.360; W2-W4 = 85.372 = 3.049 × 28.
- M5 trae calendario y precios hasta d_1969.

## 5. Entorno y comandos

```bash
uv sync --all-extras && uv run kaggle auth login             # entorno (Kaggle una vez por equipo)
uv run python data/descargar_m5.py                           # descarga y filtra
uv run python -m demandcast.features.cargar_duckdb           # base con features y future_features (~35 s)
uv run python -m demandcast.evaluation.ejecutar_backtesting  # 5 modelos × 4 ventanas + MLflow (~14 min; --models, --no-mlflow)
uv run python -m demandcast.evaluation.ejecutar_cuantiles    # cuantílicos W0-W4 + MLflow (~24 min Windows, ~50 Mac)
uv run python -m demandcast.evaluation.informe_<baselines|modelos|coste|intervalos|bootstrap>
uv run python -m demandcast.evaluation.analisis_naive_estacional
uv run python -m demandcast.models.entrenamiento_final       # artefactos finales + MLflow (~23 min en el Mac; --out-dir, --no-mlflow)
uv run --extra api uvicorn demandcast.api.app:app            # API (artefactos en DEMANDCAST_ARTIFACTS_DIR, por defecto artifacts/forecast)
cd frontend && npm ci && VITE_API_URL=http://localhost:8000 npm run dev   # dashboard en :5173 (API arrancada)
uv run python -m demandcast.evaluation.exportar_resumen      # regenera docs/resultados/resumen_backtesting.json
docker compose build && docker compose up -d --wait          # imágenes api y dashboard (:8501 → nginx 8080) (docker en /Applications/Docker.app/Contents/Resources/bin en el Mac)
uv run python docker/humo.py                                 # humo: API = reference_forecast.parquet + demo viva (API_URL, DEMO_URL)
docker compose down                                          # (--rmi local borra también las imágenes)
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
uv run ruff check . && uv run ruff format --check . && uv run pytest
gh run list --repo JLCorchero/DemandCast1 --workflow CI --limit 3   # estado de la CI (gh en ~/.local/bin del Mac)
```

Dos equipos (Mac Intel y Windows 11), sincronizados por GitHub en los dos repos (proyecto y
`docs/diario`). Datos, base, parquet, `mlruns/` y `artifacts/` NO están en Git; en un equipo nuevo:
`uv sync` → Kaggle → `descargar_m5` → `cargar_duckdb` → `ejecutar_backtesting` → `ejecutar_cuantiles`
→ los informes no deben cambiar los `.md` (`git diff`). Los dos equipos tienen ya parquet y runs.
LightGBM en el Mac Intel necesita `libomp` (MacPorts, instalado). En Windows, `uv` está en
`~/.local/bin` y PowerShell 5.1 muestra los logs por stderr como `NativeCommandError` sin serlo.

## 6. Contratos y avisos técnicos

- **Fechas**: `datetime64[ns]` de punta a punta vía `normalize_dates` (mezclar con `date` de Python
  compara y une mal en silencio).
- **Split**: `split_window(con, window, columns=MINIMUM_COLUMNS)`, solo con `BACKTEST_WINDOWS`; orígenes
  con `resolve_window_dates`. Historia con fechas > origen → `ValueError`.
- **Métricas**: `predictions=[id, date, forecast]`, `actuals=[id, date, sales, ...]`; WAPE NaN si
  Σy = 0. `metrics.parquet` largo `[model, backtest_window, scope, group, n_obs, wape, mae, rmse]`;
  `predictions.parquet` `[model, backtest_window, id, date, forecast, is_fallback]` (`window` es
  palabra reservada en DuckDB).
- **SQL**: 01-09 construyen tablas, 10-19 análisis (leen `sales_eda`), 20+ auxiliares del
  backtesting. Comprobar los días M5 contra `raw_calendar`.
- **DuckDB 2.0**: `fetchall()` (no `fetchone()` en relaciones); `SET enable_progress_bar = false`.
- **Sumas de floats**: comparar con tolerancia (`TIE_TOLERANCE = 1e-6`).
- **Fuerza semanal = ε²**, no η².
- **Cuantiles de LightGBM**: ≈ 1e-22 en vez de 0 → `ZERO_TOLERANCE = 1e-6`. Con > 50 % de ceros la
  cobertura no puede ser la nominal: evaluar por clase de demanda y mirar siempre y = 0.
- **Efecto de la mediana**: con error absoluto, prever 0 en series intermitentes "gana"; redondear la
  media móvil baja su WAPE de 0,748 a 0,727.
- **`features_daily`** (`sql/06_features.sql`): misma clave que `sales_daily`; calendario, eventos,
  SNAP, `sell_price`, `price_change_pct`, `price_rel_max`, `days_since_launch`, lags 28-56,
  medias/desviación sobre el lag 28. Días cerrados = NULL. `sales` (objetivo) y `store_closed`
  (filtro) no son features.
- **Conjunto desde el origen** (`build_origin_dataset(con, origins, ids=None)`, `sql/21`): `origin,
  id, item_id, dept_id, cat_id, date, h, sales, store_closed` + features de ventas hasta el origen
  (`last_sales, mean_7/28/56, std_28, zero_share_28, days_since_last_sale, same_wday_last,
  same_wday_mean_4, history_days`) + covariables del día objetivo. `training_origins(origin, 52, 7)`:
  el más reciente es `origin − 28`.
- **Futuro**: `future_features` (85.372 filas, `sales` NULL, `store_closed` FALSE); `sql/06` calcula
  las covariables una vez sobre historia + futuro (repite a propósito la detección de tienda cerrada:
  si no, `rstd_28_lag28` cambia ~1e-14). `sql/21` lee los días objetivo de la vista temporal
  `target_days`. `build_future_dataset(con, ids=None)`: origen = `MAX(date)` de `sales_daily`.
  Las categóricas llevan las categorías de cada llamada: alinearlas **siempre** con
  `lightgbm_direct._feature_matrix`.
- **Artefactos (5.2)** en `artifacts/forecast/`: `mean_model.txt`, `quantile_model_<q>.txt` (7),
  `future_features.parquet`, `recent_history.parquet` (56 días), `metadata.json` (orígenes, cuantiles,
  τ_c, Q̂ por categoría con n, regla, categorías, `model_version` = commit + `-dirty`) y
  `reference_forecast.parquet` (**solo verificación; la API no lo lee**). Salida de
  `predict_from_artifacts(artifacts, ids=None)`: `id, date, h, mean, lo_80, hi_80, order_qty`
  ordenada por id y date; id desconocido → `ValueError` (la 5.4 lo convierte en 404). Q̂ actuales:
  intervalo 0; pedido FOODS 0,0257, HOBBIES 0,0396, HOUSEHOLD 0,0358. Posproceso con una sola
  definición: `intervalos.{interval,order}_offsets` / `apply_*_offsets`, `order_quantile_column`.
- **Tests de no-fuga**: con **varios orígenes a la vez** (con uno, el filtro `date <= MAX(origen)`
  oculta el futuro); verificar en la revisión con mutaciones. Mini-dataset en `tests/mini_dataset.py`.
- **MLflow** (extra `experimentos`): SQLite en `mlruns/mlflow.db`, importado solo en
  `registro_mlflow`. Un run por modelo; métricas por ventana y medias D4, importancias, tags
  `git_commit`/`git_dirty`. El run final va en el experimento aparte `demandcast-final`
  (`final_forecast`) para no confundir a `informe_modelos`. `cryptography<49` (Mac Intel).
- **Reproducción Mac/Windows**: LightGBM es determinista en un equipo pero difiere entre equipos en
  el 3.er decimal y unos euros; los `.md` son del Mac salvo `coste.md` (Windows).
- **Explicación (5.3):** `explain_from_artifacts(artifacts, series_id)` → `ProductExplanation`
  (`series_id`, `base_value`, `mean_forecast`, `daily`, `summary`); id desconocido → ValueError.
  `daily`: `id, date, h, base_value, phi_<feature>×26, raw_score` (sin columnas repetidas, apto para
  JSON). φ en escala log: `base_value + Σφ = raw_score`, `exp(raw_score)` = `mean` de
  `predict_from_artifacts`; factor legible `exp(φ)`. Categóricas alineadas con las del entrenamiento
  (`_feature_matrix`). `shap`/`matplotlib` en el extra `explicacion`, solo en `informe_shap`; nunca en
  `models/` ni en la API. ~0,25 s por serie; el informe tarda ~214 s.
- **Hallazgo 5.3 (resuelto en la 5.4 con un aviso):** series con muchos días sin vender reciben
  previsión alta por `item_id` (memoriza el nivel histórico). Ej.: `FOODS_3_524` y `FOODS_3_024`,
  52 días sin venta (`mean_28` = 0), prevén ~6 ud/día (177 y 161 en 28 días). La API las marca con
  `warning` (62 series, 1.851 uds de pedido de 246.245) sin cambiar previsión ni pedido.
- **API (5.4)**, `src/demandcast/api/`, extra `api` (`fastapi`, `uvicorn`; `httpx` en `dev`):
  `create_app(artifacts_dir=None)` (o `DEMANDCAST_ARTIFACTS_DIR`) carga los artefactos una vez en el
  `lifespan`; si faltan, `RuntimeError` con la ruta y el comando. `GET /health` → `{status,
  model_version, origin, horizon, n_series, created_at}`. `POST /forecast` `{ids, include_history=false}`
  → `{origin, model_version, interval_level, rounding_rule, series: [{id, item_id, cat_id, tau,
  days_since_last_sale, warning, forecast: [{date, h, mean, lo_80, hi_80, order_qty}]×28,
  history: [{date, sales}] | null}]}`. `GET /explain/{id}` → `ProductExplanation` en JSON (sin NaN).
  Ids: completo o `item_id` (1:1), deduplicados en orden; desconocidos → 404 «Series desconocidas:
  A, B.»; 0 o > 100 ids → 422; id vacío o de > 64 caracteres (en `/forecast` y `/explain`) → 422 estándar de
  FastAPI (7.2). Constantes `MAX_IDS_PER_REQUEST`, `MAX_ID_LENGTH`, `STALE_SALES_DAYS` en `servicio`.
  Importar la API no carga shap/matplotlib/mlflow (test en subproceso). Tiempos reales: arranque
  0,7 s, una serie ~0,25 s, `/explain` ~0,35 s. `TestClient` avisa de que `httpx` está obsoleto.
- **`days_since_last_sale` (bloque 7)**: `int | null` en `/series` y `/forecast` (`null` = nunca vendió
  hasta el origen; sin aviso) y `avg_days_since_last_sale: float | null` en `/overview` (media sin nulos).
- **`GET /series` (5.5)** → `{n_series, series: [{id, item_id, cat_id, days_since_last_sale,
  warning}]}` ordenado por id, desde `app.state.meta` con `warning_for` (mismo aviso que
  `/forecast`), sin llamar al modelo (`servicio.build_series_list_response`).
- **API 0.2.0 (6.2c)**: `GET /overview` (precalculado en `lifespan`: KPIs, por categoría `n_series,
  n_warnings, tau, stockout_margin, overstock_rate, avg_days_since_last_sale` con C1-C4 por clave
  estricta, y las 62 alertas ordenadas por días sin venta desc. + `item_id`); `GET /summary` sirve
  el JSON (`DEMANDCAST_SUMMARY_PATH`; 404 si falta); `build_history_index` en `lifespan`. CORS:
  `DEMANDCAST_CORS_ORIGINS` (lista por comas; si falta o está vacía, solo `localhost:5173` y `:8501`;
  `*` solo explícito; 7.2), sin credenciales.
- **Dashboard (6.2c)**: `frontend/src/lib/api.ts` (URL: `window.__DEMANDCAST_CONFIG__` → `VITE_API_URL`
  → URL de Azure; `/health` con 60 s, resto 15-30 s; caché en memoria de `/forecast` y `/explain`;
  `Content-Type` solo con cuerpo para evitar el preflight en los GET). Conexión una vez al montar
  (no al cambiar de producto). `public/config.js` vacío (en Vercel; en Docker lo reescribe
  `docker/entrypoint.sh`). Respaldo sin API: `data/fallbackSummary.ts` (copia del JSON) y
  `DEFAULT_CATEGORIES` de `OverviewView` (copiados de `/overview`): **actualizarlos si cambian el
  JSON o los artefactos**. Reales por categoría: FOODS 25 alertas, HOUSEHOLD 22, HOBBIES 15; la
  más antigua, HOBBIES_1_210 (836 días sin venta).
- **JSON del resumen** (`docs/resultados/resumen_backtesting.json`): métricas, coste por modelo,
  pedido τ_c (con desglose) y bootstrap, y `order_policy_sweep` (6.2d: `levels`, `rounding_rule`,
  `assumptions`, `rows` con `shortage_value_eur`/`excess_value_eur`; coste = margen·S + tasa·O); sus euros pueden diferir unos € de los `.md` según el equipo (LightGBM).
- **CI (5.6, 6.2c)**: `.github/workflows/ci.yml` (`uv sync --locked --extra dev --extra api
  --extra experimentos --extra explicacion` + `uv run --no-sync ruff check/format --check/pytest -rs`).
  `actions/checkout@v7`; `astral-sh/setup-uv` **no publica etiqueta mayor** desde la v8: fijar versión
  completa (`@v10.4.0`). Si se añade un extra o una dependencia opcional en tests: `importorskip`
  (dentro del test si en el archivo hay tests que no la necesitan) y probar en clon limpio solo con `dev`.
  Job `frontend`: Node 22, `npm ci` + `npm run build` + `node --test --experimental-strip-types
  src/lib/contrato.test.ts` en `frontend/` (bloque 7).
- **Docker (6.1)**: contexto = raíz; `.dockerignore` excluye `artifacts/forecast/reference_forecast.parquet`
  (un `RUN rm` lo dejaba en la capa del `COPY`: comprobar contenido con `docker save` + capas, no con
  `find`). `python:3.12-slim` + `uv:0.13.9`, `UV_NO_CACHE=1`, primero `uv sync --frozen --no-dev
  --no-install-project --extra <x>` y luego el código; arranque con `/app/.venv/bin/...`; `appuser`
  uid 1000; `HEALTHCHECK` con `urllib`. API: `libgomp1`, `DEMANDCAST_ARTIFACTS_DIR=/app/artifacts/forecast`,
  ~14 s hasta `healthy`, ~257 MiB; lleva también el JSON del resumen (`DEMANDCAST_SUMMARY_PATH`).
  Dashboard (6.2c): `node:22-alpine` → `nginxinc/nginx-unprivileged:1.27-alpine` (uid 101, puerto
  8080, `/healthz`), `DEMANDCAST_API_URL` (por defecto `http://localhost:8000`, solo en `docker/entrypoint.sh`) (lo usa el
  navegador, no el contenedor). En Vercel `/healthz` no existe (la reescritura da 200 con
  `index.html`): el humo solo vale para la API. Inferencia Mac ↔ Linux: diferencia ≤ 1e-15, pedido idéntico. Tests:
  `tests/test_dockerignore.py` (el paquete base no arrastra `modelo`).
- **Extra `modelo`**: lo incluyen `api`, `dev`, `experimentos`, `explicacion` y `notebooks` vía
  `demandcast[modelo]`; `datos` no. Un extra nuevo que use LightGBM/DuckDB debe incluirlo.
- **Despliegue (2026-11-25)**: grupo `demandcast-rg`, `spaincentral`, entorno `demandcast-env`
  (sin Log Analytics), apps `demandcast-api` y `demandcast-demo` (0,5 vCPU / 1 GiB, 0-1 réplicas),
  imagen `:b3935db` (con la 6.2b; antes `:f73087e`). Demo: https://demandcast-demo.blackocean-2254d834.spaincentral.azurecontainerapps.io ·
  API: https://demandcast-api.blackocean-2254d834.spaincentral.azurecontainerapps.io/docs. Humo en
  Azure en verde. Paquetes GHCR privados; token PAT classic `demandcast-azure` (`read:packages`, 90 días)
  como secreto de las apps. Alerta de 5 € creada en el portal. `az` 2.93.0 con `uv tool` (apaños en la
  guía §1). **Arranque en frío** (las dos a cero): demo 23,2 s, API 25,6 s; en caliente `/health`
  0,33 s, `/forecast` 0,47 s. Justo después de un `az containerapp update` puede haber ~1 min en el
  que las peticiones se cuelgan mientras se retira la revisión anterior (visto al redesplegar).
  Con la 6.2b, comprobado en el navegador con las dos a cero: sale el aviso y la demo carga sin error.
  **Despliegue 2026-11-29 (cerrado):** imágenes `:389a7c2` y `:latest` en GHCR (el push de la API
  funcionó con buena conexión, sin tocar `max-concurrent-uploads`). API en `:389a7c2` (revisión
  `--0000003`), humo + `/overview` (62 alertas) y `/summary` (72 filas del barrido) en verde.
  **Redespliegue 2026-12-05 (6.6a):** API en `:e6837f3` (revisión `--0000004`), humo en verde. Desde
  Claude Code, `docker push` y `az` necesitan ejecutarse fuera del sandbox de red (dentro, timeouts).
  **Dashboard en Vercel: https://demand-cast1.vercel.app** (proyecto `demand-cast1`, Root Directory
  `frontend`, `VITE_API_URL` = URL de la API en Production y Preview). CORS:
  `DEMANDCAST_CORS_ORIGINS=https://demand-cast1.vercel.app,http://localhost:5173` (otros orígenes sin
  cabecera; las URL de *Preview* de Vercel quedan fuera). App `demandcast-demo` **borrada** de Azure
  (solo queda `demandcast-api`; los paquetes GHCR `demandcast-demo` siguen). Prueba en frío (API a
  cero tras ~4,5 min sin tráfico): `/health` 26,1 s; en caliente `/health` 0,03 s, `/overview`
  0,06 s, `/forecast` con historia 0,53 s; Vercel 0,1 s. Falta ver en el navegador el aviso de
  arranque en frío del dashboard (lo comprueba el usuario).
- Pendiente menor: mover `DEFAULT_OUT_DIR` a un módulo de rutas cuando se toquen los runners.

## 7. Próximos pasos

**DemandCast TERMINADO (2026-11-30).** Fase 6 cerrada con la pasada final (6.5a-c), la pasada con skills (6.6a-b) y el bloque 7 de contratos (2026-12-06, ver §2). API redesplegada el 2026-12-05 con la imagen `e6837f3` (revisión `demandcast-api--0000004`; humo «Todo correcto.»). **Pendiente de despliegue:** la API desplegada aún no tiene el contrato anulable del bloque 7 ni el endurecimiento del 7.2 (compatibles; redesplegar en el bloque 8). Al redesplegar, dejar `DEMANDCAST_CORS_ORIGINS` solo con `https://demand-cast1.vercel.app` (quitar `http://localhost:5173` de producción). **Próximos bloques:** SDD + TDD v2.3.1 en `AGENTS.md` (carril completo o rápido de ≤ 50 líneas y ≤ 2 ficheros, en rama corta). **Contador de carriles rápidos: 0** (auditoría por lotes al llegar a 5). **BLOQUE 8 EN CURSO (2026-12-08, rama `bloque-8-hosting`, subida):** el usuario cambió Fly.io (sin tope duro) por **Hugging Face Spaces** (ADR 0001 en la rama; pre-revisión de Neon aplicada). Hecho y commiteado en la rama: T1 descarga de artefactos desde repo privado de HF (Luna, `6e5bfd9`), T2 logs JSON por petición (Haiku, `a67220c`), T3 código (`f2dce2a`: `docker/hf.Dockerfile`, `docker/publicar_hf.sh`, `uptime.yml`, URL de respaldo del frontend al Space, `docs/despliegue_hf.md`); tests y smoke local en verde. **Siguiente paso:** despliegue con el usuario: (1) `! uvx --from huggingface_hub hf auth login`; (2) confirmar la creación del repo privado `JLCorchero/demandcast-artefactos` y del Space `JLCorchero/demandcast-api`; (3) el usuario pone el secreto `HF_TOKEN` (fine-grained, solo lectura); después `humo.py` contra el Space, `VITE_API_URL` en Vercel, auditoría de cierre de Neon y merge. Al cerrar: quitar de AGENTS.md la frase de que SPEC.md se crea al abrir el siguiente bloque (Neon: seguir sin SPEC.md). Lección: 2 tests aprobados tenían errores propios (corregidos con permiso). Worktrees `8-1` y `8-2` aún en Orca. **Bloques propuestos (acordados con el usuario el 2026-12-07; arrancar solo cuando él lo diga):** **8, infraestructura** (carril completo + ADR; ~4–5 €/mes marginales dentro del objetivo global ≤ 20 €/mes del portfolio): API a Fly.io (org ya activa; 1 máquina fija de 512 MiB en `cdg`; verificar antes la tarifa y el límite de gasto), redespliegue del contrato anulable del bloque 7, monitor de uptime gratuito sobre `/health`, middleware de logs JSON sin dependencias (`endpoint`, `status`, `latency_ms`, `n_ids`, `model_version`), Azure ACA como plan B y `docker compose` local a 0 €; el dominio del portfolio + Cloudflare (rate limit en `/forecast` y `/explain`) se conecta después, sin bloquear. **9, opcional (0 €):** drift y estabilidad W1→W4 offline (PSI/KS de covariables y ceros + cobertura CQR por ventana). Descartados: ACA `min-replicas 1`, artefactos en R2/Blob, LLM sobre SHAP, Sentry/Grafana y VPS dedicado. `Pagos infraestructuras.md` (Obsidian) solo se actualiza tras confirmar el alta. Si se agota la cuota de OpenCode Go, Luna va por `github-copilot/gpt-6-luna`. **Orca (operativo):** el `agy` interactivo de Neon no lee el buzón solo (avisar con `orca terminal send`); OpenCode con `--model` exige crear antes el worktree (`orca worktree create`); `--retry-of` exige `--task` (con `--spec` se rechaza). Post
publicado (<https://lnkd.in/p/eRfTbwZa>, en el README). Vídeos en el repo privado `JLCorchero/video-DemandCast`.
Herramientas del vídeo: plugin HyperFrames (si falla por recursos,
`git -C ~/.claude/plugins/marketplaces/hyperframes lfs pull`); FFmpeg de 2018 en `~/.local/bin`.
**Pendientes menores (no bloquean, solo si se retoma):** `test_notebook_exploracion` necesita
`ipywidgets` (extra `notebooks`), que no está en los extras de la CI (`importorskip`); dos `3049` a
mano en `ProductExplorerView.tsx`; `DEFAULT_OUT_DIR` a un módulo de rutas.
**Siguiente proyecto del portfolio: FinRAG** (empieza el 2026-11-30).

**Resultados clave:** `lightgbm_direct` WAPE 0,725 (−3,1 % frente a la media móvil 0,748, real según
el bootstrap, 2.176 €/ventana); **pedir el cuantil τ_c ahorra 19.852 €/ventana (−30,7 %)** frente al
directo. Según SHAP, las ventas hasta el origen explican el 58,9 % de |φ|
y `item_id` es la 2.ª feature (16,4 %): memoriza el nivel de cada serie (ver hallazgo en §6).

**Fase 5 CERRADA:** ~~5.1~~ → ~~5.2~~ → ~~5.3~~ → ~~5.4~~ → ~~5.5~~ → ~~5.6~~.
Al final del proyecto, pasada corta de sobreingeniería sobre lo nuevo.

**Fase 6 CERRADA:** ~~6.1~~ → ~~6.2~~ → ~~despliegue real~~ → ~~6.2b~~ → ~~redespliegue y prueba en frío~~ → ~~6.3 README~~ → ~~6.2c dashboard React~~ → ~~6.2d What-If con coste real~~ → ~~despliegue API + Vercel + prueba en frío~~ → ~~6.4 vídeo y post~~ → ~~pasada final de sobreingeniería~~. **CERRADA.**
