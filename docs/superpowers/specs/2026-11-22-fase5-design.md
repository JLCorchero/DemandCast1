# Diseño de la fase 5: previsión real, SHAP, API y demo

Aprobado por el usuario el 2026-11-22. Lo usa el Arquitecto para escribir los encargos 5.1-5.6.

## Intención

Convertir el resultado de las fases 3-4 en un producto que se pueda enseñar y defender en una
entrevista: una API que **predice de verdad** los 28 días siguientes al final de los datos y una demo
que la consume. El mensaje de negocio de la fase 4 (pedir el cuantil de coste óptimo ahorra un
30,7 %) tiene que verse en la respuesta de la API, no solo en un informe.

## Objetivos

- Previsión del **futuro real**: origen d_1941 (2016-05-22), días d_1942-d_1969
  (2016-05-23 a 2016-06-19), para las 3.049 series.
- Por serie y día: **media**, **intervalo del 80 %** (calibrado con CQR) y **pedido recomendado**
  (cuantil τ_c calibrado y redondeado, como en la 4.3).
- Explicación SHAP global (informe) y por producto (API y demo).
- API FastAPI que hace inferencia real con artefactos pequeños; demo Streamlit que llama a la API.
- Tests de todo y CI (ruff + pytest) en GitHub Actions.

## No objetivos

- Docker, despliegue y README final (fase 6).
- Reentrenar desde la API, previsiones con otro origen u horizonte, intervalo del 95 % en la API.
- Ajuste de hiperparámetros, modelos nuevos o cambios de método (I1-I6 siguen igual).
- Capa LLM, Evidently, reentrenamiento programado (fuera de alcance).

## Antiobjetivos (sería un fracaso aunque funcione)

- Que la API sirva una tabla ya calculada o necesite la base DuckDB de 471 MB.
- Que el entrenamiento final o las features del futuro cambien un solo resultado del backtesting.
- Fuga temporal: nada del futuro (ventas posteriores a d_1941) puede existir ni usarse.

## Enfoques considerados

1. **Inferencia real con artefactos pequeños (elegido).** Un script offline entrena con el origen
   d_1941 y guarda boosters, desplazamientos de CQR y las features del futuro; la API carga esos
   archivos y hace `predict` en cada petición. Permite SHAP por petición y una imagen ligera.
2. Tabla ya calculada: más simple, pero la API no ejecuta ningún modelo (descartado por el usuario).
3. Servir el backtesting W1-W4 (descartado: no predice nada).
4. Solo media, sin intervalo ni pedido (descartado: pierde el mensaje de la fase 4).

## Decisiones del usuario

- **F1** Enfoque 1; la API devuelve **media, intervalo del 80 % y pedido recomendado**.
- **F2** SHAP con TreeExplainer sobre el modelo de media (`lightgbm_direct`) del entrenamiento final:
  informe global en `docs/resultados/shap.md` y desglose por producto en la demo.
- **F3** Demo Streamlit por producto: historia reciente, previsión a 28 días con banda del 80 %,
  pedido recomendado y SHAP del producto; pestaña con los resultados del backtesting (WAPE y €).
  **La demo llama a la API** (dos servicios, reutilizables en Docker/Azure).
- ~~**F4** La tarea 5.2 (entrenamiento final, ~1 h) se ejecuta en el **PC con Windows**.~~ Cambiada el
  2026-11-23: se ejecuta en el **Mac** (~25 min con los tiempos reales de MLflow).
- **F5** (2026-11-23) CQR de la previsión final con los cuantiles de W4 recalculados por el script de
  la 5.2 (no se lee el parquet de la 4.3).

## Tareas

| Tarea | Qué deja | Equipo |
|---|---|---|
| 5.1 | Features del futuro: covariables (precio, cambio de precio, calendario, eventos, SNAP) de d_1942-d_1969 desde `raw_calendar`/`raw_prices` (ya verificado: M5 los trae para las 3.049 series) y conjunto desde el origen d_1941 con `h` 1-28. | cualquiera |
| 5.2 | Script de entrenamiento final: `lightgbm_direct` + 7 cuantílicos con origen d_1941; CQR calibrado con W4 (origen anterior, I1); regla de redondeo `nearest` (la elegida en W0); artefactos en disco y run en MLflow. | Mac |
| 5.3 | SHAP: módulo de explicación + `docs/resultados/shap.md` (importancia global, dependencia de las principales). | cualquiera |
| 5.4 | API FastAPI: `/health`, `/forecast`, explicación por producto; tests con artefactos de juguete. | cualquiera |
| 5.5 | Demo Streamlit que consume la API. | cualquiera |
| 5.6 | Pasada de tests y CI en GitHub Actions (ruff + pytest; los `datos_reales` se omiten). | cualquiera |

Dependencias: 5.1 → 5.2 → (5.3, 5.4) → 5.5 → 5.6. La 5.4 puede empezar con artefactos de juguete.

## Restricciones técnicas (para los encargos)

- **Sin cambios en el backtesting**: `sales_daily` y `features_daily` siguen con 4.788.267 filas;
  las filas del futuro van en una tabla o consulta aparte (o con un filtro que el backtesting no
  vea). Prueba: regenerar los 6 informes y que no cambien (salvo fecha).
- Sin ventas en el futuro: las filas futuras no tienen `sales`; un test lo comprueba.
- Contratos existentes: `build_origin_dataset`, interfaz de cuantiles, `intervalos` (posproceso,
  CQR por categoría, `ZERO_TOLERANCE`, pedido por τ_c), D5, MLflow de la 3.5.
- Artefactos fuera de Git (como `mlruns/`), en una carpeta configurable; su distribución para Docker
  se decide en la fase 6.
- Dependencias nuevas (`shap`, `fastapi`, `uvicorn`, `streamlit`, `httpx`) en extras separados de
  `pyproject.toml`, con `uv.lock` actualizado; comprobar que tienen rueda para Mac Intel.

## Llamadas del Arquitecto (corregibles)

- Contrato de la API: `GET /health`; `POST /forecast` con lista de ids (límite razonable) que devuelve
  por id 28 filas `{date, mean, lo_80, hi_80, order_qty}` más metadatos (origen, versión de modelo,
  cuantil τ_c); `GET /explain/{id}` con los SHAP del producto. Ids aceptados: `id` completo o
  `item_id`. Id desconocido → 404 con mensaje en español.
- La historia reciente para la demo (últimas 8 semanas) se guarda como artefacto pequeño en la 5.2 y
  la API la devuelve en `/forecast` (campo opcional), para que la demo no toque la base.
- La pestaña de backtesting de la demo lee un resumen pequeño exportado de los resultados (no los
  parquet completos).

## Lo que queda al Ejecutor

Nombres de módulos y archivos (dentro de `src/demandcast/{features,models,evaluation,api}/` y
`app/`), formato exacto de los artefactos, diseño visual de la demo y organización de los tests,
dentro de lo que fije cada encargo.
