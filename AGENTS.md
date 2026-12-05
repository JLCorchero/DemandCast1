# Proyecto: DemandCast

## Objetivo
Previsión de ventas diarias a 28 días para retail. El error del modelo se traduce
a euros perdidos por roturas de stock y sobrestock. Es el proyecto de ML clásico del
portfolio y el primero que hago: quiero aprender bien pandas, SQL y validación.

## Alcance (no ampliar sin consultarme)
- Datos: M5 Forecasting (Walmart, Kaggle). SOLO la tienda CA_1 y las categorías
  FOODS, HOUSEHOLD y HOBBIES (elegido el 2026-11-19).
- DuckDB: carga, limpieza y parte de las features en SQL. Guardar las consultas en sql/.
- Baselines primero: naive, naive estacional (7 días) y media móvil.
- Backtesting temporal con origen móvil: 3-4 ventanas de 28 días. Nunca split aleatorio.
- Modelo global LightGBM: lags, medias móviles, precio, cambios de precio, calendario y eventos.
- Intervalos de predicción (LightGBM cuantílico o conformal con MAPIE).
- Métricas: WAPE, MAE, RMSE, cobertura de intervalos y coste de negocio en € con supuestos documentados.
- Análisis de en qué productos gana el naive estacional y por qué.
- Bootstrap de la diferencia de error entre modelos, para saber si la mejora es real.
- SHAP, MLflow, API FastAPI /forecast, dashboard React (Vercel; sustituye a la demo Streamlit), Docker.
- GitHub Actions con ruff y pytest. Despliegue (preferiblemente Azure), a decidir conmigo.
- Fuera de alcance (solo si sobra tiempo): capa LLM, Evidently, reentrenamiento programado.

## Fases
1. Datos y SQL (descarga, subconjunto, DuckDB, exploración, 10 consultas de análisis)
2. Baselines y esqueleto de backtesting
3. LightGBM y MLflow
4. Coste de negocio, intervalos y bootstrap
5. SHAP, API, dashboard (antes demo en Streamlit) y tests
6. Docker, despliegue, README en Español con tabla de resultados, vídeo y post

## Estructura prevista
data/ (script de descarga; raw/ originales intactos, interim/ derivados; sin datos en Git) · sql/
· src/demandcast/{features,models,evaluation,api}/
· notebooks/ (solo exploración) · frontend/ · tests/ · docs/

## Entorno
- Python 3.12 (`.python-version`) y dependencias bloqueadas con `uv` (`uv.lock`).
- Ventas: `sales_train_evaluation.csv` (d_1..d_1941).

## Idioma
- Conversación, código, comentarios, docstrings, logs, commits, README y diario: en español.
- Identificadores (variables, funciones, clases, columnas): en inglés por convención.

## Memoria del proyecto (regla obligatoria)
- `MEMORY.md` (raíz) es el documento de traspaso: estado, decisiones aprobadas, contratos
  técnicos y próximos pasos. **Toda sesión, de cualquier modelo, empieza leyendo `MEMORY.md`.**
- `docs/tareas/` contiene un archivo por tarea (encargo, informe, revisión). Es la capa de
  comunicación entre Arquitecto y Ejecutor.
- `docs/diario/DIARIO_TECNICO.md` es **personal** (preguntas de entrevista): repo Git propio y
  privado (`JLCorchero/DemandCast1-diario`), ignorado por el proyecto. Solo lo edita el
  Arquitecto; el Ejecutor no lo lee ni lo toca. En un clon nuevo:
  `git clone https://github.com/JLCorchero/DemandCast1-diario.git docs/diario`.
- Un bloque está cerrado cuando `MEMORY.md` lo refleja (fila en "Bloques cerrados", decisiones,
  estado, próximos pasos y fecha) y su ficha está en el diario.

## Skills del proyecto
- Instaladas en `.agents/skills/` (enlazadas desde `.claude/skills/`; versión fijada en `skills-lock.json`):
  `fastapi`, `fastapi-python`, `fastapi-templates` (API), `python-testing-patterns` (tests),
  `pandas-pro`, `pandas-data-analysis` (features/evaluación), `accessibility`, `frontend-design`,
  `seo` (dashboard) y `bash-defensive-patterns` (scripts).
- Cada encargo indica en **Skills a usar** cuáles debe cargar el Ejecutor; las sigue salvo que
  contradigan este archivo, `MEMORY.md` o el encargo (prevalecen estos) y lo anota en el informe.
- Prohibido usar skills o herramientas que envíen código o datos a servicios externos.

## Roles y flujo de trabajo
- **Usuario**: decide. Toda decisión crítica (arquitectura, modelos, datos, métricas, umbrales,
  costes, cloud, cualquier cosa difícil de deshacer) y toda duda se le consultan.
- **Arquitecto** (Claude Opus en Claude Code): planifica las fases en tareas, diseña, escribe
  los encargos, revisa el trabajo y cierra los bloques (diario, `MEMORY.md`). No implementa
  salvo correcciones mínimas pedidas por el usuario.
- **Ejecutor** (OpenCode, con el modelo que elija el usuario en cada momento): implementa UNA
  tarea cada vez siguiendo su encargo. No toma decisiones críticas. No tiene memoria entre
  sesiones: todo lo que necesita está en `MEMORY.md`, este archivo y el encargo.

Flujo por tarea:
1. El Arquitecto crea `docs/tareas/<bloque>.md` a partir de `docs/tareas/PLANTILLA.md`
   (sección **Encargo**), tras consultar al usuario lo que sea crítico, y hace push.
2. El Ejecutor hace `git pull`, implementa, rellena **Informe** y **Borrador de ficha**, hace
   commit(s) y **push**. Si surge una duda o una decisión crítica, para, la escribe en
   **Dudas** y hace push sin seguir.
3. El Arquitecto revisa (código, tests y contraste independiente de resultados) y escribe
   **Revisión**: "Aprobado" o correcciones numeradas. Si hay correcciones, vuelve al paso 2.
4. **Antes de cerrar, el Arquitecto consulta al usuario**: le presenta el veredicto y los hallazgos
   de la revisión y espera su visto bueno (aunque antes haya pedido "revisa y cierra"). Solo
   entonces cierra: "Aprobado" en la tarea, ficha en el diario (a partir del borrador), `MEMORY.md`
   y push.

## Checklist del Ejecutor antes de entregar
1. `uv run ruff check .`, `uv run ruff format --check .` y `uv run pytest` en verde (copia el
   resultado real en el informe).
2. Sin fugas temporales: nada usa información posterior al origen; nunca splits aleatorios.
3. Solo lo encargado: nada de fases futuras ni alcance extra; lo que no esté en el encargo, a
   **Dudas**.
4. Tests de comportamiento real (casos límite, cifras calculadas a mano), no solo "no explota".
5. Sin datos ni secretos en Git (`git status`); nunca `git add -A` a ciegas.
6. Código nuevo en `src/demandcast/`, SQL numerado en `sql/`, dependencias en el grupo correcto
   de `pyproject.toml` y `uv.lock` actualizado.
7. Identificadores en inglés; comentarios, docstrings, mensajes y commits en español.
8. Commit en español terminado con la línea `Co-Authored-By` del modelo usado.
