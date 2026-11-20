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
- SHAP, MLflow, API FastAPI /forecast, demo en Streamlit, Docker.
- GitHub Actions con ruff y pytest. Despliegue (preferiblemente Azure), a decidir conmigo.
- Fuera de alcance (solo si sobra tiempo): capa LLM, Evidently, reentrenamiento programado.

## Fases
1. Datos y SQL (descarga, subconjunto, DuckDB, exploración, 10 consultas de análisis)
2. Baselines y esqueleto de backtesting
3. LightGBM y MLflow
4. Coste de negocio, intervalos y bootstrap
5. SHAP, API, demo en Streamlit y tests
6. Docker, despliegue, README en Español con tabla de resultados, vídeo y post

## Estructura prevista
data/ (script de descarga; raw/ originales intactos, interim/ derivados; sin datos en Git) · sql/
· src/demandcast/{features,models,evaluation,api}/
· notebooks/ (solo exploración) · app/ · tests/ · docs/

## Entorno
- Python 3.12 (`.python-version`) y dependencias bloqueadas con `uv` (`uv.lock`).
- Ventas: `sales_train_evaluation.csv` (d_1..d_1941).

## Idioma
- Conversación, código, comentarios, docstrings, logs, commits, README y diario: en español.
- Identificadores (variables, funciones, clases, columnas): en inglés por convención.

## Memoria del proyecto (regla obligatoria)
- `MEMORY.md` (raíz del repo) es el documento de traspaso: estado actual, bloques cerrados,
  decisiones aprobadas, cifras verificadas, entorno, avisos y próximos pasos.
- **Al empezar una sesión**, cualquier modelo o agente lee primero `MEMORY.md` y después
  `docs/diario/DIARIO_TECNICO.md` y `git log`.
- `docs/diario/DIARIO_TECNICO.md` es **personal**: contiene las preguntas de entrevista y nunca entra
  en el repo del proyecto (`docs/diario/` está en `.gitignore`). `docs/diario/` es un repo Git propio
  y privado (`JLCorchero/DemandCast1-diario`) para sincronizarlo entre ordenadores: tras actualizar
  el diario, commit y push **dentro de `docs/diario/`**. En un clon nuevo:
  `git clone https://github.com/JLCorchero/DemandCast1-diario.git docs/diario`.
- **Al cerrar cada bloque**, se actualiza el diario (en local) y `MEMORY.md` en el commit de
  documentación del bloque: fila nueva en "Bloques cerrados", decisiones nuevas, cifras, avisos, "Estado actual",
  "Próximos pasos" y fecha de "Última actualización". Un bloque no está cerrado hasta que
  `MEMORY.md` lo refleja.
- El diario explica y prepara entrevistas; `MEMORY.md` es operativo. No duplicar las fichas.

## Equipo de agentes
Definidos en `.opencode/agents/`. Flujo por bloque:
Organizador define → usuario aprueba decisiones → Implementador construye (código + tests + commit)
→ Revisor revisa → correcciones si las hay → ficha de entrevista → docs/diario/DIARIO_TECNICO.md
→ MEMORY.md.
Sin mini-retos (decisión del usuario, 2026-11-19).
- **organizador** (opencode-go/qwen4-max): director. Divide fases en bloques, consulta decisiones
  importantes, mantiene el diario. No escribe código de producción.
- **implementador** (opencode-go/glm-5.3): un bloque cada vez, código + tests, commit en español.
- **revisor** (opencode-go/kimi-k3.1-pro#high): solo lectura. ruff, pytest, fugas temporales,
  alcance y claridad. Reporta hallazgos con archivo y línea; no reescribe.