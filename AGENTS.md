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
  Es una foto del estado (se sobrescribe), no un registro.
- `SPEC.md` (raíz, ≤120 líneas): índice vivo de invariantes, contrato público, SLO y configuración
  servida, que apunta a contratos, ADR y tickets sin duplicarlos. Se crea al abrir el siguiente bloque.
- `docs/tareas/` contiene un ticket por tarea (`<bloque>.md` desde `docs/tareas/PLANTILLA.md`: CA,
  Entregas, auditoría y revisión). Es la capa de comunicación entre Orquestador e implementadores.
- `docs/diario/DIARIO_TECNICO.md` es **personal** (preguntas de entrevista): repo Git propio y
  privado (`JLCorchero/DemandCast1-diario`), ignorado por el proyecto. Solo lo edita el
  Orquestador; los workers no lo leen ni lo tocan. En un clon nuevo:
  `git clone https://github.com/JLCorchero/DemandCast1-diario.git docs/diario`.
- Un bloque está cerrado cuando `MEMORY.md` lo refleja (fila en "Bloques cerrados", decisiones,
  estado, próximos pasos y fecha) y su ficha está en el diario.

## Protocolo SDD + TDD (v2.3.1)

Plantilla de origen: `~/Documents/Obsidian/Workflow/Workflow SDD + TDD multi-agente (plantilla).md`
(Core v2.3.1, adoptado el 2026-12-07; la v2.1 se adoptó el 2026-12-05 y sustituyó al flujo
Arquitecto/Ejecutor de la fase 1 a la 6.6). Las reglas propias de DemandCast (invariantes, rutas
protegidas específicas, tests de propiedad, tests de contrato y carril rápido de ≤ 50 líneas) prevalecen.

### Parámetros
- Esfuerzo: todos en `medium`; `high` solo por orden explícita del usuario.
- Idioma: español en docs, comentarios, docstrings, logs, commits e informes; inglés en identificadores.
- Comando de tests: `uv run ruff check . && uv run ruff format --check . && uv run pytest`; si el
  ticket toca `frontend/`, además `cd frontend && npm run build && node --test --experimental-strip-types
  src/lib/contrato.test.ts`. Si toca `api/esquemas.py`, `types/api.ts`, `resumen_backtesting.json` o
  `fallbackSummary.ts`, `tests/test_contrato_frontend.py` y `contrato.test.ts` deben seguir en verde.
- Smoke real (lo ejecuta el Orquestador, en el worktree, sin escribir en `data/` ni `artifacts/`):
  regenerar `uv run python -m demandcast.evaluation.exportar_resumen` y los `informe_*` afectados, y
  `git diff --exit-code docs/resultados/` (salvo la línea de fecha de generación); si el ticket toca la
  API o `docker/`, además `docker compose up -d --wait` + `uv run python docker/humo.py`.
- Invariantes: CA_1 + FOODS, HOUSEHOLD, HOBBIES y d_1..d_1941; backtesting temporal con origen móvil
  (nunca split aleatorio) y **sin fugas temporales** (nada usa información posterior al origen);
  ninguna cifra inventada en informes, README ni dashboard (todas salen de `docs/resultados/` o de la
  API); sin datos ni secretos en Git (`data/`, `artifacts/`, `mlruns/`, `.env`); Python 3.12 con `uv`;
  coste de la nube a decidir con el usuario.

### Rutas protegidas (solo Orquestador + usuario)
- `SPEC.md`, `AGENTS.md`, `MEMORY.md`, `docs/tareas/PLANTILLA.md`
- contratos públicos: contrato de la API en `MEMORY.md` §6, `src/demandcast/api/esquemas.py`,
  `docs/resultados/resumen_backtesting.json` (formato)
- ADR: `docs/adr/`
- dependencias: `pyproject.toml`/`uv.lock` y `frontend/package.json`/`frontend/package-lock.json`
- datos, umbrales y configuración de evaluación: `sql/`, `data/`, `artifacts/`, ventanas de
  `evaluation/backtesting.py`, supuestos de coste de `evaluation/coste.py`, `docs/resultados/`
- API pública: rutas, campos, esquemas y códigos HTTP de `src/demandcast/api/` (una guarda interna que no
  cambia el contrato no es ruta protegida)
- despliegue: `docker/`, `compose.yaml`, `.github/workflows/`, `frontend/vercel.json`

### Agentes
| Rol | Modelo | Herramienta / lanzamiento | Responsabilidad |
|---|---|---|---|
| Orquestador | Claude Opus 5.5 (`claude-opus-5-5`, medium) | Claude Code | SPEC, CA, revisión de tests, enrutamiento, YAGNI, smoke, commits, merges, diario, `MEMORY.md` y notas de Obsidian |
| Implementador A | Claude Haiku 5.5 (`claude-haiku-5-5`) | Subagente de Opus; worker de Orca (`--agent claude --model haiku`) si es largo o visible | 1–3 ficheros de un módulo, lógica pura, fixtures, docs acotadas |
| Implementador B | GPT-6 Luna | OpenCode, worker de Orca (`--agent opencode`; verificar el id del modelo) | Multi-módulo, integraciones, esquemas complejos, contexto >200 KB |
| Documentador | GPT-6 Luna (o Haiku 5.5 si es corto) | Igual que el implementador | Docstrings y guías si cambia la API o el CLI; el README lo redacta Opus |
| Auditor | Gemini 4 Neon (`gemini-4-neon-medium`; nunca high) | Antigravity CLI (`agy`), terminal interactiva fija o worker de Orca | Pre-revisión de planes y ADR + auditoría de cierre. Formato: Veredicto (APROBADO / APROBADO CON CONDICIONES / BLOQUEADO) + P0/P1/P2 × `aplicable-directo`/`escalar` + 2–3 preguntas de desafío. Nunca un "todo bien" sin mejoras |
- Los workers no hacen commit ni merge, no hacen push, no tocan rutas protegidas y no escriben fuera
  del repo. Trabajan en un worktree propio, rellenan su sección del ticket e informan con `worker_done`
  (incluida la salida real del comando de tests) o `ask`.
- No se envían follow-ups a un worker ocupado.
- Cortafuegos: 2 rondas fallidas seguidas → cambiar A↔B y trocear el ticket → si vuelve a fallar,
  consultar al usuario. No se cambia de implementador a mitad de fase salvo por el cortafuegos.

### Consulta obligatoria al usuario
Cambio de spec no previsto · decisión crítica o irreversible (arquitectura, modelos, datos, métricas,
umbrales, costes, nube, seguridad, borrados, pago, infraestructura, escritura fuera del repo salvo las
2 notas del proyecto en Obsidian) · ambigüedad con distinto impacto · alcance fuera de la sección
«Alcance» · **cierre de cada bloque** (el Orquestador presenta el veredicto y los hallazgos y espera el
visto bueno, aunque antes se haya pedido "revisa y cierra").

### Carriles
- **Completo** (flujo de abajo): cambio de SPEC o de contrato, rutas protegidas, métricas, cifras de
  `docs/resultados/` o alcance; ficheros críticos (despliegue y seguridad: `docker/`, `compose.yaml`,
  `.github/workflows/`, `frontend/vercel.json` y el CORS de `api/app.py`); o > 50 líneas / > 2 ficheros.
- **Rápido** (mantenimiento: `fix`/`refactor` de ≤ 50 líneas y ≤ 2 ficheros que no cumpla nada de lo
  anterior):
  - Se salta el ticket en `docs/tareas/`, el plan, la pre-revisión y la auditoría del Auditor.
  - Se mantiene: test que reproduce el fallo + arreglo mínimo en una sola entrega. El Orquestador
    comprueba que el test falla sin el arreglo (`git stash push -- <ficheros_de_producción>`), corre el
    comando de tests + `git diff --stat` y hace un único commit `fix(...)`/`refactor(...)` en rama corta;
    el merge sigue requiriendo visto bueno. **1 carril = 1 commit.**
  - Smoke real solo si toca `features/`, `models/` o `evaluation/`; `docker/humo.py` solo al redesplegar.
  - Se incrementa el contador de carriles en `MEMORY.md`; al llegar a 5 (o al abrir el siguiente bloque
    completo), auditoría por lotes.
  - **Escape:** si supera 50 líneas o 2 ficheros, o necesita tocar una ruta protegida o un contrato, se
    detiene y pasa al carril completo.

### Flujo
- **Regla de commits:** ningún commit sin lint + formato en verde (incluidos los `test` en rojo); todo
  otro commit (`feat`, `fix`, `refactor`, `docs`, `chore`) pasa el comando de tests completo.
0. Plan: el Orquestador trocea el bloque en tickets `T<N>` (criterios de aceptación, 200–400 líneas,
   skills indicadas) → pre-revisión del Auditor → aprobación del usuario → una rama por fase.
1. Rojo: tests (≥1 por CA, con negativos y bordes; cifras calculadas a mano) + stubs mínimos → fallan
   **por aserción**, nunca por import o colección → Entrega 1 con la salida de pytest. Si el ticket toca
   `features/`, `models/`, `evaluation/` o `api/servicio.py`: ≥1 test de propiedad con semilla fija
   (`numpy.random.default_rng(seed)` + `pytest.mark.parametrize`, sin `hypothesis`) sobre una
   invariante (no fuga, `lo_80 <= hi_80`, `order_qty >= 0`, coste ≥ 0, sin NaN) y datos sintéticos rápidos.
2. Revisión de tests del Orquestador:
   - Rechaza tautologías, mocks que sustituyen la lógica y aserciones débiles; en módulos críticos exige
     propiedades con semilla fija.
   - Todo límite, tope o valor derivado lleva un caso negativo de frontera que caería si se quitara el límite.
   - Bordes parametrizados por rama lógica (sin producto cartesiano); fixtures positivos con señal real,
     no degenerada.
   - Si aprueba → commit `test(T<N>): tests en rojo (Entrega 1)`.
3. Verde: implementación mínima hasta el comando de tests en verde. Cambiar un test exige `ask`. Los
   cambios solo de formato del linter se declaran.
4. Salida: tests en verde + smoke real + `git diff --stat` sin rutas protegidas → commit `feat(T<N>): …`
   (o `fix`/`refactor`/`docs`), con la línea `Co-Authored-By` del implementador y la del Orquestador.
5. Cierre de fase:
   - Re-ejecutar el comando de tests + smoke real tras el último commit y redactar el entregable.
   - Auditoría: verificación TDD ticket a ticket (commit test → feat, tests no relajados, ≥1 test por CA);
     P0/P1/P2 × `aplicable-directo` (solo código no protegido, nunca relaja tests) / `escalar` (rutas
     protegidas, SPEC o mejoras opcionales); 1 ronda (2 si hubo P0, **scope lock en ronda 2**: solo bugs
     o regresiones); con BLOQUEADO o P0 abierto no se avanza.
   - Filtro YAGNI (P2 y mejoras solo si reducen un riesgo real; si cambian la spec, al usuario) →
     consulta al usuario → diario, `MEMORY.md` (podado: solo estado vivo y contador de carriles) y
     notas de Obsidian → merge con visto bueno.

### Documentación del proyecto en Obsidian (solo Orquestador)
Excepción autorizada de escritura fuera del repo (solo el Orquestador, nunca workers, y **nunca** editar
la plantilla maestra de `Workflow/` sin permiso del usuario):
- `~/Documents/Obsidian/Diarios de Proyectos/DemandCast — Diario técnico.md` (sigue `Estructura Diarios.md`).
- `~/Documents/Obsidian/Stacks Proyectos/DemandCast — Stack y servicios.md` (sigue `Plantilla Stack y Servicios.md`).
Se actualizan al cerrar cada bloque (paso 5).
- **Solo lectura antes de proponer pagos o infraestructura:** `~/Documents/Obsidian/Stacks Proyectos/Pagos infraestructuras.md`
  (priorizar suscripciones `Activas` compartibles a coste marginal 0 €; solo se actualiza cuando el usuario
  confirme un alta, cambio o baja).

### Skills
- Instaladas en `.agents/skills/` (enlazadas desde `.claude/skills/`; versión fijada en `skills-lock.json`):
  `fastapi`, `fastapi-python`, `fastapi-templates` (API), `python-testing-patterns` (tests),
  `pandas-pro`, `pandas-data-analysis` (features/evaluación), `accessibility`, `frontend-design`,
  `seo` (dashboard) y `bash-defensive-patterns` (scripts).
- Cada ticket nombra en **Skills a usar** las que el worker lee antes de la Entrega 1
  (`.agents/skills/<x>/SKILL.md`).
- `AGENTS.md`, `SPEC.md` y `MEMORY.md` prevalecen sobre la skill. Una skill nunca justifica
  dependencias sin ADR.
- Prohibidas las skills o herramientas que envíen código o datos a servicios externos.

## Checklist del implementador antes de cada Entrega
1. Comando de tests con la salida real copiada en el ticket (en la Entrega 1, el fallo por aserción).
2. Sin fugas temporales: nada usa información posterior al origen; nunca splits aleatorios.
3. Solo lo del ticket: nada de fases futuras ni alcance extra; lo demás, con `ask` o en **Dudas**.
4. Tests de comportamiento real: aserción sobre el campo o la celda exacta (no sobre el documento
   entero), casos límite y cifras calculadas a mano; desempates explícitos donde haya ordenaciones.
5. Sin datos ni secretos en el worktree (`git status`); nunca `git add -A`; nunca leer ni imprimir `.env`.
6. Código nuevo en `src/demandcast/`, SQL numerado en `sql/` (ruta protegida: solo si el ticket lo pide).
7. Identificadores en inglés; comentarios, docstrings y mensajes en español.
