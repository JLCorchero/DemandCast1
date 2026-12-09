# AGENTS.md — DemandCast

Sistema de previsión diaria de demanda retail a 28 días (M5 Walmart: tienda `CA_1`, 3.049 series) con intervalos conformales (CQR), explicabilidad TreeSHAP y política de pedido optimizada en euros.

## Comandos principales
- `uv sync --all-extras` — instala el entorno Python 3.12 con dependencias bloqueadas (`uv.lock`).
- `uv run ruff check . && uv run ruff format --check . && uv run pytest` — lint, formato y suite de tests de backend.
- `cd frontend && npm ci && npm run build && node --test --experimental-strip-types src/lib/contrato.test.ts` — build y tests de contrato del dashboard.
- `docker compose up -d --wait && uv run python docker/humo.py` — levanta API + dashboard en local y verifica paridad numérica.

## Estructura
- `src/demandcast/` — features en DuckDB (`features/`), baselines + LightGBM directo y cuantílico + TreeSHAP (`models/`), backtesting/coste/bootstrap (`evaluation/`) y API FastAPI (`api/`).
- `sql/` — pipeline SQL numerado (`01–06` tablas/features, `10–19` análisis EDA, `20–21` backtesting).
- `frontend/` — dashboard React + TypeScript + Tailwind + Recharts (resumen, producto + SHAP, simulador What-If y backtesting).
- `docs/resultados/` — informes reproducibles y `resumen_backtesting.json` (fuente única de cifras).

## Invariantes del proyecto
- **Cero fugas temporales:** backtesting multi-origen móvil (W1–W4); nunca splits aleatorios ni features que usen datos posteriores al origen.
- **Cero cifras inventadas:** todo número en README, API y dashboard procede de `docs/resultados/` o de inferencia real sobre artefactos.
- **Paridad de contratos:** cualquier cambio en `src/demandcast/api/esquemas.py` o `resumen_backtesting.json` debe mantener en verde `tests/test_contrato_frontend.py` y `frontend/src/lib/contrato.test.ts`.
- **Higiene de Git:** sin datos brutos, artefactos ni secretos en el repositorio (`data/`, `artifacts/`, `mlruns/`, `.env`).
- **Idioma:** español en documentación, comentarios y mensajes; inglés en identificadores de código.
