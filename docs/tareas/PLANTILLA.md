# Ticket T<N> (<bloque>): <título>

Estado: plan | rojo | tests aprobados | verde | auditado | aprobado
Implementador: <A · Claude Haiku 5.5 | B · GPT-6 Luna> · Rama/worktree: <...>

## Spec (Orquestador)

**Objetivo:** <una o dos frases>

**Contexto mínimo:** <qué leer además de MEMORY.md, SPEC.md y AGENTS.md; contratos que se usan>

**Skills a usar:** <skills de `.agents/skills/` que el worker lee antes de la Entrega 1; «ninguna» si no aplica>

**Alcance**
- Incluido: <...>
- Excluido / no tocar: <...> (y siempre las rutas protegidas de `AGENTS.md`)

**Decisiones e invariantes que aplican:** <de MEMORY.md §3 / SPEC.md / ADR>

**Criterios de aceptación** (cada uno con ≥1 test)
- [ ] CA1: <comportamiento observable y verificable>
- [ ] CA2: <...>

**Casos negativos y de borde obligatorios:** <...>

**Test de propiedad** (obligatorio si toca `features/`, `models/`, `evaluation/` o `api/servicio.py`):
<invariante + semilla fija; datos sintéticos, < 5 s>

**Smoke real:** <qué regenera y compara el Orquestador; ver `AGENTS.md`>

## Dudas (worker → Orquestador/Usuario)

<vacío si no hay; si hay alguna, `ask` y parar>

## Entrega 1 · Rojo (worker)

- Tests por CA: <CA1 → test_..., CA2 → test_...>
- Stubs creados: <...>
- Salida de pytest (fallo por aserción, no por import): <copiar salida real>

## Revisión de tests (Orquestador)

<"Aprobados" o cambios numerados> · Commit: `test(T<N>): tests en rojo (Entrega 1)` <hash>

## Entrega 2 · Verde (worker)

- Archivos creados/modificados: <...>
- Comando de tests: <copiar salida real>
- Skills usadas y qué cambió por ellas: <...>
- Cambios solo de formato del linter: <...>
- Desviaciones del ticket y motivo: <...>

## Salida (Orquestador)

- Smoke real: <resultado>
- `git diff --stat` (sin rutas protegidas): <...>
- Commit: `feat(T<N>): <mensaje>` <hash>

## Borrador de ficha (worker)

**Qué hace:** <2-3 frases llanas>

**Cómo funciona:** <pasos clave>

**Por qué así:** <decisiones y alternativas descartadas>

**Preguntas de entrevista:** <2-3 con respuesta breve>

## Auditoría de cierre (Auditor, solo en el último ticket de la fase)

Veredicto: <APROBADO | APROBADO CON CONDICIONES | BLOQUEADO>
- P0/P1/P2 × directo/escalar: <...>
- Verificación TDD (commit test → feat, tests no relajados, ≥1 test por CA): <...>
- Preguntas de desafío: <2-3>

## Cierre (Orquestador)

<filtro YAGNI de los P2, visto bueno del usuario, "Aprobado", ficha en el diario y MEMORY.md>
