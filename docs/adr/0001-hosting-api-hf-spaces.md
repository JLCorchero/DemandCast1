# ADR 0001 — Hosting de la API en Hugging Face Spaces (bloque 8)

- **Estado:** propuesto (pendiente de la pre-revisión de Neon y del visto bueno del usuario)
- **Fecha:** 2026-12-08
- **Decisores:** usuario + Orquestador; comparación de opciones del Auditor (Neon, 2026-12-08)

## Contexto

La API (FastAPI + LightGBM, imagen de ~740 MB, ~257 MiB de RAM, ~14 s hasta healthy) está en Azure
Container Apps (Consumption, 0–1 réplicas). Cuesta 0 €, pero escala a cero tras ~4,5 min sin tráfico y la
primera petición tarda ~25 s. El dashboard (Vercel) carga al instante con el resumen de respaldo, pero
producto, previsión y SHAP esperan ese arranque.

Restricciones de `~/Documents/Obsidian/Stacks Proyectos/Pagos infraestructuras.md`:
- reutilizar primero lo `Activo` y compartible;
- calcular el coste marginal frente al objetivo global del portfolio (≤ 20 €/mes);
- **tope duro obligatorio** (prepago o corte automático; las alertas no cuentan);
- reproducibilidad local a 0 €.

Además, los artefactos derivados de M5 no se publican (`MEMORY.md`: licencia de M5).

## Opciones consideradas

| Opción | Coste marginal | Tope duro | Arranque en frío | Motivo del descarte |
|---|---|---|---|---|
| ACA con `min-replicas 1` | supera la concesión gratuita | no (solo alerta de 5 €) | 0 s | sin tope duro |
| Fly.io, 1 máquina de 512 MB | ~3,69 $/mes (región más barata) | **no** (ni alertas; los créditos no cortan) | 0 s | incumple §6.3 |
| Railway Hobby (Ámsterdam) | ~5 $/mes | sí, mínimo 10 $/mes | 0 s | 2.ª opción: cuesta dinero y GHCR privado exige Pro |
| Sliplane Starter (Alemania) | ~10,9 €/mes con IVA | sí (tarifa plana) | 0 s | 3.ª opción: supera el objetivo global salvo que se comparta |
| VPS propio | ~5–7 €/mes | sí (precio fijo) | 0 s | mantenimiento (parches, TLS, seguridad) para una sola API |
| Render, DO App Platform, Koyeb, Lightsail, Scaleway | 2,7–7 $/mes | no (excedente de egress sin corte) | variable | sin tope duro |
| **Hugging Face Spaces Docker (`cpu-basic`)** | **0 €** (HF PRO ya activa por FinRAG; `cpu-basic` no factura cómputo) | **sí, natural** (hardware gratuito: no hay nada que facturar) | duerme tras **48 h** sin visitas | **elegida** |

Las tarifas de Fly.io se verificaron en su documentación oficial el 2026-12-08. Las de Railway, Sliplane y
el resto las verificó Neon en las webs oficiales ese mismo día.

## Decisión

Servir la API desde un **Space Docker público** de Hugging Face (`cpu-basic`: 2 vCPU y 16 GB) con la misma
imagen base que `docker/api.Dockerfile`. Detalles:
- **Artefactos fuera del Space:** el Space es público para que el navegador lo llame sin token, así que
  `artifacts/forecast/` (62 MB) va a un **repositorio privado de modelos** de la misma cuenta.
  - El contenedor lo descarga al arrancar con `urllib` (sin dependencias nuevas), con un token de solo
    lectura guardado como secreto del Space.
  - La revisión del repo se fija con un commit concreto.
  - Sin `DEMANDCAST_ARTIFACTS_REPO`, la API usa la carpeta local como hoy (reproducible a 0 €).
- **Mantener la API caliente:** un workflow programado de GitHub Actions (0 €, sin cuenta nueva) llama a
  `/health` cada hora. Así el Space no llega a las 48 h de inactividad y hay un aviso si falla.
- **Observabilidad:** un middleware sin dependencias escribe una línea JSON por petición en stdout
  (`endpoint`, `method`, `status`, `latency_ms`, `n_ids`, `model_version`; sin cuerpo ni IP). La recogen
  los logs nativos del Space.
- **CORS:** en el Space, `DEMANDCAST_CORS_ORIGINS=https://demand-cast1.vercel.app` (sin `localhost`).
- **Plan B:** Azure ACA se queda como está (0–1 réplicas, 0 €). Volver es cambiar `VITE_API_URL` en Vercel.

## Consecuencias

- Coste marginal de 0 € y tope duro natural. El total del portfolio no cambia (~9–12 €/mes).
- La región es EE. UU.: unos 100 ms más de latencia desde España, despreciables frente a los 25 s de hoy.
- Dependemos de la política de Hugging Face sobre `cpu-basic` y la suspensión por inactividad. Si cambia,
  volvemos al plan B.
- GitHub pausa los workflows programados de un repo público tras 60 días sin actividad. Si se pausa el de
  uptime, el Space dormirá tras 48 h y la primera visita esperará el arranque (contenedor + descarga de
  62 MB). Se reactiva a mano (`workflow_dispatch` o «Enable workflow»). Un monitor externo gratuito
  queda como alternativa si se quiere cero mantenimiento.
- El token de lectura no se reenvía en la redirección de LFS al CDN (`add_unredirected_header`).
- Aparecen un secreto nuevo (el token de lectura del repo privado, solo en el Space) y un paso de
  publicación (subir los artefactos al repo privado y el código al Space).
- `docker/humo.py` sigue valiendo contra el Space (`API_URL=…`).
- Hay que actualizar la guía de despliegue, el README, `MEMORY.md` §6 y §7 y la URL de respaldo de
  `frontend/src/lib/api.ts`.
- «Pagos infraestructuras» solo se actualiza (añadir DemandCast a HF PRO) cuando el usuario confirme el alta.
