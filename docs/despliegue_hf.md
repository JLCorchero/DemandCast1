# Despliegue de la API en Hugging Face Spaces (bloque 8)

Desde el bloque 8 la API se sirve desde un **Space Docker público** de Hugging Face
(`JLCorchero/demandcast-api`, hardware `cpu-basic`: 2 vCPU y 16 GB) a **0 € marginales**, porque HF PRO
ya está activa por FinRAG. Decisión y alternativas en [ADR 0001](adr/0001-hosting-api-hf-spaces.md).
Azure Container Apps queda como **plan B** ([despliegue.md](despliegue.md)).

- **URL de la API:** <https://jlcorchero-demandcast-api.hf.space> (`/docs`, `/health`).
- **Artefactos:** repo **privado** de modelos `JLCorchero/demandcast-artefactos`. El Space es público y no
  los contiene: la API los descarga al arrancar (`src/demandcast/api/descarga.py`).
- **Dashboard:** Vercel con `VITE_API_URL` apuntando al Space.
- **Mantener caliente:** `.github/workflows/uptime.yml` llama a `/health` cada hora.

## 1. Requisitos

- `uv` (el CLI de Hugging Face se usa con `uvx --from huggingface_hub hf`, sin instalarlo en el proyecto).
- Sesión iniciada: `uvx --from huggingface_hub hf auth login` (token con permiso de escritura, solo en el
  Mac; nunca en el repo).

## 2. Repo privado de artefactos

```bash
uvx --from huggingface_hub hf repos create JLCorchero/demandcast-artefactos --private
uvx --from huggingface_hub hf upload JLCorchero/demandcast-artefactos artifacts/forecast . \
  --exclude "reference_forecast.parquet" --commit-message "Artefactos del entrenamiento final (5.2)"
```

Anota el **hash del commit** que devuelve: es la revisión fijada (`DEMANDCAST_ARTIFACTS_REVISION`).
`reference_forecast.parquet` no se sube, porque solo sirve para la prueba de humo local.

Crea en la web de HF un **token fine-grained de solo lectura** limitado a ese repo. Es el que usará el Space.

## 3. Space

```bash
uvx --from huggingface_hub hf repos create JLCorchero/demandcast-api --repo-type space --space-sdk docker
docker/publicar_hf.sh            # arma el repo del Space (sin artefactos ni datos) y lo sube
```

En *Settings → Variables and secrets* del Space:

| Nombre | Tipo | Valor |
|---|---|---|
| `HF_TOKEN` | secreto | token fine-grained de solo lectura del repo de artefactos |
| `DEMANDCAST_ARTIFACTS_REPO` | variable | `JLCorchero/demandcast-artefactos` |
| `DEMANDCAST_ARTIFACTS_REVISION` | variable | hash del commit de los artefactos |
| `DEMANDCAST_CORS_ORIGINS` | variable | `https://demand-cast1.vercel.app` |

`docker/publicar_hf.sh --dry-run <carpeta>` arma el repo sin subirlo, para revisarlo antes.

## 4. Comprobación

```bash
API_URL=https://jlcorchero-demandcast-api.hf.space DEMO_URL=https://demand-cast1.vercel.app \
  uv run python docker/humo.py
```

- **CORS:** desde `https://demand-cast1.vercel.app` hay cabecera `access-control-allow-origin`; desde
  `http://localhost:5173`, ninguna.
- **Logs:** pestaña *Logs* del Space; hay una línea JSON por petición (`endpoint`, `status`, `latency_ms`…).

## 5. Dashboard

En Vercel, `VITE_API_URL=https://jlcorchero-demandcast-api.hf.space` en *Production* y *Preview*;
después, *Redeploy*.

## 6. Actualizar y volver atrás

- **Código nuevo:** `docker/publicar_hf.sh` (el Space se reconstruye solo).
- **Artefactos nuevos:** sube una versión nueva al repo privado y cambia `DEMANDCAST_ARTIFACTS_REVISION`;
  para volver atrás, la revisión anterior.
- **Plan B:** pon `VITE_API_URL` con la URL de Azure en Vercel y redespliega (guía en `despliegue.md`).

## 7. Problemas típicos

- **El Space no arranca y el log dice «Se necesita configurar el token HF_TOKEN»:** falta el secreto.
- **«No se pudo consultar el repositorio …»:** token sin acceso al repo privado, o revisión inexistente.
- **El workflow de uptime está en pausa:** GitHub pausa los cron de repos públicos tras 60 días sin
  actividad. Se reactiva con *Enable workflow* en la pestaña *Actions* o lanzándolo a mano.
