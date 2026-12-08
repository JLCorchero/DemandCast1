# Despliegue de DemandCast en Azure Container Apps

> **Desde el bloque 8 (2026-12) la API se sirve desde Hugging Face Spaces** ([despliegue_hf.md](despliegue_hf.md),
> [ADR 0001](adr/0001-hosting-api-hf-spaces.md)). Esta guía describe el **plan B** en Azure, que sigue a 0 €.

Guía paso a paso para publicar la API en Azure y el dashboard en Vercel, pensada para alguien que
no ha usado Azure. Objetivo: **0 €/mes** (escala a cero, dentro de la cuota gratuita) y una alerta de
presupuesto de 5 €/mes.

Arquitectura: la API va en una imagen **privada** en GHCR (`demandcast-api`) que Azure Container
Apps descarga con un token de solo lectura; es pública (se ve su `/docs`) y admite CORS. El
dashboard (SPA React en `frontend/`) es estático y se publica en **Vercel** (plan gratuito), que lo
compila desde GitHub; llama a la API desde el navegador por su URL pública. La API se construye y
se sube desde el Mac y se despliega a mano con `az`; la CI no tiene credenciales de Azure.

Cada comando `az` lleva su **Fuente** (página de Microsoft Learn que confirma la sintaxis). Donde
una opción no se ha podido confirmar en la documentación, se marca con **[no confirmado]**.

## Variables de shell

Pégalas al principio de cada sesión de terminal. **Ningún valor es secreto**: el token y el correo
se piden por teclado más abajo, nunca se escriben en un comando ni en un archivo.

```bash
export RG="demandcast-rg"                  # grupo de recursos
export LOCATION="westeurope"               # se decide en la sección 2
export ENV_NAME="demandcast-env"           # entorno de Container Apps
export GHCR_OWNER="jlcorchero"             # propietario en GHCR (minúsculas)
export GHCR_USER="JLCorchero"              # usuario de GitHub (para el token de lectura)
export API_APP="demandcast-api"
export TAG="$(git rev-parse --short HEAD)" # debe coincidir con el SHA que imprimió docker/publicar.sh
export PATH="/Applications/Docker.app/Contents/Resources/bin:$PATH"   # Docker en el Mac
```

## 1. Requisitos

1. **Cuenta de Azure con una suscripción.** Se crea en <https://azure.microsoft.com/free/>
   (pide una tarjeta para verificar la identidad). Fuente de los requisitos:
   [Quickstart: desplegar una imagen existente](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image).

2. **Instalar `az` (Azure CLI).** Se usa `uv tool` (la vía del despliegue del 2026-11-25, `az`
   2.93.0); la oficial está en
   [Install Azure CLI on macOS](https://learn.microsoft.com/en-us/cli/azure/install-azure-cli-macos).
   Queda aislado en `~/.local` y se quita con `uv tool uninstall azure-cli`. En el Mac Intel hay
   que hacer dos apaños:

   ```bash
   uv tool install azure-cli --with "cryptography<49" --with pip
   export PATH="$HOME/.local/bin:$PATH"
   ```

   - `cryptography<49`: la versión 49 y posteriores no publican rueda para macOS x86_64, y
     compilarla exige Rust y OpenSSL. Es el mismo problema que el extra `experimentos` con MLflow.
   - `pip`: los entornos de `uv` no lo traen, y `az extension add` lo usa para instalar las
     extensiones (sin él: `No module named pip`).

   Comprueba la instalación con `az version`.

3. **Iniciar sesión y preparar la suscripción:**

   ```bash
   az login
   ```
   Fuente: [Quickstart: desplegar una imagen existente](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image#setup).

   ```bash
   az extension add --name containerapp --upgrade
   ```
   Fuente: la misma página (apartado «Setup»).

   **Con `az` instalado con `uv` en el Mac Intel**, `az extension add` lanza `pip install --target`,
   que vuelve a resolver las dependencias de la extensión e intenta compilar `cryptography` 50
   (falla en `openssl-sys`). Hay que limitarla con una restricción de pip:

   ```bash
   echo "cryptography<49" > /tmp/pip-constraints.txt
   PIP_CONSTRAINT=/tmp/pip-constraints.txt az extension add --name containerapp --upgrade
   ```

   Comprobación: `az extension list -o table` muestra `containerapp`. En el despliegue se instaló
   la 1.3.0b6.

   ```bash
   az provider register --namespace Microsoft.App --wait
   az provider register --namespace Microsoft.OperationalInsights --wait
   ```
   Fuente: la misma página; la opción `--wait` está en la
   [referencia de `az provider register`](https://learn.microsoft.com/en-us/cli/azure/provider#az-provider-register).
   Se registran una sola vez por suscripción; `Microsoft.OperationalInsights` hace falta aunque
   luego no usemos Log Analytics.

## 2. Región

Lista dónde está disponible el tipo de recurso `managedEnvironments` de `Microsoft.App`:

```bash
az provider show --namespace Microsoft.App \
  --query "resourceTypes[?resourceType=='managedEnvironments'].locations | [0]" -o tsv
```

Fuente: [`az provider show`](https://learn.microsoft.com/en-us/cli/azure/provider#az-provider-show)
(la consulta JMESPath con `resourceTypes[?...]` sigue el ejemplo de
[`az provider list`](https://learn.microsoft.com/en-us/cli/azure/provider#az-provider-list)).
**[no confirmado]** el texto exacto de la lista: esta consulta no se ha podido ejecutar sin `az`.
Los nombres salen con espacios y mayúsculas (por ejemplo `West Europe`).

**Regla:** si aparece `Spain Central`, usa `export LOCATION="spaincentral"`; si no,
`export LOCATION="westeurope"`.

## 3. Imágenes

1. **Sesión en GHCR con permiso de escritura** (solo la primera vez; la hace el usuario):

   ```bash
   gh auth refresh -s write:packages
   gh auth token | docker login ghcr.io -u "$GHCR_USER" --password-stdin
   ```

   Fuente: [Working with the Container Registry](https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry)
   (el `docker login ghcr.io --password-stdin` y el ámbito `write:packages`).

2. **Construir y subir** (árbol de Git limpio; el script aborta si no):

   ```bash
   docker/publicar.sh            # construye la imagen de la API y la sube
   docker/publicar.sh --no-push  # solo construye y etiqueta en local
   ```

   Etiqueta la imagen con el SHA corto de Git y con `latest`. Despliega siempre con el SHA
   (`TAG`, definido arriba): debe ser el mismo que imprimió el script.

3. **Comprobar que el paquete es privado** (debe imprimir `private`):

   ```bash
   gh api "/users/$GHCR_OWNER/packages/container/demandcast-api" --jq .visibility
   ```

   Un paquete nuevo es privado por defecto (misma página de GitHub). Los artefactos llevan
   historia de M5: nunca deben ser públicos. Un 404 antes de la primera subida es
   normal.

4. **Token de solo lectura para Azure.** Azure necesita credenciales para descargar la imagen.
   - **Elección:** un *personal access token (classic)* con **solo `read:packages`**. GitHub
     indica que *"GitHub Packages solo admite autenticación con un personal access token
     (classic)"*: los tokens granulares no sirven para GHCR. Fuente: la página de GitHub citada.
   - Créalo en GitHub: *Settings → Developer settings → Personal access tokens → Tokens
     (classic) → Generate new token*. Marca solo `read:packages` y **pon una caducidad** (90 días,
     por ejemplo; nunca «sin caducidad»). Apunta la fecha para renovarlo.
   - Limitación: un token classic da lectura a **todos** los paquetes privados a los que tu
     usuario tiene acceso, no solo a estos dos. Por eso solo `read:packages`, con caducidad, y
     guardado únicamente como secreto de las apps (nunca en Git).
   - Pídelo por teclado (sin eco) en la misma terminal donde vayas a desplegar:

   ```bash
   echo -n "Token de GHCR (read:packages): "; read -rs GHCR_TOKEN; echo
   ```

## 4. Infraestructura

Orden obligatorio: grupo → entorno → API → leer su dirección → dashboard en Vercel → CORS de la API.

1. **Grupo de recursos:**

   ```bash
   az group create --name "$RG" --location "$LOCATION"
   ```
   Fuente: [Quickstart](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image#create-an-azure-resource-group).

2. **Entorno de Container Apps** (Consumption, **sin Log Analytics**, así no hay coste de
   ingesta de logs):

   ```bash
   az containerapp env create \
     --name "$ENV_NAME" \
     --resource-group "$RG" \
     --location "$LOCATION" \
     --logs-destination none
   ```
   Fuente: [`az containerapp env create`](https://learn.microsoft.com/en-us/cli/azure/containerapp/env#az-containerapp-env-create)
   (`--logs-destination {azure-monitor, log-analytics, none}`; por defecto `log-analytics`).
   Nota: por defecto el entorno es de «perfiles de carga» (`--enable-workload-profiles` = true),
   que incluye el perfil **Consumption**. Mientras no crees perfiles dedicados, solo pagas
   Consumption y no hay tarifa de gestión (ver
   [Billing](https://learn.microsoft.com/en-us/azure/container-apps/billing)). El nombre de la
   opción está en la referencia; que no aparezca ningún perfil dedicado conviene comprobarlo en el
   portal tras crearlo.

3. **App de la API** (imagen privada, pública hacia fuera, escala 0-1):

   ```bash
   az containerapp create \
     --name "$API_APP" \
     --resource-group "$RG" \
     --environment "$ENV_NAME" \
     --image "ghcr.io/$GHCR_OWNER/demandcast-api:$TAG" \
     --registry-server ghcr.io \
     --registry-username "$GHCR_USER" \
     --registry-password "$GHCR_TOKEN" \
     --ingress external --target-port 8000 \
     --cpu 0.5 --memory 1.0Gi \
     --min-replicas 0 --max-replicas 1
   ```
   Fuente: [`az containerapp create`](https://learn.microsoft.com/en-us/cli/azure/containerapp#az-containerapp-create)
   (ejemplo con `--registry-*`, `--ingress`, `--target-port`, `--cpu`, `--memory`,
   `--min-replicas`, `--max-replicas`) y el
   [Quickstart con registro privado](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image).
   Azure guarda la contraseña como secreto de la app. La contraseña va en la variable
   `GHCR_TOKEN` (leída con `read -rs`), nunca escrita en el comando. 0,5 vCPU / 1 GiB: la API usa
   ~257 MiB y arranca (`healthy`) en unos 14 s.

4. **Leer la dirección (FQDN) de la API:**

   ```bash
   export API_FQDN="$(az containerapp show --name "$API_APP" --resource-group "$RG" \
     --query properties.configuration.ingress.fqdn -o tsv)"
   echo "$API_FQDN"
   ```
   Fuente: [`az containerapp show`](https://learn.microsoft.com/en-us/cli/azure/containerapp#az-containerapp-show)
   y la ruta `properties.configuration.ingress.fqdn` del ejemplo de `az containerapp create`
   (mismo enlace que el paso 3); `-o tsv` y `--query` son opciones globales.

5. **Dashboard en Vercel** (desde el navegador; comprobado el 2026-11-29):
   1. <https://vercel.com> → *Sign up* con GitHub → *Add New… → Project* → importa el repositorio.
   2. **Root Directory:** `frontend`. Vercel detecta Vite: build `npm run build`, salida `dist`.
   3. **Environment Variables:** `VITE_API_URL` = `https://$API_FQDN` (sin barra final ni `/docs`),
      en *Production* y *Preview*. Se lee al compilar: si cambia, hay que volver a desplegar.
   4. *Deploy*. Anota la URL (`https://<proyecto>.vercel.app`) en `DASHBOARD_URL`.

   `frontend/vercel.json` reescribe las rutas a `index.html`; `frontend/public/config.js` va vacío
   (en Docker lo rellena `entrypoint.sh`), así que en Vercel manda `VITE_API_URL`. Cada push a
   `main` vuelve a desplegar el dashboard.

6. **CORS de la API restringido al dashboard:**

   ```bash
   export DASHBOARD_URL="https://<proyecto>.vercel.app"
   az containerapp update --name "$API_APP" --resource-group "$RG" \
     --set-env-vars "DEMANDCAST_CORS_ORIGINS=$DASHBOARD_URL,http://localhost:5173"
   ```
   Fuente: [`az containerapp update`](https://learn.microsoft.com/en-us/cli/azure/containerapp#az-containerapp-update)
   (`--set-env-vars`). Lista separada por comas; sin la variable, la API admite `*`. Las URL de
   *Preview* de Vercel cambian en cada despliegue y quedan fuera: para probarlas, añádelas o usa
   `*` temporalmente. Después, `unset GHCR_TOKEN`.

7. **Direcciones públicas:**

   ```bash
   echo "API:       https://$API_FQDN/docs"
   echo "Dashboard: $DASHBOARD_URL"
   ```

## 5. Comprobación

1. **Salud de la API** (la primera petición puede tardar varios segundos: arranque en frío):

   ```bash
   curl -s "https://$API_FQDN/health"
   ```

2. **Humo completo** desde el Mac, **con los artefactos locales**
   (`artifacts/forecast/reference_forecast.parquet`; la imagen no lo lleva). `humo.py` compara
   lo que sirve la API de Azure con ese archivo:

   ```bash
   API_URL="https://$API_FQDN" DEMO_URL="$DASHBOARD_URL" uv run python docker/humo.py
   ```

   Debe terminar con `Todo correcto.` y código 0. `DASHBOARD_URL` es la de la sección 4, paso 6. El
   paso de la demo pide `/healthz`: la API no lo tiene (daría 404) y en Vercel cualquier ruta
   devuelve `index.html` con 200, así que solo confirma que el dashboard se está sirviendo. Que
   funcione se comprueba en el navegador: carga sin errores en la consola, la pestaña Red muestra
   `/health`, `/overview`, `/series` y `/summary` con 200 y cabecera
   `access-control-allow-origin`, y un producto muestra previsión y SHAP.

3. **Arranque en frío.** Espera más de 15 minutos sin tráfico (las réplicas bajan a cero) y mide:

   ```bash
   time curl -s -o /dev/null -w "%{http_code}\n" "https://$API_FQDN/health"
   ```

   Apunta el tiempo en el README. Comprueba también en el navegador, con la API dormida, que el
   dashboard carga al instante (resumen de respaldo), muestra el aviso «Despertando la API…» y
   pasa a «listo» sin error (el dashboard espera hasta 60 s a `/health`).

4. **Logs** (sin Log Analytics, solo en directo):

   ```bash
   az containerapp logs show --name "$API_APP" --resource-group "$RG" --follow --tail 30
   ```
   Fuente: [`az containerapp logs show`](https://learn.microsoft.com/en-us/cli/azure/containerapp/logs#az-containerapp-logs-show)
   (`--follow`, `--tail` 0-300, `--type console|system`; muestra una sola revisión y réplica). Si
   no hay réplica porque está a cero, haz antes un `curl` para despertarla.

## 6. Actualizar y volver atrás

1. Construye y sube la versión nueva (`docker/publicar.sh`) y anota su SHA corto en `NEW_TAG`.
   Actualiza la API (el dashboard lo vuelve a desplegar Vercel con cada push a `main`):

   ```bash
   export NEW_TAG="<sha corto nuevo>"
   az containerapp update --name "$API_APP" --resource-group "$RG" \
     --image "ghcr.io/$GHCR_OWNER/demandcast-api:$NEW_TAG"
   ```
   Fuente: [`az containerapp update`](https://learn.microsoft.com/en-us/cli/azure/containerapp#az-containerapp-update)
   (`--image`). El registro y su secreto ya están guardados en la app: no hace falta repetirlos.

2. **Volver a la versión anterior:** repite el comando con la etiqueta anterior (por eso se
   publica con SHA además de `latest`; **despliega siempre con el SHA**, no con `latest`, para
   poder volver). Con la misma etiqueta (`latest` otra vez) Container Apps no ve cambios en la
   plantilla, no crea una revisión nueva y la imagen nueva no se despliega:

   ```bash
   az containerapp update --name "$API_APP" --resource-group "$RG" \
     --image "ghcr.io/$GHCR_OWNER/demandcast-api:$OLD_TAG"
   ```

   Comprueba qué revisión está activa con:

   ```bash
   az containerapp revision list --name "$API_APP" --resource-group "$RG" -o table
   ```
   Fuente: [`az containerapp revision list`](https://learn.microsoft.com/en-us/cli/azure/containerapp/revision#az-containerapp-revision-list).
   (`-o table` es una opción global de salida.)

## 7. Coste

**Qué cubre la cuota gratuita.** En el plan Consumption, cada mes y **por suscripción** no se
cobra: los primeros **180.000 vCPU-segundos**, los primeros **360.000 GiB-segundos** y las
primeras **2 millones de peticiones HTTP**. Cuando una revisión está escalada a cero réplicas no
hay consumo de recursos. Fuente: [Billing in Azure Container Apps](https://learn.microsoft.com/en-us/azure/container-apps/billing).

**Por qué sale ~0 €.** Con `--min-replicas 0` la réplica de la API se apaga sin tráfico, así que
solo se consume mientras alguien la usa; con `--max-replicas 1` el consumo máximo es 0,5 vCPU y
1 GiB. Un mes entero encendida serían 2,6 millones de segundos: el tope de 1 réplica limita el
daño de un pico, y la cuota (180.000 vCPU-s a 0,5 vCPU son 100 horas de la API) cubre muchísimas
visitas de portfolio. No hay Log Analytics (`--logs-destination none`), que sería otro coste.
**Ojo:** si pones `--min-replicas 1`, la réplica queda encendida (a tarifa «idle» reducida) y
puedes agotar la cuota.

**Alerta de presupuesto de 5 €/mes.** Se crea **en el portal**, porque `az consumption budget
create` no admite avisos por correo
([referencia](https://learn.microsoft.com/en-us/cli/azure/consumption/budget#az-consumption-budget-create)):

1. <https://portal.azure.com> → buscar **Cost Management** → **Budgets** → **Add**.
2. Ámbito: tu **suscripción**. Nombre: `demandcast-5eur`. Periodo: **mensual**.
   Importe: **5** (€).
3. **Alert conditions:** tipo *Actual*, **80 %** del presupuesto y otra al **100 %**. En
   *Alert recipients* escribe tu correo (no lo guardes en el repositorio).
4. **Create.** Los presupuestos avisan, **no cortan el gasto**: si llega el correo, borra el
   despliegue (sección 9).

## 8. Problemas típicos

- **«Imagen privada no autorizada» / `401` / `denied` al crear la app:** el token está mal, ha
  caducado, no tiene `read:packages` o el usuario no coincide. Comprueba `GHCR_USER` (tu usuario
  de GitHub, no el propietario en minúsculas si fueran distintos), genera un token nuevo y
  vuelve a lanzar `az containerapp create`. Para una app ya creada, actualiza las credenciales
  con `az containerapp registry set` **[no confirmado]** (no se ha verificado su sintaxis; si no,
  borra y recrea la app).
- **La revisión no arranca:** mira los logs de sistema y de consola:

  ```bash
  az containerapp logs show --name "$API_APP" --resource-group "$RG" --type system --tail 50
  az containerapp logs show --name "$API_APP" --resource-group "$RG" --type console --tail 50
  ```
  Causas habituales: puerto de ingreso distinto del de la app (API 8000), memoria
  insuficiente o imagen `linux/arm64` en lugar de `linux/amd64` (el script ya construye amd64).
- **Las peticiones se quedan colgadas ~1 min justo después de `az containerapp update`:** es la
  retirada de la revisión anterior mientras entra la nueva. Se resuelve sola; espera ese minuto
  antes de pasar la prueba de humo (`docker/humo.py`) o de dar el despliegue por fallido.
- **El dashboard dice que no conecta con la API:** abre la consola del navegador.
  - Error de **CORS**: el origen del dashboard no está en `DEMANDCAST_CORS_ORIGINS` (paso 6 de la
    sección 4; ojo con las URL de *Preview*).
  - Llama a una URL equivocada: `VITE_API_URL` mal puesta en Vercel (debe ser
    `https://<fqdn de la API>` sin barra final ni `/docs`); corrígela y vuelve a desplegar.
  - Si la API estaba dormida, espera al aviso y pulsa «Reintentar».

## 9. Borrar todo

1. **Borrar el grupo de recursos** (elimina entorno, apps y secretos; no se puede deshacer):

   ```bash
   az group delete --name "$RG" --yes --no-wait
   ```
   Fuente: [Quickstart, «Clean up resources»](https://learn.microsoft.com/en-us/azure/container-apps/get-started-existing-container-image#clean-up-resources)
   (`az group delete --name`; `--yes` y `--no-wait` son opciones estándar de este comando
   **[no confirmado]** en esta guía, quítalas si `az` las rechaza).

2. **Revocar el token de GHCR:** GitHub → *Settings → Developer settings → Personal access tokens
   → Tokens (classic)* → *Delete* el token de lectura de DemandCast.

3. **Borrar la alerta de presupuesto** (opcional): *Cost Management → Budgets* → eliminar
   `demandcast-5eur`.

4. **Imágenes en GHCR** (opcional): GitHub → *Packages* → cada paquete → *Package settings →
   Delete this package*. El paquete `demandcast-demo`, que ya no se publica, sigue existiendo.

5. **Imágenes locales** (opcional):

   ```bash
   docker rmi "ghcr.io/$GHCR_OWNER/demandcast-api:$TAG"
   ```
