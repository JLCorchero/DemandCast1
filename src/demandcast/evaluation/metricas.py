"""Métricas de evaluación: WAPE, MAE y RMSE, globales y por grupo.

Funciones puras sobre DataFrames de pandas: sin E/S, sin DuckDB y sin efectos
secundarios. La clase ADI/CV² NO se calcula aquí: llega inyectada como mapeo
id → clase (Series indexada por id). La define la consulta sql/16 sobre
sales_eda, que termina en el origen de W1, ANTERIOR a todas las ventanas de
backtesting, así que usarla como agrupación fija no tiene fuga temporal.

Decisiones de la fase 2 (2026-11-20) que este módulo respeta:
- D6: se evalúan los (id, date) con real observado, y SOLO esos. Un día sin
  real (serie lanzada a mitad de horizonte: FOODS_3_595 en W1 tiene 16 reales
  de 28) no se evalúa ni se rellena con ceros. Pero la regla es asimétrica:
  TODO real debe tener su predicción. Si falta, es ValueError: un join inner
  haría desaparecer el error de ese día y un baseline que se olvide de las
  series difíciles parecería mejor de lo que es.
- Un forecast NaN también es ValueError. Según D2 una serie sin historia se
  predice como 0, así que un NaN solo puede venir de un fallo del baseline; si
  pasara, sumas y medias lo ignorarían mientras Σy sí contaría ese día, y el
  error del día fallido valdría 0 como si fuera un acierto.
- D4: cada llamada evalúa UNA ventana (todas sus series × días). La media de
  las 4 ventanas la agregará el runner del bloque 2.4; este módulo no agrega.
- WAPE (Σ|y - ŷ| / Σy) en vez de MAPE: con demanda intermitente el MAPE divide
  por cero cada día sin ventas; el denominador de la WAPE es el volumen total,
  así que los días a 0 no la rompen.

Contrato de entrada:
- predictions: [id, date, forecast] (la salida que producirán los baselines).
  Pueden traer (id, date) que no estén en actuals: no se evalúan.
- actuals: [id, date, sales]. Las columnas de grupo (cat_id, dept_id) se toman
  de actuals y no de las predicciones porque split_window las trae por defecto:
  están en las columnas mínimas del split.
- Las fechas se normalizan a datetime64[ns] ANTES de validar y de cruzar, así
  que un date de Python y un Timestamp del mismo día son la misma clave.
"""

import pandas as pd

from demandcast.evaluation.fechas import normalize_dates

# Columnas mínimas de cada entrada; el resto de columnas de actuals se conserva
# tras el join (cat_id, dept_id, ...) para las agrupaciones.
PREDICTION_COLUMNS = ("id", "date", "forecast")
ACTUAL_COLUMNS = ("id", "date", "sales")

# Orden fijo de las métricas: índice de global_metrics y columnas de los
# resultados por grupo, siempre precedidas de n_obs (el tamaño del grupo).
METRIC_NAMES = ("wape", "mae", "rmse")
GROUP_COLUMNS = ("n_obs", *METRIC_NAMES)

# Nombre de la clase ADI/CV² en el resultado, igual que en sql/16.
CLASS_COLUMN = "demand_class"

# Etiqueta de los ids que el mapeo de clases no conoce (D2: las series sin
# clasificar deben verse en los resultados, no desaparecer de ellos).
UNCLASSIFIED = "sin_clase"


def _prepare_input(df: pd.DataFrame, columns: tuple[str, ...], name: str) -> pd.DataFrame:
    """Valida columnas y claves únicas y devuelve el DataFrame con fechas normalizadas.

    Se normaliza ANTES de buscar duplicados: un mismo día que llega una vez como
    date de Python y otra como Timestamp es la misma clave, y solo se ve como
    duplicado cuando ya tiene un único tipo. Un (id, date) duplicado multiplicaría
    filas en el join y corrompería las métricas sin fallar en ningún otro sitio.
    """
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{name} necesita las columnas {missing} y tiene {sorted(df.columns)}.")
    df = normalize_dates(df)
    duplicated = int(df.duplicated(["id", "date"]).sum())
    if duplicated:
        raise ValueError(
            f"{name} tiene {duplicated} claves (id, date) duplicadas: "
            "inflarían el join y corromperían las métricas."
        )
    return df


def _evaluation_rows(predictions: pd.DataFrame, actuals: pd.DataFrame) -> pd.DataFrame:
    """Una fila por real observado, con su predicción al lado (decisión D6).

    El join parte de los reales (left): cada real conserva su fila y recibe el
    forecast de su (id, date). Si algún real se queda sin forecast, o si hay
    algún NaN en forecast o en sales, es ValueError con ejemplos. Las
    predicciones sin real (días previos al lanzamiento, ids sobrantes) no
    entran: no hay nada con qué compararlas.

    El resultado conserva todas las columnas de actuals para las agrupaciones;
    de predictions solo cruza forecast, porque una columna homónima extra
    (p. ej. un cat_id propio) sería sufijada por merge y confundiría al resto.
    """
    predictions = _prepare_input(predictions, PREDICTION_COLUMNS, "predictions")
    actuals = _prepare_input(actuals, ACTUAL_COLUMNS, "actuals")
    if predictions["forecast"].isna().any():
        raise ValueError(
            f"predictions tiene {int(predictions['forecast'].isna().sum())} forecast NaN: "
            "un NaN contaría como acierto. Una serie sin historia se predice como 0 (D2)."
        )
    if actuals["sales"].isna().any():
        raise ValueError(f"actuals tiene {int(actuals['sales'].isna().sum())} sales NaN.")

    rows = actuals.merge(predictions[list(PREDICTION_COLUMNS)], on=["id", "date"], how="left")
    unpredicted = rows["forecast"].isna()
    if unpredicted.any():
        examples = rows.loc[unpredicted, ["id", "date"]].head(3)
        shown = ", ".join(f"({row.id}, {row.date:%Y-%m-%d})" for row in examples.itertuples())
        raise ValueError(
            f"{int(unpredicted.sum())} valores reales no tienen predicción (p. ej. {shown}): "
            "evaluar solo los días predichos escondería sus errores."
        )
    return rows


def _metrics_from_rows(sales: pd.Series, forecast: pd.Series) -> dict[str, float]:
    """WAPE, MAE y RMSE de dos Series alineadas (reales y predicciones).

    - WAPE = Σ|y - ŷ| / Σy, un ratio (0,4 = error del 40 % del volumen vendido).
      Con Σy = 0 la división es 0/0 y la métrica no está definida: se devuelve
      NaN. MAE y RMSE siguen siendo calculables.
    - MAE = media de |y - ŷ| y RMSE = raíz de la media de (y - ŷ)².
    - Sin filas, las tres son NaN: no hay nada que evaluar.
    - Las entradas no tienen NaN: _evaluation_rows lo garantiza.
    """
    errors = (sales - forecast).abs()
    total_sales = float(sales.sum())
    wape = float("nan") if total_sales == 0 else float(errors.sum() / total_sales)
    return {
        "wape": wape,
        "mae": float(errors.mean()),
        "rmse": float((errors**2).mean() ** 0.5),
    }


def _empty_result(group_name: str) -> pd.DataFrame:
    """Resultado por grupo sin filas pero con el contrato de columnas completo.

    Sin ningún real que evaluar, groupby devolvería un DataFrame sin columnas
    fiables; el runner confía en el contrato [n_obs, wape, mae, rmse], así que
    se devuelve la forma prometida.
    """
    dtypes = {"n_obs": "int64", "wape": "float64", "mae": "float64", "rmse": "float64"}
    empty = pd.DataFrame({column: pd.Series(dtype=dtypes[column]) for column in GROUP_COLUMNS})
    return empty.rename_axis(index=group_name)


def _by_group(rows: pd.DataFrame, labels: pd.Series, group_name: str) -> pd.DataFrame:
    """Métricas por grupo sobre las filas de evaluación ya construidas.

    Cada grupo se evalúa con la MISMA definición que global_metrics
    (_metrics_from_rows): en particular, un grupo con Σy = 0 sale con WAPE NaN
    y MAE/RMSE normales. labels alinea una etiqueta de grupo con cada fila; no
    admite NaN (el llamador la completa o la rechaza), así que ninguna fila se
    pierde y la suma de n_obs siempre es el total evaluado.
    """
    # Se agrupa por una Serie externa y no por una columna añadida al frame:
    # así los grupos no arrastran la etiqueta y apply nunca la ve dentro.
    groups = rows[["sales", "forecast"]].groupby(labels, sort=True)
    if groups.ngroups == 0:
        return _empty_result(group_name)
    metrics = groups.apply(
        lambda group: pd.Series(_metrics_from_rows(group["sales"], group["forecast"]))
    )
    result = metrics.assign(n_obs=groups.size())
    result.index.name = group_name
    return result[list(GROUP_COLUMNS)]


def global_metrics(predictions: pd.DataFrame, actuals: pd.DataFrame) -> pd.Series:
    """WAPE, MAE y RMSE de una evaluación completa (todas las series × días).

    - Entrada: predictions [id, date, forecast] y actuals [id, date, sales];
      las demás columnas de actuals se ignoran aquí (sirven a metrics_by_group).
    - Salida: Series con índice [wape, mae, rmse].
    - D6: se evalúan los días con real observado. ValueError si algún real no
      tiene predicción o si hay NaN en forecast o sales.
    - Si actuals está vacío, las tres métricas son NaN.
    - La media entre ventanas (cifra principal de D4) la agregará el runner.
    """
    rows = _evaluation_rows(predictions, actuals)
    return pd.Series(_metrics_from_rows(rows["sales"], rows["forecast"]))


def metrics_by_group(
    predictions: pd.DataFrame, actuals: pd.DataFrame, group_column: str
) -> pd.DataFrame:
    """WAPE, MAE y RMSE por cada valor de una columna de actuals (cat_id, dept_id).

    La columna de grupo se toma de actuals, no de las predicciones: split_window
    trae cat_id y dept_id por defecto (columnas mínimas del split), mientras
    que las predicciones solo traen [id, date, forecast].

    Devuelve un DataFrame con índice group_column y columnas [n_obs, wape,
    mae, rmse], ordenado por grupo. n_obs cuenta los (id, date) evaluados en
    cada grupo: una serie lanzada a mitad de horizonte aporta menos días y
    n_obs lo deja ver. La suma de n_obs es siempre el total evaluado.

    ValueError si group_column no está en actuals o si tiene NaN (esas filas
    desaparecerían de todos los grupos), además de los errores de D6.
    """
    if group_column not in actuals.columns:
        raise ValueError(
            f"La columna de grupo {group_column!r} no está en actuals: "
            f"tiene {sorted(actuals.columns)}."
        )
    if actuals[group_column].isna().any():
        raise ValueError(
            f"actuals tiene {int(actuals[group_column].isna().sum())} valores NaN en "
            f"{group_column!r}: esas filas no pertenecerían a ningún grupo."
        )
    rows = _evaluation_rows(predictions, actuals)
    return _by_group(rows, rows[group_column], group_name=group_column)


def metrics_by_class(
    predictions: pd.DataFrame, actuals: pd.DataFrame, classes: pd.Series
) -> pd.DataFrame:
    """WAPE, MAE y RMSE por clase ADI/CV² (smooth, intermittent, erratic, lumpy,
    no_sales) y por la etiqueta UNCLASSIFIED ("sin_clase").

    classes: Series indexada por id cuyo valor es la clase, sin ids duplicados
    en el índice. La inyecta el runner; este módulo no ejecuta SQL ni abre la
    base (la clase viene de sql/16 sobre sales_eda, anterior a las ventanas).

    Devuelve lo mismo que metrics_by_group con índice demand_class.

    Los ids que no están en el mapeo forman su propia fila "sin_clase": es el
    caso real de la serie lanzada tras el corte de la EDA (FOODS_3_595 en W1),
    que sales_eda no clasifica. Así su error cuenta, queda señalado (D2) y la
    suma de n_obs de las filas cuadra con el total evaluado.
    """
    if classes.index.duplicated().any():
        raise ValueError(
            "classes tiene ids duplicados en el índice: un id no puede tener dos clases."
        )
    rows = _evaluation_rows(predictions, actuals)
    # Series.map con un índice duplicado elige un valor en silencio (verificado
    # en pandas 3.1), por eso el duplicado se rechaza antes, con error claro.
    labels = rows["id"].map(classes).fillna(UNCLASSIFIED)
    return _by_group(rows, labels, group_name=CLASS_COLUMN)
