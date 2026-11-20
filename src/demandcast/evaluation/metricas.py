"""Métricas de evaluación: WAPE, MAE y RMSE, globales y por grupo.

Funciones puras sobre DataFrames de pandas: sin E/S, sin DuckDB y sin efectos
secundarios. La clase ADI/CV² NO se calcula aquí: llega inyectada como mapeo
id → clase (Series indexada por id). La define la consulta sql/16 sobre
sales_eda, que termina en el origen de W1, ANTERIOR a todas las ventanas de
backtesting, así que usarla como agrupación fija no tiene fuga temporal.

Decisiones de la fase 2 (2026-11-20) que este módulo respeta:
- D6: solo se evalúan los (id, date) con real observado, implementado con un
  join inner por (id, date). La serie lanzada a mitad de horizonte
  (FOODS_3_595 en W1, con 16 días de reales de 28) aporta solo sus días
  observados: ni ceros inventados ni exclusiones.
- D4: cada llamada evalúa UNA ventana (todas sus series × días). La media de
  las 4 ventanas la agregará el runner del bloque 2.4; este módulo no agrega.
- WAPE (Σ|y - ŷ| / Σy) en vez de MAPE: con demanda intermitente el MAPE divide
  por cero cada día sin ventas; el denominador de la WAPE es el volumen total,
  así que los días a 0 no la rompen.

Contrato de entrada:
- predicciones: [id, date, forecast] (la salida que producirán los baselines).
- reales: [id, date, sales]. Las columnas de grupo (cat_id, dept_id) se toman
  de reales y no de las predicciones porque split_window las trae por defecto:
  están en las columnas mínimas del split.
"""

import pandas as pd

# Columnas mínimas de cada entrada; el resto de columnas de reales se conserva
# tras el join (cat_id, dept_id, ...) para las agrupaciones.
COLUMNAS_PREDICCIONES = ("id", "date", "forecast")
COLUMNAS_REALES = ("id", "date", "sales")

# Orden fijo de las métricas: índice de metricas_globales y columnas de los
# resultados por grupo, siempre precedidas de n_obs (el tamaño del grupo).
COLUMNAS_METRICAS = ("wape", "mae", "rmse")
COLUMNAS_GRUPO = ("n_obs", *COLUMNAS_METRICAS)

# Nombre de la clase ADI/CV² en el resultado, igual que en sql/16.
NOMBRE_CLASE = "demand_class"


def _validar_entrada(df: pd.DataFrame, columnas: tuple[str, ...], nombre: str) -> None:
    """Comprueba que un DataFrame de entrada trae sus columnas y claves únicas.

    Un (id, date) duplicado multiplicaría filas en el join inner y corrompería
    todas las métricas sin fallar en ningún otro sitio: mejor ruido aquí.
    """
    faltan = [columna for columna in columnas if columna not in df.columns]
    if faltan:
        raise ValueError(f"{nombre} necesita las columnas {faltan} y tiene {sorted(df.columns)}.")
    duplicadas = int(df.duplicated(["id", "date"]).sum())
    if duplicadas:
        raise ValueError(
            f"{nombre} tiene {duplicadas} claves (id, date) duplicadas: "
            "inflarían el join y corromperían las métricas."
        )


def _fechas_normalizadas(df: pd.DataFrame) -> pd.Series:
    """Columna date como datetime64[ns], el tipo exacto que cruzará en el join.

    Sin normalizar, un lado con date de Python y otro con datetime64 de DuckDB
    .df() (o resoluciones distintas de pandas 3, como [s] y [us]) puede
    dejar el join vacío o directamente fallar el merge. Forzar [ns] en los dos
    lados lo vuelve imposible.
    """
    return pd.to_datetime(df["date"]).astype("datetime64[ns]")


def _evaluables(predicciones: pd.DataFrame, reales: pd.DataFrame) -> pd.DataFrame:
    """Join inner de predicciones y reales por (id, date): la decisión D6.

    Solo los (id, date) con real observado sobreviven: los días sin real (series
    lanzadas a mitad de horizonte), los ids que solo están en un lado y las
    fechas que no cruzan quedan fuera y no afectan a ninguna métrica.

    El resultado conserva todas las columnas de reales para las agrupaciones;
    de predicciones solo cruzan sus tres columnas, porque una columna homónima
    extra (p. ej. un cat_id propio) sería sufijada por merge y confundiría al
    resto del módulo.
    """
    _validar_entrada(predicciones, COLUMNAS_PREDICCIONES, "predicciones")
    _validar_entrada(reales, COLUMNAS_REALES, "reales")
    predicciones = predicciones.assign(date=_fechas_normalizadas(predicciones))
    reales = reales.assign(date=_fechas_normalizadas(reales))
    return predicciones[list(COLUMNAS_PREDICCIONES)].merge(reales, on=["id", "date"], how="inner")


def _metricas_de_filas(sales: pd.Series, forecast: pd.Series) -> dict[str, float]:
    """WAPE, MAE y RMSE de dos Series alineadas (reales y predicciones).

    - WAPE = Σ|y - ŷ| / Σy, un ratio (0,4 = error del 40 % del volumen vendido).
      Con Σy = 0 la división es 0/0 y la métrica no está definida: se devuelve
      NaN. MAE y RMSE siguen siendo calculables.
    - MAE = media de |y - ŷ| y RMSE = raíz de la media de (y - ŷ)².
    - Sin filas, las tres son NaN: no hay nada que evaluar (Σ|e| y Σy valen 0).
    """
    errores = (sales - forecast).abs()
    ventas_totales = float(sales.sum())
    if ventas_totales == 0:
        wape = float("nan")
    else:
        wape = float(errores.sum() / ventas_totales)
    return {
        "wape": wape,
        "mae": float(errores.mean()),
        "rmse": float((errores**2).mean() ** 0.5),
    }


def _resultado_vacio(nombre_grupo: str) -> pd.DataFrame:
    """Resultado por grupo sin filas pero con el contrato de columnas completo.

    Sin filas que crucar (o sin grupos tras descartar etiquetas NaN), groupby
    devolvería un DataFrame sin columnas fiables; el runner confía en el
    contrato [n_obs, wape, mae, rmse], así que se devuelve la forma prometida.
    """
    dtypes = {"n_obs": "int64", "wape": "float64", "mae": "float64", "rmse": "float64"}
    vacio = pd.DataFrame({columna: pd.Series(dtype=dtypes[columna]) for columna in COLUMNAS_GRUPO})
    return vacio.rename_axis(index=nombre_grupo)


def _por_grupo(joined: pd.DataFrame, etiquetas: pd.Series, nombre_grupo: str) -> pd.DataFrame:
    """Métricas por grupo sobre el join ya hecho.

    Cada grupo se evalúa con la MISMA definición que metricas_globales
    (_metricas_de_filas): en particular, un grupo con Σy = 0 sale con WAPE NaN
    y MAE/RMSE normales.

    etiquetas alinea una etiqueta de grupo con cada fila de joined (una columna
    de reales o el mapeo id → clase ya resuelto). Las filas con etiqueta NaN se
    excluyen: son ids sin clase en el mapeo inyectado.
    """
    # Se agrupa por una Serie externa y no por una columna añadida al frame:
    # así los grupos no arrastran la etiqueta y apply nunca la ve dentro.
    grupos = joined[["sales", "forecast"]].groupby(etiquetas, dropna=True, sort=True)
    if grupos.ngroups == 0:
        return _resultado_vacio(nombre_grupo)
    metricas = grupos.apply(
        lambda grupo: pd.Series(_metricas_de_filas(grupo["sales"], grupo["forecast"]))
    )
    resultado = metricas.assign(n_obs=grupos.size())
    resultado.index.name = nombre_grupo
    return resultado[list(COLUMNAS_GRUPO)]


def metricas_globales(predicciones: pd.DataFrame, reales: pd.DataFrame) -> pd.Series:
    """WAPE, MAE y RMSE de una evaluación completa (todas las series × días).

    - Entrada: predicciones [id, date, forecast] y reales [id, date, sales];
      las demás columnas de reales se ignoran aquí (sirven a metricas_por_grupo).
    - Salida: Series con índice [wape, mae, rmse].
    - Join inner por (id, date) (D6): los días sin real observado y los ids que
      solo están en un lado no afectan a ninguna métrica.
    - Si el join no cruza NINGUNA fila, las tres métricas son NaN.
    - La media de las métricas entre ventanas (cifra principal de D4) la
      agregará el runner; este módulo no agrega ventanas.
    """
    joined = _evaluables(predicciones, reales)
    return pd.Series(_metricas_de_filas(joined["sales"], joined["forecast"]))


def metricas_por_grupo(
    predicciones: pd.DataFrame, reales: pd.DataFrame, columna_grupo: str
) -> pd.DataFrame:
    """WAPE, MAE y RMSE por cada valor de una columna de reales (cat_id, dept_id).

    La columna de grupo se toma de reales, no de las predicciones: split_window
    trae cat_id y dept_id por defecto (columnas mínimas del split), mientras
    que las predicciones solo traen [id, date, forecast].

    Devuelve un DataFrame con índice columna_grupo y columnas [n_obs, wape,
    mae, rmse], ordenado por grupo. n_obs cuenta los (id, date) evaluados en
    cada grupo: con el join inner de D6, una serie lanzada a mitad de horizonte
    aporta menos días y n_obs lo deja ver.

    Un grupo sin ninguna fila tras el join NO aparece: no hay nada que evaluar.
    ValueError si columna_grupo no está en reales.
    """
    if columna_grupo not in reales.columns:
        raise ValueError(
            f"La columna de grupo {columna_grupo!r} no está en reales: "
            f"tiene {sorted(reales.columns)}."
        )
    joined = _evaluables(predicciones, reales)
    return _por_grupo(joined, joined[columna_grupo], nombre_grupo=columna_grupo)


def metricas_por_clase(
    predicciones: pd.DataFrame, reales: pd.DataFrame, clases: pd.Series
) -> pd.DataFrame:
    """WAPE, MAE y RMSE por clase ADI/CV² (smooth, intermittent, erratic, lumpy,
    no_sales).

    clases: Series indexada por id cuyo valor es la clase, sin ids duplicados
    en el índice. La inyecta el runner; este módulo no ejecuta SQL ni abre la
    base (la clase viene de sql/16 sobre sales_eda, anterior a las ventanas).

    Devuelve lo mismo que metricas_por_grupo con índice demand_class.

    Los ids que no están en el mapeo no entran en NINGÚN grupo: es el caso real
    de la serie lanzada tras el corte de la EDA (FOODS_3_595 en W1), que
    sales_eda no clasifica. Eso se audita comparando la suma de n_obs de los
    grupos con el total evaluado.
    """
    if clases.index.duplicated().any():
        raise ValueError(
            "clases tiene ids duplicados en el índice: un id no puede tener dos clases."
        )
    joined = _evaluables(predicciones, reales)
    # Series.map con un índice duplicado elige un valor en silencio (verificado
    # en pandas 3.1), por eso el duplicado se rechaza antes, con error claro.
    etiquetas = joined["id"].map(clases)
    return _por_grupo(joined, etiquetas, nombre_grupo=NOMBRE_CLASE)
