"""Pruebas de las métricas con cifras calculadas a mano.

Los datos son diminutos a propósito: cada WAPE/MAE/RMSE esperado se calcula
con lápiz y papel y se escribe en el docstring del test, de modo que un error
de fórmula (signo, denominador, media) no pueda esconderse detrás de un
cálculo delegado al propio pandas.

El dataset de 4 series (evaluacion_cuatro_series) cubre de paso los casos que
la base real produce en W1: una serie con Σy = 0 (WAPE indefinida) y una serie
lanzada sin clase ADI/CV² porque nació tras el corte de la EDA.
"""

import math
from datetime import date, timedelta

import pandas as pd
import pytest

from demandcast.evaluation.metricas import (
    metricas_globales,
    metricas_por_clase,
    metricas_por_grupo,
)

# Cuatro días dentro del horizonte de W1 (2016-02-01..04). La fecha concreta
# no importa: las métricas solo ven pares (id, date) que crucen en el join.
INICIO = date(2016, 2, 1)


def fechas(n: int, desde_dia: int = 0) -> list[date]:
    """n fechas diarias consecutivas desde INICIO + desde_dia."""
    return [INICIO + timedelta(days=desde_dia + i) for i in range(n)]


def predicciones_de(id_serie: str, forecast: list[float], desde_dia: int = 0) -> pd.DataFrame:
    """predicciones [id, date, forecast]: la salida que producirán los baselines."""
    return pd.DataFrame(
        {
            "id": [id_serie] * len(forecast),
            "date": fechas(len(forecast), desde_dia),
            "forecast": forecast,
        }
    )


def reales_de(
    id_serie: str, sales: list[int], desde_dia: int = 0, **columnas: list[str]
) -> pd.DataFrame:
    """reales [id, date, sales], con columnas extra (cat_id, dept_id) por fila."""
    datos = {"id": [id_serie] * len(sales), "date": fechas(len(sales), desde_dia), "sales": sales}
    for nombre, valores in columnas.items():
        assert len(valores) == len(sales), f"{nombre} debe traer una fila por día."
        datos[nombre] = valores
    return pd.DataFrame(datos)


def evaluacion_cuatro_series() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predicciones, reales) de 4 series con cat_id y dept_id por fila.

    Cifras a mano, serie a serie (Σ|e| = suma de errores absolutos):
    - FOODS_1_001 (FOODS/FOODS_1, 4 días): sales [10,0,5,5] · forecast [8,2,5,1]
      → |e| 2,2,0,4 (Σ 8) · e² 4,4,0,16 (Σ 24) · Σy 20
    - HOUSEHOLD_1_001 (HOUSEHOLD/HOUSEHOLD_1, 4 días): sales [4,4,4,4] ·
      forecast [5,5,5,5] → |e| 1,1,1,1 (Σ 4) · e² (Σ 4) · Σy 16
    - HOBBIES_1_001 (HOBBIES/HOBBIES_1, 4 días): sales [0,0,0,0] · forecast
      [1,2,3,4] → |e| 1,2,3,4 (Σ 10) · e² 1,4,9,16 (Σ 30) · Σy 0
    - FOODS_3_595 (FOODS/FOODS_3, solo 2 días): sales [6,6] · forecast [5,5]
      → |e| 1,1 (Σ 2) · e² (Σ 2) · Σy 12
    """
    series = [
        ("FOODS_1_001", "FOODS", "FOODS_1", [10, 0, 5, 5], [8, 2, 5, 1]),
        ("HOUSEHOLD_1_001", "HOUSEHOLD", "HOUSEHOLD_1", [4, 4, 4, 4], [5, 5, 5, 5]),
        ("HOBBIES_1_001", "HOBBIES", "HOBBIES_1", [0, 0, 0, 0], [1, 2, 3, 4]),
        ("FOODS_3_595", "FOODS", "FOODS_3", [6, 6], [5, 5]),
    ]
    predicciones = pd.concat(
        [predicciones_de(id_serie, forecast) for id_serie, _, _, _, forecast in series]
    )
    reales = pd.concat(
        [
            reales_de(id_serie, sales, cat_id=[cat] * len(sales), dept_id=[dept] * len(sales))
            for id_serie, cat, dept, sales, _ in series
        ]
    )
    return predicciones, reales


# --- Métricas globales -----------------------------------------------------------------------


def test_metricas_globales_cifras_a_mano() -> None:
    """El ejemplo mínimo, a mano:
    reales [10, 0, 5, 5] · predicciones [8, 2, 5, 1]
    - errores absolutos: 2, 2, 0, 4 → Σ|e| = 8 · Σy = 20
    - WAPE = 8/20 = 0,4 · MAE = 8/4 = 2 · RMSE = sqrt((4+4+0+16)/4) = sqrt(6) ≈ 2,449
    El 0 entre los reales no rompe nada: el denominador de la WAPE suma ventas,
    no divide día a día (por eso se descartó el MAPE).
    """
    predicciones = predicciones_de("A", [8, 2, 5, 1])
    reales = reales_de("A", [10, 0, 5, 5])  # sin cat_id: el mínimo contrato de reales

    metricas = metricas_globales(predicciones, reales)

    assert list(metricas.index) == ["wape", "mae", "rmse"]
    assert metricas["wape"] == pytest.approx(0.4)
    assert metricas["mae"] == pytest.approx(2.0)
    assert metricas["rmse"] == pytest.approx(math.sqrt(6))


def test_metricas_globales_de_varias_series() -> None:
    """Cifras a mano sobre las 4 series (14 evaluaciones, incluida la de 2 días):
    - Σ|e| = 8 + 4 + 10 + 2 = 24 y Σy = 20 + 16 + 0 + 12 = 48 → WAPE = 24/48 = 0,5
    - MAE = 24/14 ≈ 1,714
    - RMSE = sqrt((24 + 4 + 30 + 2)/14) = sqrt(60/14) ≈ 2,070
    """
    predicciones, reales = evaluacion_cuatro_series()

    metricas = metricas_globales(predicciones, reales)

    assert metricas["wape"] == pytest.approx(0.5)  # 24/48
    assert metricas["mae"] == pytest.approx(24 / 14)
    assert metricas["rmse"] == pytest.approx(math.sqrt(60 / 14))


def test_suma_ventas_cero_deja_wape_nan_pero_mae_y_rmse() -> None:
    """Tres días sin ninguna venta y predicciones [1, 2, 3]:
    - Σy = 0 → WAPE = 0/0, indefinida → NaN (documentado).
    - MAE = (1+2+3)/3 = 2 · RMSE = sqrt((1+4+9)/3) = sqrt(14/3) ≈ 2,160.
    """
    predicciones = predicciones_de("SIN_VENTAS", [1.0, 2.0, 3.0])
    reales = reales_de("SIN_VENTAS", [0, 0, 0])

    metricas = metricas_globales(predicciones, reales)

    assert pd.isna(metricas["wape"])
    assert metricas["mae"] == pytest.approx(2.0)
    assert metricas["rmse"] == pytest.approx(math.sqrt(14 / 3))


def test_join_sin_cruces_deja_las_tres_metricas_nan() -> None:
    """Predicciones del 1 al 4 de febrero y reales del 5 al 8: no cruza nada.
    Sin filas, Σ|e| y Σy valen 0 y las tres métricas son NaN sin explotar; el
    resultado por grupo conserva el contrato de columnas, vacío."""
    predicciones = predicciones_de("A", [1.0, 2.0, 3.0, 4.0])
    reales = reales_de("A", [5, 6, 7, 8], desde_dia=4, cat_id=["FOODS"] * 4)

    metricas = metricas_globales(predicciones, reales)
    por_cat = metricas_por_grupo(predicciones, reales, "cat_id")

    assert metricas.isna().all()
    assert por_cat.empty
    assert list(por_cat.columns) == ["n_obs", "wape", "mae", "rmse"]
    assert por_cat.index.name == "cat_id"


# --- Join inner (D6) -------------------------------------------------------------------------


def test_solo_los_dias_con_real_observado_entran_en_las_metricas() -> None:
    """D6 con el caso real de W1: FOODS_3_595 se lanza el 2016-02-13, así que del
    horizonte de 28 días solo tiene 16 reales (2016-02-13..28).

    Predicciones: 28 días; los 12 primeros (2016-02-01..12, SIN real) llevan
    forecast 999 a propósito. Cifras a mano sobre los 16 días comunes, con
    sales 2 y forecast 3 (|e| = 1 al día):
    - Σ|e| = 16 · Σy = 32 → WAPE = 0,5 · MAE = 1 · RMSE = 1
    Si un solo día sin real colara, el 999 dispararía las tres métricas.
    """
    dias_totales = 28
    dia_lanzamiento = 12  # 2016-02-13 = INICIO + 12, como en la base real.
    id_serie = "FOODS_3_595_CA_1_evaluation"
    predicciones = predicciones_de(
        id_serie,
        [999.0] * dia_lanzamiento + [3.0] * (dias_totales - dia_lanzamiento),
    )
    reales = reales_de(
        id_serie,
        [2] * (dias_totales - dia_lanzamiento),
        desde_dia=dia_lanzamiento,
        cat_id=["FOODS"] * (dias_totales - dia_lanzamiento),
        dept_id=["FOODS_3"] * (dias_totales - dia_lanzamiento),
    )

    metricas = metricas_globales(predicciones, reales)
    assert metricas["wape"] == pytest.approx(0.5)  # 16/32
    assert metricas["mae"] == pytest.approx(1.0)
    assert metricas["rmse"] == pytest.approx(1.0)

    # n_obs deja auditar D6: 16 días evaluados, no los 28 predichos.
    por_cat = metricas_por_grupo(predicciones, reales, "cat_id")
    assert por_cat.loc["FOODS", "n_obs"] == 16


def test_ids_que_no_cruzan_no_explotan_ni_contaminan() -> None:
    """FANTASMA está solo en las predicciones y SIN_PRED solo en los reales.
    Las métricas son EXACTAMENTE las de la serie común (el ejemplo conocido:
    WAPE 0,4 · MAE 2 · RMSE sqrt(6)): ni el forecast 100 de FANTASMA ni las 50
    unidades de SIN_PRED pueden entrar, porque el join inner los deja fuera."""
    predicciones = pd.concat(
        [predicciones_de("A", [8, 2, 5, 1]), predicciones_de("FANTASMA", [100.0] * 4)]
    )
    reales = pd.concat([reales_de("A", [10, 0, 5, 5]), reales_de("SIN_PRED", [50, 50, 50, 50])])

    metricas = metricas_globales(predicciones, reales)

    assert metricas["wape"] == pytest.approx(0.4)
    assert metricas["mae"] == pytest.approx(2.0)
    assert metricas["rmse"] == pytest.approx(math.sqrt(6))


def test_fechas_de_python_y_de_pandas_cruzan_igual() -> None:
    """El runner puede llegar con date de Python en un lado (lo natural al
    construir predicciones) y datetime64 de DuckDB .df() en el otro (los
    reales). Sin normalizar, el merge de tipos distintos falla o queda vacío;
    aquí deben salir las cifras del ejemplo conocido."""
    predicciones = pd.DataFrame(
        {"id": ["A"] * 4, "date": fechas(4), "forecast": [8, 2, 5, 1]}  # date de Python
    )
    reales = pd.DataFrame(
        {
            "id": ["A"] * 4,
            "date": pd.Series(fechas(4)).astype("datetime64[us]"),  # como DuckDB .df()
            "sales": [10, 0, 5, 5],
        }
    )

    metricas = metricas_globales(predicciones, reales)

    assert metricas["wape"] == pytest.approx(0.4)
    assert metricas["mae"] == pytest.approx(2.0)
    assert metricas["rmse"] == pytest.approx(math.sqrt(6))


# --- Métricas por grupo ----------------------------------------------------------------------


def test_por_grupo_cat_id() -> None:
    """Cifras a mano por categoría (grupos ordenados alfabéticamente):
    - FOODS = FOODS_1_001 + FOODS_3_595: Σ|e| = 8+2 = 10 · Σy = 20+12 = 32
      → WAPE 10/32 = 0,3125 · MAE 10/6 ≈ 1,667 · RMSE sqrt(26/6) ≈ 2,082 · n_obs 6
    - HOBBIES: Σy = 0 → WAPE NaN · MAE 10/4 = 2,5 · RMSE sqrt(30/4) = sqrt(7,5) · n_obs 4
    - HOUSEHOLD: WAPE 4/16 = 0,25 · MAE 1 · RMSE 1 · n_obs 4
    """
    predicciones, reales = evaluacion_cuatro_series()

    por_cat = metricas_por_grupo(predicciones, reales, "cat_id")

    assert list(por_cat.index) == ["FOODS", "HOBBIES", "HOUSEHOLD"]
    assert list(por_cat.columns) == ["n_obs", "wape", "mae", "rmse"]

    foods = por_cat.loc["FOODS"]
    assert foods["n_obs"] == 6
    assert foods["wape"] == pytest.approx(10 / 32)  # 0,3125
    assert foods["mae"] == pytest.approx(10 / 6)
    assert foods["rmse"] == pytest.approx(math.sqrt(26 / 6))

    hobbies = por_cat.loc["HOBBIES"]
    assert hobbies["n_obs"] == 4
    assert pd.isna(hobbies["wape"])  # Σy = 0: WAPE indefinida también por grupo.
    assert hobbies["mae"] == pytest.approx(2.5)
    assert hobbies["rmse"] == pytest.approx(math.sqrt(7.5))

    household = por_cat.loc["HOUSEHOLD"]
    assert household["n_obs"] == 4
    assert household["wape"] == pytest.approx(0.25)
    assert household["mae"] == pytest.approx(1.0)
    assert household["rmse"] == pytest.approx(1.0)


def test_por_grupo_dept_id() -> None:
    """Cifras a mano por departamento: cada dept de la mini-evaluación lleva una
    sola serie, así que cada fila hereda sus cifras exactas:
    - FOODS_1: WAPE 8/20 = 0,4 · MAE 2 · RMSE sqrt(6) · n_obs 4
    - FOODS_3: WAPE 2/12 ≈ 0,1667 · MAE 1 · RMSE 1 · n_obs 2
    - HOBBIES_1: Σy = 0 → WAPE NaN · MAE 2,5 · RMSE sqrt(7,5) · n_obs 4
    - HOUSEHOLD_1: WAPE 0,25 · MAE 1 · RMSE 1 · n_obs 4
    """
    predicciones, reales = evaluacion_cuatro_series()

    por_dept = metricas_por_grupo(predicciones, reales, "dept_id")

    assert list(por_dept.index) == ["FOODS_1", "FOODS_3", "HOBBIES_1", "HOUSEHOLD_1"]

    foods_1 = por_dept.loc["FOODS_1"]
    assert foods_1["n_obs"] == 4
    assert foods_1["wape"] == pytest.approx(0.4)
    assert foods_1["mae"] == pytest.approx(2.0)
    assert foods_1["rmse"] == pytest.approx(math.sqrt(6))

    foods_3 = por_dept.loc["FOODS_3"]
    assert foods_3["n_obs"] == 2
    assert foods_3["wape"] == pytest.approx(2 / 12)  # ≈ 0,1667
    assert foods_3["mae"] == pytest.approx(1.0)
    assert foods_3["rmse"] == pytest.approx(1.0)

    hobbies_1 = por_dept.loc["HOBBIES_1"]
    assert hobbies_1["n_obs"] == 4
    assert pd.isna(hobbies_1["wape"])
    assert hobbies_1["mae"] == pytest.approx(2.5)
    assert hobbies_1["rmse"] == pytest.approx(math.sqrt(7.5))

    household_1 = por_dept.loc["HOUSEHOLD_1"]
    assert household_1["n_obs"] == 4
    assert household_1["wape"] == pytest.approx(0.25)
    assert household_1["mae"] == pytest.approx(1.0)
    assert household_1["rmse"] == pytest.approx(1.0)


def test_por_clase_adi_cv2() -> None:
    """Cifras a mano por clase ADI/CV², con el mapeo id → clase inyectado:
    - smooth = FOODS_1_001: WAPE 0,4 · MAE 2 · RMSE sqrt(6) · n_obs 4
    - erratic = HOUSEHOLD_1_001: WAPE 0,25 · MAE 1 · RMSE 1 · n_obs 4
    - lumpy = HOBBIES_1_001: Σy = 0 → WAPE NaN · MAE 2,5 · RMSE sqrt(7,5) · n_obs 4

    FOODS_3_595 no está en el mapeo (el caso real: lanzada tras el corte de la
    EDA, sales_eda no la clasifica), así que sus 2 días no entran en NINGÚN
    grupo. Si colaran en smooth, este valdría 10/32 = 0,3125 en vez de 0,4; y
    la suma de n_obs sería 14 en vez de 12.
    """
    predicciones, reales = evaluacion_cuatro_series()
    clases = pd.Series(
        {"FOODS_1_001": "smooth", "HOUSEHOLD_1_001": "erratic", "HOBBIES_1_001": "lumpy"}
    )

    por_clase = metricas_por_clase(predicciones, reales, clases)

    assert list(por_clase.index) == ["erratic", "lumpy", "smooth"]
    assert por_clase.index.name == "demand_class"

    smooth = por_clase.loc["smooth"]
    assert smooth["n_obs"] == 4
    assert smooth["wape"] == pytest.approx(0.4)
    assert smooth["mae"] == pytest.approx(2.0)
    assert smooth["rmse"] == pytest.approx(math.sqrt(6))

    erratic = por_clase.loc["erratic"]
    assert erratic["n_obs"] == 4
    assert erratic["wape"] == pytest.approx(0.25)
    assert erratic["mae"] == pytest.approx(1.0)
    assert erratic["rmse"] == pytest.approx(1.0)

    lumpy = por_clase.loc["lumpy"]
    assert lumpy["n_obs"] == 4
    assert pd.isna(lumpy["wape"])
    assert lumpy["mae"] == pytest.approx(2.5)
    assert lumpy["rmse"] == pytest.approx(math.sqrt(7.5))

    # Los 2 días sin clase no contaminan: la evaluación global tiene 14.
    assert por_clase["n_obs"].sum() == 12


def test_grupo_sin_filas_tras_el_join_no_aparece() -> None:
    """HOBBIES_1_001 tiene reales (y clase) pero nadie la predice: su grupo no
    aparece ni por cat_id ni por clase. El único grupo que queda (FOODS/smooth)
    lleva las cifras de la única serie que cruzó, con sus 4 días en n_obs."""
    predicciones = predicciones_de("FOODS_1_001", [8, 2, 5, 1])
    reales = pd.concat(
        [
            reales_de("FOODS_1_001", [10, 0, 5, 5], cat_id=["FOODS"] * 4, dept_id=["FOODS_1"] * 4),
            reales_de(
                "HOBBIES_1_001", [7, 7, 7, 7], cat_id=["HOBBIES"] * 4, dept_id=["HOBBIES_1"] * 4
            ),
        ]
    )
    clases = pd.Series({"FOODS_1_001": "smooth", "HOBBIES_1_001": "lumpy"})

    por_cat = metricas_por_grupo(predicciones, reales, "cat_id")
    assert list(por_cat.index) == ["FOODS"]
    assert por_cat.loc["FOODS", "n_obs"] == 4
    assert por_cat.loc["FOODS", "wape"] == pytest.approx(0.4)
    assert por_cat.loc["FOODS", "mae"] == pytest.approx(2.0)
    assert por_cat.loc["FOODS", "rmse"] == pytest.approx(math.sqrt(6))

    por_clase = metricas_por_clase(predicciones, reales, clases)
    assert list(por_clase.index) == ["smooth"]  # lumpy no cruzó ninguna fila


# --- Contratos de error ----------------------------------------------------------------------


def test_faltan_columnas_de_entrada() -> None:
    """Sin sales o sin forecast no hay métricas posibles: error claro que nombra
    la columna que falta y el DataFrame culpable, no un KeyError críptico."""
    reales_sin_sales = pd.DataFrame({"id": ["A"], "date": fechas(1)})

    with pytest.raises(ValueError, match="sales"):
        metricas_globales(predicciones_de("A", [1.0]), reales_sin_sales)

    with pytest.raises(ValueError, match="forecast"):
        metricas_globales(predicciones_de("A", [1.0]).drop(columns="forecast"), reales_de("A", [1]))


def test_claves_duplicadas_se_rechazan() -> None:
    """Un (id, date) duplicado multiplicaría filas en el join y corrompería las
    métricas en silencio: se rechaza nombrando el DataFrame culpable."""
    predicciones_repetidas = pd.concat([predicciones_de("A", [1.0]), predicciones_de("A", [2.0])])
    reales_repetidos = pd.concat([reales_de("A", [1]), reales_de("A", [2])])

    with pytest.raises(ValueError, match="predicciones.*duplicadas"):
        metricas_globales(predicciones_repetidas, reales_de("A", [3]))

    with pytest.raises(ValueError, match="reales.*duplicadas"):
        metricas_globales(predicciones_de("A", [1.0]), reales_repetidos)


def test_columna_de_grupo_inexistente() -> None:
    """Agrupar por una columna que reales no tiene falla con error claro."""
    predicciones, reales = evaluacion_cuatro_series()

    with pytest.raises(ValueError, match="cat_id"):
        metricas_por_grupo(predicciones, reales.drop(columns="cat_id"), "cat_id")


def test_clase_con_ids_duplicados_se_rechaza() -> None:
    """Series.map con un índice duplicado elige la última clase en silencio
    (verificado en pandas 3.1); el mapeo inyectado se valida antes, con un
    error que explica el problema."""
    predicciones, reales = evaluacion_cuatro_series()
    # Se construye con índice explícito porque un literal de dict colapsaría la
    # clave repetida y no probaría lo que toca: un id con dos clases.
    clases_duplicadas = pd.Series(
        ["smooth", "lumpy", "erratic"],
        index=["FOODS_1_001", "FOODS_1_001", "HOBBIES_1_001"],
    )

    with pytest.raises(ValueError, match="duplicados"):
        metricas_por_clase(predicciones, reales, clases_duplicadas)
