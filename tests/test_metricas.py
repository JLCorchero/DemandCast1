"""Pruebas de las métricas con cifras calculadas a mano.

Los datos son diminutos a propósito: cada WAPE/MAE/RMSE esperado se calcula con
lápiz y papel y se escribe en el docstring del test, de modo que un error de
fórmula no pueda esconderse tras un cálculo delegado a pandas.

El dataset de 4 series (four_series_evaluation) cubre de paso los casos que
la base real produce en W1: una serie con Σy = 0 (WAPE indefinida) y una serie
lanzada sin clase ADI/CV² porque nació tras el corte de la EDA.
"""

import math
from datetime import date, timedelta

import pandas as pd
import pytest

from demandcast.evaluation.metricas import (
    global_metrics,
    metrics_by_class,
    metrics_by_group,
)

# Las métricas solo ven pares (id, date) que crucen en el join: la fecha
# concreta no importa. Se usan días dentro del horizonte de W1.
DAY_ONE = date(2016, 2, 1)


def dates(n: int, from_day: int = 0) -> list[date]:
    """n fechas diarias consecutivas desde DAY_ONE + from_day."""
    return [DAY_ONE + timedelta(days=from_day + i) for i in range(n)]


def predictions_of(series_id: str, forecast: list[float], from_day: int = 0) -> pd.DataFrame:
    """predictions [id, date, forecast]: la salida que producirán los baselines."""
    return pd.DataFrame(
        {
            "id": [series_id] * len(forecast),
            "date": dates(len(forecast), from_day),
            "forecast": forecast,
        }
    )


def actuals_of(
    series_id: str, sales: list[float], from_day: int = 0, **columns: list[str]
) -> pd.DataFrame:
    """actuals [id, date, sales], con columnas extra (cat_id, dept_id) por fila."""
    data = {"id": [series_id] * len(sales), "date": dates(len(sales), from_day), "sales": sales}
    for name, values in columns.items():
        assert len(values) == len(sales), f"{name} debe traer una fila por día."
        data[name] = values
    return pd.DataFrame(data)


def four_series_evaluation() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions, actuals) de 4 series con cat_id y dept_id por fila.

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
    predictions = pd.concat(
        [predictions_of(series_id, forecast) for series_id, _, _, _, forecast in series]
    )
    actuals = pd.concat(
        [
            actuals_of(series_id, sales, cat_id=[cat] * len(sales), dept_id=[dept] * len(sales))
            for series_id, cat, dept, sales, _ in series
        ]
    )
    return predictions, actuals


# --- Métricas globales -----------------------------------------------------------------------


def test_global_metrics_hand_figures() -> None:
    """A mano: reales [10,0,5,5] · predicciones [8,2,5,1] → |e| 2,2,0,4 (Σ 8) ·
    Σy = 20 → WAPE 8/20 = 0,4 · MAE 8/4 = 2 · RMSE sqrt(24/4) = sqrt(6).
    El 0 entre los reales no rompe nada: la WAPE divide por el volumen total,
    no día a día (por eso se descartó el MAPE)."""
    predictions = predictions_of("A", [8, 2, 5, 1])
    actuals = actuals_of("A", [10, 0, 5, 5])  # sin cat_id: el mínimo contrato de actuals

    metrics = global_metrics(predictions, actuals)

    assert list(metrics.index) == ["wape", "mae", "rmse"]
    assert metrics["wape"] == pytest.approx(0.4)
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(6))


def test_global_metrics_of_several_series() -> None:
    """Sobre las 4 series (14 evaluaciones, incluida la de 2 días):
    Σ|e| = 8+4+10+2 = 24 · Σy = 20+16+0+12 = 48 → WAPE 24/48 = 0,5
    · MAE 24/14 ≈ 1,714 · RMSE sqrt((24+4+30+2)/14) = sqrt(60/14) ≈ 2,070."""
    predictions, actuals = four_series_evaluation()

    metrics = global_metrics(predictions, actuals)

    assert metrics["wape"] == pytest.approx(0.5)  # 24/48
    assert metrics["mae"] == pytest.approx(24 / 14)
    assert metrics["rmse"] == pytest.approx(math.sqrt(60 / 14))


def test_zero_total_sales_leaves_wape_nan_but_mae_and_rmse() -> None:
    """Tres días sin ninguna venta y predicciones [1,2,3]: Σy = 0 → WAPE 0/0,
    indefinida → NaN. MAE (1+2+3)/3 = 2 · RMSE sqrt((1+4+9)/3) = sqrt(14/3)."""
    predictions = predictions_of("NO_SALES", [1.0, 2.0, 3.0])
    actuals = actuals_of("NO_SALES", [0, 0, 0])

    metrics = global_metrics(predictions, actuals)

    assert pd.isna(metrics["wape"])
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(14 / 3))


def test_no_actuals_leaves_all_metrics_nan_with_the_column_contract() -> None:
    """Sin ningún real que evaluar las tres métricas son NaN sin explotar, y el
    resultado por grupo conserva el contrato de columnas, vacío."""
    predictions = predictions_of("A", [1.0, 2.0, 3.0, 4.0])
    actuals = actuals_of("A", [5, 6, 7, 8], cat_id=["FOODS"] * 4).iloc[0:0]

    metrics = global_metrics(predictions, actuals)
    by_cat = metrics_by_group(predictions, actuals, "cat_id")

    assert metrics.isna().all()
    assert by_cat.empty
    assert list(by_cat.columns) == ["n_obs", "wape", "mae", "rmse"]
    assert by_cat.index.name == "cat_id"


# --- D6: solo los reales observados, y todos con predicción ----------------------------------


def test_only_days_with_an_actual_enter_the_metrics() -> None:
    """D6 con el caso real de W1: FOODS_3_595 se lanza el 2016-02-13 y del
    horizonte de 28 días solo tiene 16 reales. Los 12 primeros días predichos
    (sin real) llevan forecast 999 a propósito: si uno colara, dispararía las
    métricas. Sobre los 16 días comunes (sales 2 · forecast 3, |e| = 1 al día):
    Σ|e| = 16 · Σy = 32 → WAPE 0,5 · MAE 1 · RMSE 1."""
    total_days = 28
    launch_day = 12  # 2016-02-13 = DAY_ONE + 12, como en la base real.
    observed = total_days - launch_day
    series_id = "FOODS_3_595_CA_1_evaluation"
    predictions = predictions_of(series_id, [999.0] * launch_day + [3.0] * observed)
    actuals = actuals_of(
        series_id,
        [2] * observed,
        from_day=launch_day,
        cat_id=["FOODS"] * observed,
        dept_id=["FOODS_3"] * observed,
    )

    metrics = global_metrics(predictions, actuals)
    assert metrics["wape"] == pytest.approx(0.5)  # 16/32
    assert metrics["mae"] == pytest.approx(1.0)
    assert metrics["rmse"] == pytest.approx(1.0)

    # n_obs deja auditar D6: 16 días evaluados, no los 28 predichos.
    by_cat = metrics_by_group(predictions, actuals, "cat_id")
    assert by_cat.loc["FOODS", "n_obs"] == 16


def test_predictions_for_unknown_ids_are_ignored() -> None:
    """FANTASMA solo está en las predicciones: no tiene reales, así que no se
    evalúa y las métricas son EXACTAMENTE las de la serie común (el ejemplo
    conocido: WAPE 0,4 · MAE 2 · RMSE sqrt(6))."""
    predictions = pd.concat(
        [predictions_of("A", [8, 2, 5, 1]), predictions_of("FANTASMA", [100.0] * 4)]
    )
    actuals = actuals_of("A", [10, 0, 5, 5])

    metrics = global_metrics(predictions, actuals)

    assert metrics["wape"] == pytest.approx(0.4)
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(6))


def test_a_missing_prediction_is_an_error_not_a_perfect_day() -> None:
    """Regresión de la auditoría del 2.2. Una serie que falla 1 de cada 3 días
    (reales [3,3,3] · forecast [3,3,0]): Σ|e| = 3 · Σy = 9 → WAPE 1/3. Si el
    día fallido no tiene predicción, un join inner lo descartaba y la WAPE
    salía 0,0: un baseline que olvide las series difíciles parecería perfecto.
    Ahora es ValueError y nombra el día."""
    actuals = actuals_of("A", [3, 3, 3])

    complete = global_metrics(predictions_of("A", [3, 3, 0]), actuals)
    assert complete["wape"] == pytest.approx(1 / 3)

    with pytest.raises(
        ValueError, match=r"1 valores reales no tienen predicción.*\(A, 2016-02-03\)"
    ):
        global_metrics(predictions_of("A", [3, 3]), actuals)


def test_a_series_without_any_prediction_is_an_error() -> None:
    """SIN_PRED tiene reales pero ningún baseline la predijo: error, no se
    evalúa solo el resto de series."""
    predictions = predictions_of("A", [8, 2, 5, 1])
    actuals = pd.concat([actuals_of("A", [10, 0, 5, 5]), actuals_of("SIN_PRED", [50] * 4)])

    with pytest.raises(ValueError, match="SIN_PRED"):
        global_metrics(predictions, actuals)


def test_missing_prediction_is_an_error_in_every_grouped_entry_point() -> None:
    """Las agrupaciones comparten la misma validación que las globales: ni por
    grupo ni por clase se puede esconder un real sin predicción."""
    predictions, actuals = four_series_evaluation()
    predictions = predictions[predictions["id"] != "HOBBIES_1_001"]
    classes = pd.Series({"FOODS_1_001": "smooth"})

    with pytest.raises(ValueError, match="HOBBIES_1_001"):
        metrics_by_group(predictions, actuals, "cat_id")
    with pytest.raises(ValueError, match="HOBBIES_1_001"):
        metrics_by_class(predictions, actuals, classes)


def test_a_nan_forecast_is_an_error_not_a_hit() -> None:
    """Regresión de la auditoría del 2.2. Con forecast [3,3,NaN] sobre reales
    [3,3,3], sumas y medias ignoraban el NaN pero Σy contaba el día: Σ|e| = 0
    sobre Σy = 9 → WAPE 0,0. Una serie sin historia se predice como 0 (D2), así
    que un NaN solo puede ser un fallo del baseline: ValueError."""
    actuals = actuals_of("A", [3, 3, 3])
    predictions = predictions_of("A", [3, 3, float("nan")])

    with pytest.raises(ValueError, match="1 forecast NaN"):
        global_metrics(predictions, actuals)


def test_a_nan_in_sales_is_an_error() -> None:
    """Mismo riesgo en el otro lado: un sales NaN desaparecería de Σy y del error."""
    predictions = predictions_of("A", [3, 3, 3])
    actuals = actuals_of("A", [3, 3, float("nan")])

    with pytest.raises(ValueError, match="1 sales NaN"):
        global_metrics(predictions, actuals)


# --- Fechas ----------------------------------------------------------------------------------


def test_python_and_pandas_dates_cross_the_same_way() -> None:
    """El runner llega con date de Python en las predicciones (origen + timedelta,
    lo natural al construir un horizonte) y datetime64 en los reales (DuckDB
    .df() y las salidas del split). Sin normalizar, el merge de tipos distintos
    falla o queda vacío: aquí cruzan las 4 filas y salen las cifras conocidas."""
    predictions = pd.DataFrame(
        {
            "id": ["A"] * 4,
            "date": [DAY_ONE + timedelta(days=n) for n in range(4)],
            "forecast": [8, 2, 5, 1],
        }
    )
    actuals = pd.DataFrame(
        {
            "id": ["A"] * 4,
            "date": pd.Series([DAY_ONE + timedelta(days=n) for n in range(4)]).astype(
                "datetime64[us]"
            ),  # como DuckDB .df()
            "sales": [10, 0, 5, 5],
            "cat_id": ["FOODS"] * 4,
        }
    )

    # n_obs audita el join: cruzaron las 4 filas, nunca se quedó vacío en silencio (D6).
    by_cat = metrics_by_group(predictions, actuals, "cat_id")
    assert by_cat.loc["FOODS", "n_obs"] == 4

    metrics = global_metrics(predictions, actuals)
    assert metrics["wape"] == pytest.approx(0.4)
    assert metrics["mae"] == pytest.approx(2.0)
    assert metrics["rmse"] == pytest.approx(math.sqrt(6))


def test_duplicate_keys_are_detected_after_normalizing_dates() -> None:
    """Regresión de la auditoría del 2.2: el mismo día llega una vez como date de
    Python y otra como Timestamp. Antes de normalizar parecían claves distintas;
    ya normalizadas son el mismo (A, 2016-02-01) duplicado."""
    mixed_dates = pd.DataFrame(
        {
            "id": ["A", "A"],
            "date": pd.Series([DAY_ONE, pd.Timestamp(DAY_ONE)], dtype="object"),
            "forecast": [1.0, 2.0],
        }
    )

    with pytest.raises(ValueError, match="predictions.*duplicadas"):
        global_metrics(mixed_dates, actuals_of("A", [3]))


# --- Métricas por grupo ----------------------------------------------------------------------


def test_metrics_by_cat_id() -> None:
    """Por categoría (orden alfabético):
    - FOODS = FOODS_1_001 + FOODS_3_595: Σ|e| 8+2 = 10 · Σy 20+12 = 32 → WAPE
      10/32 = 0,3125 · MAE 10/6 ≈ 1,667 · RMSE sqrt(26/6) ≈ 2,082 · n_obs 6
    - HOBBIES: Σy = 0 → WAPE NaN · MAE 10/4 = 2,5 · RMSE sqrt(30/4) = sqrt(7,5) · n_obs 4
    - HOUSEHOLD: WAPE 4/16 = 0,25 · MAE 1 · RMSE 1 · n_obs 4
    La suma de n_obs es el total evaluado (14): ninguna fila se pierde.
    """
    predictions, actuals = four_series_evaluation()

    by_cat = metrics_by_group(predictions, actuals, "cat_id")

    assert list(by_cat.index) == ["FOODS", "HOBBIES", "HOUSEHOLD"]
    assert list(by_cat.columns) == ["n_obs", "wape", "mae", "rmse"]
    assert by_cat["n_obs"].sum() == 14

    foods = by_cat.loc["FOODS"]
    assert foods["n_obs"] == 6
    assert foods["wape"] == pytest.approx(10 / 32)  # 0,3125
    assert foods["mae"] == pytest.approx(10 / 6)
    assert foods["rmse"] == pytest.approx(math.sqrt(26 / 6))

    hobbies = by_cat.loc["HOBBIES"]
    assert hobbies["n_obs"] == 4
    assert pd.isna(hobbies["wape"])  # Σy = 0: WAPE indefinida también por grupo.
    assert hobbies["mae"] == pytest.approx(2.5)
    assert hobbies["rmse"] == pytest.approx(math.sqrt(7.5))

    household = by_cat.loc["HOUSEHOLD"]
    assert household["n_obs"] == 4
    assert household["wape"] == pytest.approx(0.25)
    assert household["mae"] == pytest.approx(1.0)
    assert household["rmse"] == pytest.approx(1.0)


def test_metrics_by_dept_id() -> None:
    """Por departamento: cada dept lleva una sola serie, así que cada fila hereda
    sus cifras exactas:
    - FOODS_1: WAPE 8/20 = 0,4 · MAE 2 · RMSE sqrt(6) · n_obs 4
    - FOODS_3: WAPE 2/12 ≈ 0,1667 · MAE 1 · RMSE 1 · n_obs 2
    - HOBBIES_1: Σy = 0 → WAPE NaN · MAE 2,5 · RMSE sqrt(7,5) · n_obs 4
    - HOUSEHOLD_1: WAPE 0,25 · MAE 1 · RMSE 1 · n_obs 4
    """
    predictions, actuals = four_series_evaluation()

    by_dept = metrics_by_group(predictions, actuals, "dept_id")

    assert list(by_dept.index) == ["FOODS_1", "FOODS_3", "HOBBIES_1", "HOUSEHOLD_1"]

    foods_1 = by_dept.loc["FOODS_1"]
    assert foods_1["n_obs"] == 4
    assert foods_1["wape"] == pytest.approx(0.4)
    assert foods_1["mae"] == pytest.approx(2.0)
    assert foods_1["rmse"] == pytest.approx(math.sqrt(6))

    foods_3 = by_dept.loc["FOODS_3"]
    assert foods_3["n_obs"] == 2
    assert foods_3["wape"] == pytest.approx(2 / 12)  # ≈ 0,1667
    assert foods_3["mae"] == pytest.approx(1.0)
    assert foods_3["rmse"] == pytest.approx(1.0)

    hobbies_1 = by_dept.loc["HOBBIES_1"]
    assert hobbies_1["n_obs"] == 4
    assert pd.isna(hobbies_1["wape"])
    assert hobbies_1["mae"] == pytest.approx(2.5)
    assert hobbies_1["rmse"] == pytest.approx(math.sqrt(7.5))

    household_1 = by_dept.loc["HOUSEHOLD_1"]
    assert household_1["n_obs"] == 4
    assert household_1["wape"] == pytest.approx(0.25)
    assert household_1["mae"] == pytest.approx(1.0)
    assert household_1["rmse"] == pytest.approx(1.0)


def test_metrics_by_class_with_an_unclassified_row() -> None:
    """Por clase ADI/CV², con el mapeo id → clase inyectado:
    - smooth = FOODS_1_001: WAPE 0,4 · MAE 2 · RMSE sqrt(6) · n_obs 4
    - erratic = HOUSEHOLD_1_001: WAPE 0,25 · MAE 1 · RMSE 1 · n_obs 4
    - lumpy = HOBBIES_1_001: Σy = 0 → WAPE NaN · MAE 2,5 · RMSE sqrt(7,5) · n_obs 4

    FOODS_3_595 no está en el mapeo (lanzada tras el corte de la EDA, sales_eda
    no la clasifica) y forma su propia fila "sin_clase" (D2: señalada, no
    perdida): Σ|e| 2 · Σy 12 → WAPE 1/6 · MAE 1 · RMSE 1 · n_obs 2. No contamina
    a smooth (si colara, valdría 10/32 = 0,3125 en vez de 0,4) y la suma de
    n_obs cuadra con el total evaluado: 4+4+4+2 = 14.
    """
    predictions, actuals = four_series_evaluation()
    classes = pd.Series(
        {"FOODS_1_001": "smooth", "HOUSEHOLD_1_001": "erratic", "HOBBIES_1_001": "lumpy"}
    )

    by_class = metrics_by_class(predictions, actuals, classes)

    assert list(by_class.index) == ["erratic", "lumpy", "sin_clase", "smooth"]
    assert by_class.index.name == "demand_class"
    assert by_class["n_obs"].sum() == 14

    smooth = by_class.loc["smooth"]
    assert smooth["n_obs"] == 4
    assert smooth["wape"] == pytest.approx(0.4)
    assert smooth["mae"] == pytest.approx(2.0)
    assert smooth["rmse"] == pytest.approx(math.sqrt(6))

    erratic = by_class.loc["erratic"]
    assert erratic["n_obs"] == 4
    assert erratic["wape"] == pytest.approx(0.25)
    assert erratic["mae"] == pytest.approx(1.0)
    assert erratic["rmse"] == pytest.approx(1.0)

    lumpy = by_class.loc["lumpy"]
    assert lumpy["n_obs"] == 4
    assert pd.isna(lumpy["wape"])
    assert lumpy["mae"] == pytest.approx(2.5)
    assert lumpy["rmse"] == pytest.approx(math.sqrt(7.5))

    unclassified = by_class.loc["sin_clase"]
    assert unclassified["n_obs"] == 2
    assert unclassified["wape"] == pytest.approx(1 / 6)
    assert unclassified["mae"] == pytest.approx(1.0)
    assert unclassified["rmse"] == pytest.approx(1.0)


# --- Contratos de error ----------------------------------------------------------------------


def test_missing_input_columns() -> None:
    """Sin sales o sin forecast no hay métricas posibles: error claro que nombra
    la columna que falta y el DataFrame culpable, no un KeyError críptico."""
    actuals_without_sales = pd.DataFrame({"id": ["A"], "date": dates(1)})

    with pytest.raises(ValueError, match="sales"):
        global_metrics(predictions_of("A", [1.0]), actuals_without_sales)

    with pytest.raises(ValueError, match="forecast"):
        global_metrics(predictions_of("A", [1.0]).drop(columns="forecast"), actuals_of("A", [1]))


def test_duplicate_keys_are_rejected() -> None:
    """Un (id, date) duplicado multiplicaría filas en el join y corrompería las
    métricas en silencio: se rechaza nombrando el DataFrame culpable."""
    repeated_predictions = pd.concat([predictions_of("A", [1.0]), predictions_of("A", [2.0])])
    repeated_actuals = pd.concat([actuals_of("A", [1]), actuals_of("A", [2])])

    with pytest.raises(ValueError, match="predictions.*duplicadas"):
        global_metrics(repeated_predictions, actuals_of("A", [3]))

    with pytest.raises(ValueError, match="actuals.*duplicadas"):
        global_metrics(predictions_of("A", [1.0]), repeated_actuals)


def test_unknown_group_column() -> None:
    """Agrupar por una columna que actuals no tiene falla con error claro."""
    predictions, actuals = four_series_evaluation()

    with pytest.raises(ValueError, match="cat_id"):
        metrics_by_group(predictions, actuals.drop(columns="cat_id"), "cat_id")


def test_nan_group_labels_are_rejected() -> None:
    """Una fila sin cat_id no pertenecería a ningún grupo y desaparecería de la
    tabla en silencio: se rechaza en lugar de descartarla."""
    predictions, actuals = four_series_evaluation()
    actuals.loc[actuals.index[0], "cat_id"] = None

    with pytest.raises(ValueError, match="NaN en 'cat_id'"):
        metrics_by_group(predictions, actuals, "cat_id")


def test_classes_with_duplicate_ids_are_rejected() -> None:
    """Series.map con un índice duplicado elige la última clase en silencio
    (verificado en pandas 3.1); el mapeo inyectado se valida antes, con un
    error que explica el problema."""
    predictions, actuals = four_series_evaluation()
    # Se construye con índice explícito porque un literal de dict colapsaría la
    # clave repetida y no probaría lo que toca: un id con dos clases.
    duplicated_classes = pd.Series(
        ["smooth", "lumpy", "erratic"],
        index=["FOODS_1_001", "FOODS_1_001", "HOBBIES_1_001"],
    )

    with pytest.raises(ValueError, match="duplicados"):
        metrics_by_class(predictions, actuals, duplicated_classes)
