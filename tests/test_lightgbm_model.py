"""Pruebas del modelo LightGBM con una features_daily sintética (construida con sql/06).

Series sintéticas (día 1 = 2011-01-29, 300 días; origen en el día 270; horizonte = días 271-298):
- S1..S4: a la venta desde el día 1. Patrón semanal fuerte: 10 unidades los fines de semana
  (wday 1 y 2) y 2 el resto, más un desplazamiento propio (0, 1, 2, 3). El día 40 vende 0 toda la
  tienda (tienda cerrada).
- F27 / F28: lanzadas en los días 244 y 243. Hasta el origen tienen 27 y 28 días con datos en la
  ventana de 28 días (días 243-270): el umbral exacto del fallback.
- L: lanzada el día 281, DENTRO del horizonte (como FOODS_3_595 en W1): sin features para los días
  271-280 y sin entrenamiento, así que su item_id es una categoría no vista.
"""

import duckdb
import numpy as np
import pandas as pd
import pytest
from test_features import CLOSED_DAY, create_sales_daily, day, make_row

from demandcast.evaluation.metricas import global_metrics
from demandcast.features.cargar_duckdb import DEFAULT_SQL_DIR
from demandcast.models.baselines import OUTPUT_COLUMNS, Forecaster, MovingAverage28
from demandcast.models.lightgbm_model import (
    CATEGORICAL_COLUMNS,
    DEFAULT_PARAMS,
    FEATURE_COLUMNS,
    LightGBMForecaster,
    _feature_matrix,
    _fill_pre_launch,
    _training_rows,
)

N_DAYS = 300
ORIGIN_DAY = 270
ORIGIN = pd.Timestamp(day(ORIGIN_DAY))
HORIZON = 28
# Id -> (día de lanzamiento, desplazamiento de las ventas).
SERIES = {
    "S1": (1, 0),
    "S2": (1, 1),
    "S3": (1, 2),
    "S4": (1, 3),
    "F27": (244, 1),
    "F28": (243, 1),
    "L": (281, 2),
}
STEADY_IDS = ["S1", "S2", "S3", "S4"]
# Pocos árboles y hojas pequeñas: los datos sintéticos son diminutos y los tests deben ser rápidos.
FAST = {"params": {"min_data_in_leaf": 5, "num_leaves": 15}, "num_boost_round": 60}


def sales_of(offset: int, n: int) -> int:
    """Patrón semanal: 10 en fin de semana (wday 1 y 2), 2 entre semana, más el desplazamiento."""
    return 10 + offset if (n - 1) % 7 in (0, 1) else 2 + offset


def build_rows(sales_after_origin: int | None = None) -> list[dict]:
    """Filas de sales_daily; con sales_after_origin, las ventas posteriores al origen valen eso."""
    rows = []
    for series_id, (launch, offset) in SERIES.items():
        for n in range(launch, N_DAYS + 1):
            sales = 0 if n == CLOSED_DAY else sales_of(offset, n)
            if sales_after_origin is not None and n > ORIGIN_DAY:
                sales = sales_after_origin
            rows.append(make_row(series_id, n, sales))
    return rows


def build_connection(rows: list[dict]) -> duckdb.DuckDBPyConnection:
    """Base en memoria con sales_daily y features_daily (la real, de sql/06)."""
    con = duckdb.connect()
    create_sales_daily(con, rows)
    con.execute((DEFAULT_SQL_DIR / "06_features.sql").read_text(encoding="utf-8"))
    return con


def history_of(rows: list[dict]) -> pd.DataFrame:
    """Historia hasta el origen, como la que devuelve split_window."""
    frame = pd.DataFrame(rows)
    return frame.loc[frame["date"] <= ORIGIN, ["id", "date", "sales"]]


def actuals_of(rows: list[dict], ids: list[str]) -> pd.DataFrame:
    """Valores reales de los 28 días del horizonte de las series dadas."""
    frame = pd.DataFrame(rows)
    in_horizon = (frame["date"] > ORIGIN) & (frame["date"] <= ORIGIN + pd.Timedelta(days=HORIZON))
    return frame.loc[in_horizon & frame["id"].isin(ids), ["id", "date", "sales"]]


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return build_rows()


@pytest.fixture(scope="module")
def con(rows: list[dict]):
    connection = build_connection(rows)
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def prediction(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> pd.DataFrame:
    """Predicción de todas las series (una sola vez: entrenar cuesta ~1 s)."""
    return LightGBMForecaster(con, **FAST).predict(history_of(rows), list(SERIES), ORIGIN)


# --- Features y conjunto de entrenamiento ----------------------------------------------------


def test_fill_pre_launch_rejects_a_duplicated_forecast_key_with_merge_error() -> None:
    # Dos previsiones para (S1, 2020-03-01): el merge 1:1 de la rejilla debe fallar.
    day_one = pd.Timestamp("2020-03-01")
    grid = pd.DataFrame({"id": ["S1"], "date": [day_one]})
    rows = pd.DataFrame(
        {
            "id": ["S1", "S1"],
            "date": [day_one, day_one],
            "days_since_launch": [100, 100],
            "forecast": [1.0, 2.0],
        }
    )
    with pytest.raises(pd.errors.MergeError):
        _fill_pre_launch(grid, rows)


def test_feature_columns_never_include_target_or_same_day_information(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """sales es el objetivo, store_closed usa el propio día y id/date/d no son features."""
    forbidden = {"sales", "store_closed", "id", "date", "d"}
    table_columns = {name for (name, *_) in con.sql("DESCRIBE features_daily").fetchall()}

    assert not forbidden & set(FEATURE_COLUMNS)
    assert len(set(FEATURE_COLUMNS)) == len(FEATURE_COLUMNS)
    assert set(FEATURE_COLUMNS) <= table_columns
    assert set(CATEGORICAL_COLUMNS) <= set(FEATURE_COLUMNS)
    assert {"item_id", "dept_id", "cat_id"} <= set(FEATURE_COLUMNS)


def test_training_rows_stop_at_the_origin_and_skip_closed_days(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """No-fuga: con el origen en el día 100 ninguna fila es posterior a él ni de tienda cerrada.
    A mano: S1..S4 tienen 100 días cada una hasta el origen y el día 40 es de tienda cerrada, así
    que 4 × (100 − 1) = 396 filas (F27, F28 y L aún no existían)."""
    origin = pd.Timestamp(day(100))

    training = _training_rows(con, origin)

    assert len(training) == 396
    assert pd.to_datetime(training["date"]).max() == origin
    assert not training["store_closed"].any()
    assert training["sales"].notna().all()
    assert pd.Timestamp(day(CLOSED_DAY)) not in set(pd.to_datetime(training["date"]))
    assert pd.Timestamp(day(101)) not in set(pd.to_datetime(training["date"]))


def test_categories_are_shared_between_training_and_prediction(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """La predicción usa exactamente las categorías del entrenamiento; una categoría no vista
    (la serie L no se entrenó) pasa a NaN en vez de crear una categoría nueva. Los números van
    en float32."""
    training = _training_rows(con, ORIGIN)
    _, categories = _feature_matrix(training, None)
    new_rows = training.head(3).assign(item_id="serie_no_vista")

    matrix, found = _feature_matrix(new_rows, categories)

    assert (
        list(found["item_id"])
        == list(categories["item_id"])
        == sorted(set(STEADY_IDS) | {"F27", "F28"})
    )
    assert str(matrix["item_id"].dtype) == "category"
    assert matrix["item_id"].isna().all()
    assert matrix["lag_28"].dtype == np.float32


# --- Contrato de salida ----------------------------------------------------------------------


def test_output_contract(prediction: pd.DataFrame) -> None:
    """Columnas, date datetime64[ns], len(ids) × horizonte filas, sin NaN, ≥ 0, orden de ids."""
    assert list(prediction.columns) == OUTPUT_COLUMNS
    assert str(prediction["date"].dtype) == "datetime64[ns]"
    assert prediction["is_fallback"].dtype == bool
    assert len(prediction) == len(SERIES) * HORIZON
    assert prediction[["id", "date"]].notna().all().all()
    assert prediction["forecast"].notna().all()
    assert (prediction["forecast"] >= 0).all()
    assert list(prediction["id"].unique()) == list(SERIES)
    first = prediction[prediction["id"] == "S1"]
    assert list(first["date"]) == list(
        pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=HORIZON)
    )


def test_it_fulfils_the_forecaster_interface(con: duckdb.DuckDBPyConnection) -> None:
    model = LightGBMForecaster(con)

    assert isinstance(model, Forecaster)
    assert model.name == "lightgbm_lag28"


def test_duplicate_ids_are_requested_once(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    result = LightGBMForecaster(con, **FAST).predict(history_of(rows), ["S1", "S1", "S2"], ORIGIN)

    assert len(result) == 2 * HORIZON


# --- Fallback y series lanzadas a mitad del horizonte ----------------------------------------


def test_is_fallback_uses_the_28_day_threshold(prediction: pd.DataFrame) -> None:
    """En la ventana de 28 días que acaba en el origen (días 243-270): F27 tiene 27 días con
    datos (< 28 → fallback), F28 tiene 28 (no), las series estables 28 (no) y L ninguno (sí)."""
    flags = prediction.groupby("id")["is_fallback"].agg(["min", "max"])

    assert (flags["min"] == flags["max"]).all()  # la marca es constante en cada serie
    assert flags["min"].to_dict() == {
        "S1": False,
        "S2": False,
        "S3": False,
        "S4": False,
        "F27": True,
        "F28": False,
        "L": True,
    }


def test_days_before_the_launch_are_zero_and_the_series_is_still_predicted(
    prediction: pd.DataFrame,
) -> None:
    """L se lanza el día 281: sus días 271-280 (10 días) no tienen fila en features_daily y valen 0;
    desde el 281 hay predicción del modelo (las 18 filas restantes, con una categoría no vista)."""
    late = prediction[prediction["id"] == "L"].sort_values("date")
    before_launch = late["date"] < pd.Timestamp(day(281))

    assert before_launch.sum() == 10
    assert (late.loc[before_launch, "forecast"] == 0.0).all()
    assert (late.loc[~before_launch, "forecast"] > 0).all()
    assert late["is_fallback"].all()


# --- Errores ---------------------------------------------------------------------------------


def test_a_missing_feature_row_after_launch_is_an_error(rows: list[dict]) -> None:
    """Un hueco en features_daily (S2 sin el día 280, ya lanzada) no se rellena en silencio."""
    connection = build_connection(rows)
    connection.execute("DELETE FROM features_daily WHERE id = 'S2' AND date = ?", [day(280)])

    with pytest.raises(ValueError, match=rf"no tienen fila.*\(S2, {day(280):%Y-%m-%d}\)"):
        LightGBMForecaster(connection, **FAST).predict(history_of(rows), STEADY_IDS, ORIGIN)


def test_an_id_without_any_row_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    with pytest.raises(ValueError, match="no tienen fila.*DESCONOCIDA"):
        LightGBMForecaster(con, **FAST).predict(history_of(rows), ["S1", "DESCONOCIDA"], ORIGIN)


def test_history_after_the_origin_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    leaking = pd.DataFrame(rows)[["id", "date", "sales"]]  # llega hasta el día 300

    with pytest.raises(ValueError, match="Fuga temporal"):
        LightGBMForecaster(con, **FAST).predict(leaking, STEADY_IDS, ORIGIN)


def test_no_training_rows_before_the_first_day_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    with pytest.raises(ValueError, match="No hay filas de entrenamiento"):
        LightGBMForecaster(con, **FAST).predict(
            history_of(rows).iloc[0:0], STEADY_IDS, pd.Timestamp(day(1)) - pd.Timedelta(days=1)
        )


# --- Determinismo, no-fuga y señal -----------------------------------------------------------


def test_two_predictions_are_identical(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    """Hiperparámetros fijos (seed y deterministic) y mismo orden de filas → mismas previsiones,
    también entre dos instancias distintas."""
    history = history_of(rows)
    model = LightGBMForecaster(con, **FAST)

    first = model.predict(history, STEADY_IDS, ORIGIN)
    second = model.predict(history, STEADY_IDS, ORIGIN)
    other_instance = LightGBMForecaster(con, **FAST).predict(history, STEADY_IDS, ORIGIN)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, other_instance)


def test_sales_after_the_origin_never_change_the_prediction(
    prediction: pd.DataFrame,
) -> None:
    """No-fuga de extremo a extremo: las ventas posteriores al origen se sustituyen por 999 y la
    previsión no cambia, porque el modelo solo entrena con fechas <= origen y las features del
    horizonte son lags >= 28 días (ventas <= origen)."""
    altered_rows = build_rows(sales_after_origin=999)
    altered_con = build_connection(altered_rows)

    altered = LightGBMForecaster(altered_con, **FAST).predict(
        history_of(altered_rows), list(SERIES), ORIGIN
    )

    pd.testing.assert_frame_equal(prediction, altered)


def test_it_beats_the_moving_average_on_a_strong_weekly_pattern(
    con: duckdb.DuckDBPyConnection, rows: list[dict], prediction: pd.DataFrame
) -> None:
    """Las ventas tienen un patrón semanal fuerte (10 el fin de semana, 2 entre semana): la media
    móvil 28 predice una constante y falla en cada día (WAPE ≈ 0,5-0,6), mientras que LightGBM ve
    wday y los lags. El umbral es holgado: LightGBM debe tener menos de la mitad del error."""
    history = history_of(rows)
    actuals = actuals_of(rows, STEADY_IDS)
    steady = prediction[prediction["id"].isin(STEADY_IDS)]

    lightgbm_wape = global_metrics(steady, actuals)["wape"]
    moving_average = MovingAverage28().predict(history, STEADY_IDS, ORIGIN)
    moving_average_wape = global_metrics(moving_average, actuals)["wape"]

    assert moving_average_wape > 0.4
    assert lightgbm_wape < 0.5 * moving_average_wape


# --- Lo que guarda para MLflow ---------------------------------------------------------------


def test_training_summary_is_saved_after_each_predict(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    """Parámetros, filas de entrenamiento, tiempos e importancia (gain) por feature."""
    model = LightGBMForecaster(con, **FAST)
    assert model.last_training is None

    model.predict(history_of(rows), STEADY_IDS, ORIGIN)
    summary = model.last_training

    assert summary is not None
    assert summary.n_rows == len(_training_rows(con, ORIGIN))
    assert summary.params["objective"] == "tweedie"
    assert summary.params["min_data_in_leaf"] == 5  # el valor sobrescrito, no el de por defecto
    assert summary.num_boost_round == 60
    assert summary.load_seconds >= 0 and summary.train_seconds > 0
    assert set(summary.feature_importance) == set(FEATURE_COLUMNS)
    assert max(summary.feature_importance.values()) > 0


def test_params_override_the_defaults_without_changing_them(con: duckdb.DuckDBPyConnection) -> None:
    defaults_before = dict(DEFAULT_PARAMS)

    model = LightGBMForecaster(con, params={"num_leaves": 7})

    assert model.params["num_leaves"] == 7
    assert model.params["tweedie_variance_power"] == 1.1  # el resto, por defecto
    assert DEFAULT_PARAMS == defaults_before
    assert DEFAULT_PARAMS["objective"] == "tweedie" and DEFAULT_PARAMS["seed"] == 42
