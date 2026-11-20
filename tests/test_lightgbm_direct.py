"""Pruebas del modelo LightGBM directo con una features_daily sintética (construida con sql/05).

Reutiliza las series de test_lightgbm_model (día 1 = 2011-01-29, 300 días, origen en el día 270;
S1..S4 estables, F27/F28 en el umbral del fallback, L lanzada dentro del horizonte) y añade un
conjunto con cambios de nivel para la prueba de señal.
"""

import duckdb
import numpy as np
import pandas as pd
import pytest
from test_features import CLOSED_DAY, create_sales_daily, day, make_row
from test_lightgbm_model import (
    HORIZON,
    ORIGIN,
    SERIES,
    STEADY_IDS,
    actuals_of,
    build_connection,
    build_rows,
    history_of,
)

from demandcast.evaluation.metricas import global_metrics
from demandcast.features.cargar_duckdb import DEFAULT_SQL_DIR
from demandcast.features.features_origen import training_origins
from demandcast.models.baselines import OUTPUT_COLUMNS, Forecaster
from demandcast.models.lightgbm_direct import (
    CATEGORICAL_COLUMNS,
    DIRECT_FEATURE_COLUMNS,
    LightGBMDirectForecaster,
)
from demandcast.models.lightgbm_model import DEFAULT_PARAMS, LightGBMForecaster

# Pocos árboles, hojas pequeñas y pocos orígenes: los datos sintéticos son diminutos.
N_SHIFT_SERIES = 30
FAST = {
    "n_training_origins": 20,
    "params": {"min_data_in_leaf": 5, "num_leaves": 15},
    "num_boost_round": 60,
}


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
    return LightGBMDirectForecaster(con, **FAST).predict(history_of(rows), list(SERIES), ORIGIN)


# --- Features y conjunto de entrenamiento ----------------------------------------------------


def test_feature_columns_include_the_horizon_and_never_the_target_or_keys() -> None:
    """h es feature; sales (objetivo), store_closed (usa el propio día), origin, id y date no."""
    assert "h" in DIRECT_FEATURE_COLUMNS
    assert not {"sales", "store_closed", "origin", "id", "date"} & set(DIRECT_FEATURE_COLUMNS)
    assert len(set(DIRECT_FEATURE_COLUMNS)) == len(DIRECT_FEATURE_COLUMNS)
    assert set(CATEGORICAL_COLUMNS) <= set(DIRECT_FEATURE_COLUMNS)
    assert {"item_id", "dept_id", "cat_id"} <= set(CATEGORICAL_COLUMNS)


def test_training_dataset_only_uses_origins_whose_targets_stop_at_the_origin(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """No-fuga: con el origen en el día 100 y 2 orígenes de entrenamiento (días 65 y 72), los
    objetivos van de 66 a 100: ninguno pasa del origen. A mano: S1..S4 × 28 h × 2 orígenes = 224
    filas, ni una de tienda cerrada (el día 40 queda fuera de 66..100) ni sin ventas."""
    origin = pd.Timestamp(day(100))
    model = LightGBMDirectForecaster(con, n_training_origins=2)

    training = model._training_dataset(origin)

    assert sorted(training["origin"].unique()) == [pd.Timestamp(day(65)), pd.Timestamp(day(72))]
    assert training["origin"].max() + pd.Timedelta(days=28) <= origin
    assert training["date"].max() == origin  # origen 72 + h 28: el último objetivo es el origen
    assert training["date"].min() == pd.Timestamp(day(66))
    assert len(training) == 224
    assert not training["store_closed"].any()
    assert training["sales"].notna().all()


def test_training_drops_closed_days_and_missing_sales(con: duckdb.DuckDBPyConnection) -> None:
    """Con origen en el día 62 y 1 origen (día 34), los objetivos son 35..62 y el 40 es de tienda
    cerrada: S1..S4 × (28 − 1) = 108 filas."""
    training = LightGBMDirectForecaster(con, n_training_origins=1)._training_dataset(
        pd.Timestamp(day(62))
    )

    assert len(training) == 108
    assert pd.Timestamp(day(CLOSED_DAY)) not in set(training["date"])


def test_training_origins_are_the_ones_of_the_project(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Entrena con exactamente training_origins(origen, n); el más reciente es origen − 28."""
    origins = training_origins(ORIGIN, 20)
    assert origins[-1] == (ORIGIN - pd.Timedelta(days=28)).date()

    training = LightGBMDirectForecaster(con, n_training_origins=20)._training_dataset(ORIGIN)

    assert sorted(o.date() for o in training["origin"].unique()) == origins
    assert training["date"].max() <= ORIGIN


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
    model = LightGBMDirectForecaster(con)

    assert isinstance(model, Forecaster)
    assert model.name == "lightgbm_direct"
    assert LightGBMForecaster(con).name == "lightgbm_lag28"
    assert model.n_training_origins == 52


def test_duplicate_ids_are_requested_once(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    result = LightGBMDirectForecaster(con, **FAST).predict(
        history_of(rows), ["S1", "S1", "S2"], ORIGIN
    )

    assert len(result) == 2 * HORIZON


def test_the_prediction_uses_the_requested_origin(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    """Pedir otro origen (día 262) desplaza las fechas: origen + 1 .. origen + 28."""
    origin = pd.Timestamp(day(262))
    history = history_of(rows)
    history = history[history["date"] <= origin]

    result = LightGBMDirectForecaster(con, **FAST).predict(history, STEADY_IDS, origin)

    first = result[result["id"] == "S1"]
    assert first["date"].min() == origin + pd.Timedelta(days=1)
    assert first["date"].max() == origin + pd.Timedelta(days=28)


# --- Fallback y series lanzadas a mitad del horizonte ----------------------------------------


def test_is_fallback_uses_the_28_day_threshold(prediction: pd.DataFrame) -> None:
    """Hasta el origen (día 270): F27 tiene 27 días con datos (< 28 → fallback), F28 tiene 28
    (no), las series estables más y L ninguno (sí)."""
    flags = prediction.groupby("id")["is_fallback"].agg(["min", "max"])

    assert (flags["min"] == flags["max"]).all()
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
    """L se lanza el día 281: sus días 271-280 (10) no tienen fila y valen 0; desde el 281 hay
    predicción del modelo (18 filas, con features de ventas vacías y una categoría no vista)."""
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
        LightGBMDirectForecaster(connection, **FAST).predict(history_of(rows), STEADY_IDS, ORIGIN)


def test_an_id_without_any_row_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    with pytest.raises(ValueError, match="no tienen fila.*DESCONOCIDA"):
        LightGBMDirectForecaster(con, **FAST).predict(
            history_of(rows), ["S1", "DESCONOCIDA"], ORIGIN
        )


def test_history_after_the_origin_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    leaking = pd.DataFrame(rows)[["id", "date", "sales"]]  # llega hasta el día 300

    with pytest.raises(ValueError, match="Fuga temporal"):
        LightGBMDirectForecaster(con, **FAST).predict(leaking, STEADY_IDS, ORIGIN)


def test_no_training_rows_is_an_error(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    with pytest.raises(ValueError, match="No hay filas de entrenamiento"):
        LightGBMDirectForecaster(con, **FAST).predict(
            history_of(rows).iloc[0:0], STEADY_IDS, pd.Timestamp(day(1)) - pd.Timedelta(days=1)
        )


def test_a_horizon_beyond_28_days_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    with pytest.raises(ValueError, match="horizonte"):
        LightGBMDirectForecaster(con, **FAST).predict(
            history_of(rows), STEADY_IDS, ORIGIN, horizon=29
        )


# --- Determinismo y no-fuga ------------------------------------------------------------------


def test_two_predictions_are_identical(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    """Hiperparámetros fijos (seed y deterministic) y mismo orden de filas → mismas previsiones,
    también entre dos instancias distintas."""
    history = history_of(rows)
    model = LightGBMDirectForecaster(con, **FAST)

    first = model.predict(history, STEADY_IDS, ORIGIN)
    second = model.predict(history, STEADY_IDS, ORIGIN)
    other_instance = LightGBMDirectForecaster(con, **FAST).predict(history, STEADY_IDS, ORIGIN)

    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(first, other_instance)


def test_sales_after_the_origin_never_change_the_prediction(prediction: pd.DataFrame) -> None:
    """No-fuga de extremo a extremo en una base donde SÍ hay ventas posteriores al origen (días
    271-300): se sustituyen por 999 y la previsión no cambia. Si el entrenamiento usara un origen
    con objetivos posteriores al origen del pedido (o las features miraran más allá), cambiaría."""
    altered_rows = build_rows(sales_after_origin=999)
    altered_con = build_connection(altered_rows)

    altered = LightGBMDirectForecaster(altered_con, **FAST).predict(
        history_of(altered_rows), list(SERIES), ORIGIN
    )

    pd.testing.assert_frame_equal(prediction, altered)


def test_sales_after_the_origin_are_really_present_in_the_base(
    con: duckdb.DuckDBPyConnection,
) -> None:
    """Protege el test anterior: la base sí tiene ventas después del origen (si no, no probaría
    nada) y el entrenamiento no las ve."""
    after = con.execute(
        "SELECT COUNT(*) FROM features_daily WHERE date > ? AND sales > 0", [ORIGIN.date()]
    ).fetchall()[0][0]
    training = LightGBMDirectForecaster(con, **FAST)._training_dataset(ORIGIN)

    assert after > 0
    assert training["date"].max() <= ORIGIN


# --- Señal: cambio de nivel reciente ---------------------------------------------------------


def level_shift_rows() -> list[dict]:
    """30 series con nivel constante por bloques de 28 días y niveles aleatorios fijos.

    Cada serie cambia de nivel en un día distinto (así la fecha por sí sola no delata el nivel):
    la serie i cambia en los días 250 + i % 20 − 28k. El último cambio de cada serie cae entre 21
    y 2 días antes del origen (270): los lags 28 de la semana 1 (días 243-249) y sus medias aún
    ven el nivel viejo, y la media de 7 días del origen ya ve el nuevo. El siguiente cambio cae
    el día 278 o después, fuera de la semana 1: ninguno de los dos modelos puede conocerlo.
    """
    levels = np.random.default_rng(7).integers(3, 40, size=(N_SHIFT_SERIES, 12))
    rows = []
    for i in range(N_SHIFT_SERIES):
        change = 250 + i % 20
        for n in range(1, 301):
            block = 10 - (change - n + 27) // 28 if n < change else 10
            rows.append(make_row(f"T{i}", n, int(levels[i, block])))
    return rows


def test_direct_picks_up_a_recent_level_shift_better_than_lag28_in_week_one() -> None:
    """En la semana 1 del horizonte (días 271-277) el modelo con lags ≥ 28 predice el nivel viejo;
    el directo ve el nuevo en mean_7/last_sales y tiene un error claramente menor."""
    rows = level_shift_rows()
    connection = duckdb.connect()
    create_sales_daily(connection, rows)
    connection.execute((DEFAULT_SQL_DIR / "05_features.sql").read_text(encoding="utf-8"))
    ids = [f"T{i}" for i in range(N_SHIFT_SERIES)]
    history = history_of(rows)
    week_one = actuals_of(rows, ids)
    week_one = week_one[week_one["date"] <= ORIGIN + pd.Timedelta(days=7)]
    kwargs = {"params": FAST["params"], "num_boost_round": FAST["num_boost_round"]}

    direct = LightGBMDirectForecaster(connection, **{**FAST, "n_training_origins": 30}).predict(
        history, ids, ORIGIN
    )
    lag28 = LightGBMForecaster(connection, **kwargs).predict(history, ids, ORIGIN)
    direct_wape = global_metrics(direct, week_one)["wape"]
    lag28_wape = global_metrics(lag28, week_one)["wape"]
    connection.close()

    assert lag28_wape > 0.2  # el modelo viejo falla de verdad: el cambio de nivel es grande
    # A mano con estos datos: ~0,19 frente a ~0,39; el umbral deja margen.
    assert direct_wape < 0.7 * lag28_wape


# --- Lo que guarda para MLflow ---------------------------------------------------------------


def test_training_summary_is_saved_after_each_predict(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    """Parámetros, filas de entrenamiento, tiempos e importancia (gain) por feature."""
    model = LightGBMDirectForecaster(con, **FAST)
    assert model.last_training is None

    model.predict(history_of(rows), STEADY_IDS, ORIGIN)
    summary = model.last_training

    assert summary is not None
    assert summary.n_rows == len(model._training_dataset(ORIGIN))
    assert summary.params["objective"] == "tweedie"
    assert summary.params["min_data_in_leaf"] == 5
    assert summary.num_boost_round == 60
    assert summary.load_seconds >= 0 and summary.train_seconds > 0
    assert set(summary.feature_importance) == set(DIRECT_FEATURE_COLUMNS)
    assert max(summary.feature_importance.values()) > 0


def test_params_override_the_defaults_without_changing_them(con: duckdb.DuckDBPyConnection) -> None:
    defaults_before = dict(DEFAULT_PARAMS)

    model = LightGBMDirectForecaster(con, params={"num_leaves": 7})

    assert model.params["num_leaves"] == 7
    assert model.params["tweedie_variance_power"] == 1.1
    assert DEFAULT_PARAMS == defaults_before
