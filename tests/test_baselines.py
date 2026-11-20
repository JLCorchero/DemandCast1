"""Pruebas de los baselines con series sintéticas calculadas a mano y con la base real."""

import duckdb
import pandas as pd
import pytest
from test_backtesting import write_mini_dataset  # mini-dataset compartido con el split

from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, split_window
from demandcast.evaluation.metricas import global_metrics
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, run_pipeline
from demandcast.models.baselines import (
    BASELINES,
    Forecaster,
    MovingAverage28,
    Naive,
    SeasonalNaive7,
)

ORIGIN = pd.Timestamp("2016-01-31")
NAIVE, SEASONAL, MOVING = Naive(), SeasonalNaive7(), MovingAverage28()


def series(series_id: str, values: list[float], origin: pd.Timestamp = ORIGIN) -> pd.DataFrame:
    """Historia de una serie sin huecos que acaba en el origen (último valor = origen)."""
    dates = pd.date_range(end=origin, periods=len(values), freq="D")
    return pd.DataFrame({"id": series_id, "date": dates, "sales": values})


def forecast_of(result: pd.DataFrame, series_id: str) -> list[float]:
    """Previsiones de una serie en orden de fecha."""
    rows = result[result["id"] == series_id].sort_values("date")
    return rows["forecast"].tolist()


def fallback_of(result: pd.DataFrame, series_id: str) -> bool:
    """Marca is_fallback de una serie (constante en sus filas)."""
    flags = result.loc[result["id"] == series_id, "is_fallback"]
    assert flags.nunique() == 1
    return bool(flags.iloc[0])


# 35 días: la última semana (días origen-6..origen) vale 1..7 y antes hay otros valores.
WEEKLY = [50.0] * 28 + [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]


def test_naive_repeats_the_last_value() -> None:
    history = series("A", [5.0, 9.0, 4.0])
    result = NAIVE.predict(history, ["A"], ORIGIN, horizon=5)

    assert forecast_of(result, "A") == [4.0] * 5
    assert not fallback_of(result, "A")


def test_moving_average_is_the_mean_of_the_last_28_days_and_ignores_older() -> None:
    # 30 días: los 2 primeros (100) quedan fuera de la ventana de 28; el resto es 1..28.
    history = series("A", [100.0, 100.0] + [float(n) for n in range(1, 29)])
    result = MOVING.predict(history, ["A"], ORIGIN, horizon=3)

    assert forecast_of(result, "A") == [14.5] * 3
    assert not fallback_of(result, "A")


def test_seasonal_naive_maps_each_day_to_the_same_weekday_of_the_last_week() -> None:
    """Origen = día 7 de la última semana (valor 7). h=1 repite el día 1 (valor 1),
    h=7 el día 7, h=8 de nuevo el día 1 y h=28 el día 7."""
    result = SEASONAL.predict(series("A", WEEKLY), ["A"], ORIGIN, horizon=28)
    forecast = forecast_of(result, "A")

    assert forecast[0] == 1.0  # h=1
    assert forecast[6] == 7.0  # h=7
    assert forecast[7] == 1.0  # h=8
    assert forecast[27] == 7.0  # h=28
    assert forecast == [float(n % 7 or 7) for n in range(1, 29)]
    assert not fallback_of(result, "A")


def test_seasonal_naive_dates_follow_the_origin() -> None:
    result = SEASONAL.predict(series("A", WEEKLY), ["A"], ORIGIN, horizon=28)
    dates = result.sort_values("date")["date"]

    assert dates.iloc[0] == ORIGIN + pd.Timedelta(days=1)
    assert dates.iloc[-1] == ORIGIN + pd.Timedelta(days=28)


def test_series_without_history_is_zero_and_marked_for_every_baseline() -> None:
    history = series("A", [3.0] * 30)
    for model in BASELINES:
        result = model.predict(history, ["A", "NEW"], ORIGIN, horizon=4)

        assert forecast_of(result, "NEW") == [0.0] * 4
        assert fallback_of(result, "NEW")


def test_short_history_falls_back_to_the_mean_of_available_days() -> None:
    history = series("S", [2.0, 4.0, 9.0])  # media 5, 3 días
    seasonal = SEASONAL.predict(history, ["S"], ORIGIN, horizon=10)
    moving = MOVING.predict(history, ["S"], ORIGIN, horizon=10)
    naive = NAIVE.predict(history, ["S"], ORIGIN, horizon=10)

    assert forecast_of(seasonal, "S") == [5.0] * 10
    assert forecast_of(moving, "S") == [5.0] * 10
    assert fallback_of(seasonal, "S") and fallback_of(moving, "S")
    # El naive solo necesita 1 día: con 3 no es fallback.
    assert forecast_of(naive, "S") == [9.0] * 10
    assert not fallback_of(naive, "S")


def test_fallback_thresholds_are_1_7_and_28_days() -> None:
    for days, expected in [(6, (False, True, True)), (7, (False, False, True)), (28, (False,) * 3)]:
        history = series("A", [1.0] * days)
        flags = tuple(fallback_of(m.predict(history, ["A"], ORIGIN, 2), "A") for m in BASELINES)
        assert flags == expected, days


def test_future_history_is_rejected() -> None:
    history = pd.concat(
        [series("A", [1.0] * 10), series("A", [1.0], ORIGIN + pd.Timedelta(days=1))]
    )
    for model in BASELINES:
        with pytest.raises(ValueError, match="Fuga temporal"):
            model.predict(history, ["A"], ORIGIN)


def test_rows_older_than_28_days_do_not_change_any_prediction() -> None:
    recent = series("A", [float(n) for n in range(28)])
    older = series("A", [999.0] * 20, ORIGIN - pd.Timedelta(days=28))
    full = pd.concat([older, recent])
    for model in BASELINES:
        base = model.predict(recent, ["A"], ORIGIN)
        extended = model.predict(full, ["A"], ORIGIN)
        pd.testing.assert_frame_equal(base, extended)


def test_output_contract() -> None:
    history = pd.concat(
        [series("A", [1.0] * 40), series("B", [2.0] * 40), series("EXTRA", [9.0] * 40)]
    )
    ids = ["B", "A", "NEW"]
    for model in BASELINES:
        result = model.predict(history, ids, ORIGIN, horizon=28)

        assert list(result.columns) == ["id", "date", "forecast", "is_fallback"]
        assert result["date"].dtype == "datetime64[ns]"
        assert result["forecast"].dtype == "float64"
        assert result["is_fallback"].dtype == bool
        assert not result["forecast"].isna().any()
        assert len(result) == len(ids) * 28
        assert set(result["id"]) == set(ids)  # EXTRA no aparece
        assert not result.duplicated(["id", "date"]).any()


def test_input_validation() -> None:
    history = series("A", [1.0] * 10)
    with pytest.raises(ValueError, match="columnas"):
        NAIVE.predict(history.drop(columns="sales"), ["A"], ORIGIN)
    with pytest.raises(ValueError, match="horizonte"):
        NAIVE.predict(history, ["A"], ORIGIN, horizon=0)
    with pytest.raises(ValueError, match="duplicados"):
        NAIVE.predict(pd.concat([history, history]), ["A"], ORIGIN)


def test_baselines_follow_the_forecaster_protocol() -> None:
    assert [model.name for model in BASELINES] == ["naive", "seasonal_naive_7", "moving_average_28"]
    for model in BASELINES:
        assert isinstance(model, Forecaster)


def test_python_date_origin_is_accepted() -> None:
    result = NAIVE.predict(series("A", [1.0, 2.0]), ["A"], ORIGIN.date(), horizon=2)
    assert forecast_of(result, "A") == [2.0, 2.0]


# --- Integración con splits y métricas ---------------------------------------------------------


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ejecutado sobre el mini-dataset del backtesting."""
    connection = duckdb.connect()
    run_pipeline(connection, write_mini_dataset(tmp_path_factory.mktemp("mini_baselines")))
    yield connection
    connection.close()


def test_mini_dataset_flows_into_global_metrics(con: duckdb.DuckDBPyConnection) -> None:
    """split_window -> predict -> global_metrics, incluida la serie lanzada en el horizonte."""
    window = BACKTEST_WINDOWS[0]
    history, actuals = split_window(con, window)
    origin = history["date"].max()
    ids = actuals["id"].unique()

    for model in BASELINES:
        predictions = model.predict(history, ids, origin)
        metrics = global_metrics(predictions, actuals)

        assert metrics.notna().all()
        assert fallback_of(predictions, "FOODS_2_001_CA_1_evaluation")


# --- Base real ---------------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_w1_baselines_cover_every_actual() -> None:
    """Con la base real en W1, los 3 baselines cubren todos los reales y la serie
    lanzada dentro del horizonte (FOODS_3_595) sale marcada. Sin cifras de WAPE."""
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        history, actuals = split_window(real, BACKTEST_WINDOWS[0])
    origin = history["date"].max()
    ids = actuals["id"].unique()

    for model in BASELINES:
        predictions = model.predict(history, ids, origin)
        keys = set(zip(predictions["id"], predictions["date"], strict=True))

        assert set(zip(actuals["id"], actuals["date"], strict=True)) <= keys
        assert fallback_of(predictions, "FOODS_3_595_CA_1_evaluation")
        assert global_metrics(predictions, actuals).notna().all()
