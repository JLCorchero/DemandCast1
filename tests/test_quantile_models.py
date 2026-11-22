"""Pruebas de los modelos cuantílicos (4.3) con los datasets sintéticos de los tests de LightGBM."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from test_features import make_row
from test_lightgbm_model import (
    HORIZON,
    N_DAYS,
    ORIGIN,
    ORIGIN_DAY,
    SERIES,
    STEADY_IDS,
    build_connection,
    build_rows,
    history_of,
)

import demandcast.models.quantile_models as quantile_models
from demandcast.models.quantile_models import (
    QUANTILE_OUTPUT_COLUMNS,
    EmpiricalQuantileBaseline,
    LightGBMQuantileForecaster,
)

# Pocos árboles, hojas pequeñas y pocos orígenes: los datos sintéticos son diminutos.
FAST = {
    "n_training_origins": 20,
    "params": {"min_data_in_leaf": 5, "num_leaves": 15},
    "num_boost_round": 40,
}
QUANTILES = (0.1, 0.5, 0.9)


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
    return LightGBMQuantileForecaster(con, **FAST).predict_quantiles(
        history_of(rows), list(SERIES), ORIGIN, QUANTILES
    )


# --- LightGBMQuantileForecaster --------------------------------------------------------------


def test_output_contract(prediction: pd.DataFrame) -> None:
    """Columnas, tipos, len(ids) × 28 × cuantiles filas y sin NaN."""
    assert list(prediction.columns) == QUANTILE_OUTPUT_COLUMNS
    assert str(prediction["date"].dtype) == "datetime64[ns]"
    assert prediction["quantile"].dtype == float
    assert prediction["is_fallback"].dtype == bool
    assert len(prediction) == len(SERIES) * HORIZON * len(QUANTILES)
    assert sorted(prediction["quantile"].unique()) == list(QUANTILES)
    assert prediction["value"].notna().all()
    assert not prediction.duplicated(["id", "date", "quantile"]).any()
    first = prediction[(prediction["id"] == "S1") & (prediction["quantile"] == 0.5)]
    assert list(first["date"]) == list(
        pd.date_range(ORIGIN + pd.Timedelta(days=1), periods=HORIZON)
    )


def test_training_set_is_built_once_and_one_booster_per_quantile(
    con: duckdb.DuckDBPyConnection, rows: list[dict], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Un origen y 3 cuantiles: 1 construcción del conjunto y 3 `lgb.train`, con alpha = τ."""
    model = LightGBMQuantileForecaster(con, **FAST)
    builds = []
    original_dataset = model._training_dataset
    monkeypatch.setattr(
        model, "_training_dataset", lambda origin: builds.append(origin) or original_dataset(origin)
    )
    trained = []
    original_train = quantile_models.lgb.train
    monkeypatch.setattr(
        quantile_models.lgb,
        "train",
        lambda params, *args, **kwargs: (
            trained.append(params) or original_train(params, *args, **kwargs)
        ),
    )

    model.predict_quantiles(history_of(rows), STEADY_IDS, ORIGIN, QUANTILES)

    assert len(builds) == 1
    assert [params["alpha"] for params in trained] == list(QUANTILES)
    assert {params["objective"] for params in trained} == {"quantile"}
    assert all("tweedie_variance_power" not in params for params in trained)
    assert list(model.booster_seconds) == list(QUANTILES)
    assert model.last_training is not None and model.last_training.n_rows > 0


def test_same_hyperparameters_as_the_direct_model_except_the_objective() -> None:
    from demandcast.models.lightgbm_model import DEFAULT_PARAMS

    model = LightGBMQuantileForecaster(duckdb.connect())
    same = {
        k: v for k, v in DEFAULT_PARAMS.items() if k not in ("objective", "tweedie_variance_power")
    }
    assert {k: v for k, v in model.params.items() if k != "objective"} == same
    assert model.params["objective"] == "quantile"
    assert model.n_training_origins == 52


def test_history_after_the_origin_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    leaking = pd.DataFrame(rows)[["id", "date", "sales"]]  # llega hasta el día 300
    with pytest.raises(ValueError, match="Fuga temporal"):
        LightGBMQuantileForecaster(con, **FAST).predict_quantiles(
            leaking, STEADY_IDS, ORIGIN, QUANTILES
        )


@pytest.mark.parametrize("quantiles", [(0.0, 0.5), (0.5, 1.0), (0.5, 0.5), ()])
def test_invalid_quantiles_are_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict], quantiles: tuple[float, ...]
) -> None:
    with pytest.raises(ValueError, match="uantiles"):
        LightGBMQuantileForecaster(con, **FAST).predict_quantiles(
            history_of(rows), STEADY_IDS, ORIGIN, quantiles
        )


def test_horizon_beyond_28_days_is_an_error(
    con: duckdb.DuckDBPyConnection, rows: list[dict]
) -> None:
    with pytest.raises(ValueError, match="horizonte"):
        LightGBMQuantileForecaster(con, **FAST).predict_quantiles(
            history_of(rows), STEADY_IDS, ORIGIN, QUANTILES, horizon=29
        )


def test_no_training_rows_is_an_error(con: duckdb.DuckDBPyConnection, rows: list[dict]) -> None:
    from test_features import day

    with pytest.raises(ValueError, match="No hay filas de entrenamiento"):
        LightGBMQuantileForecaster(con, **FAST).predict_quantiles(
            history_of(rows).iloc[0:0],
            STEADY_IDS,
            pd.Timestamp(day(1)) - pd.Timedelta(days=1),
            QUANTILES,
        )


def test_pre_launch_days_are_zero_for_every_quantile_and_fallback_is_marked(
    prediction: pd.DataFrame,
) -> None:
    """L se lanza el día 281: sus 10 días previos valen 0 en todos los cuantiles."""
    late = prediction[prediction["id"] == "L"]
    before_launch = late["date"] < pd.Timestamp(ORIGIN + pd.Timedelta(days=11))
    assert (late.loc[before_launch, "value"] == 0.0).all()
    assert before_launch.sum() == 10 * len(QUANTILES)
    flags = prediction.groupby("id")["is_fallback"].agg(["min", "max"])
    assert (flags["min"] == flags["max"]).all()
    assert flags.loc["L", "min"] and flags.loc["F27", "min"] and not flags.loc["S1", "min"]


def test_sales_after_the_origin_never_change_the_quantiles(prediction: pd.DataFrame) -> None:
    """No-fuga de extremo a extremo: ventas posteriores al origen = 999 y nada cambia."""
    altered_rows = build_rows(sales_after_origin=999)
    altered = LightGBMQuantileForecaster(build_connection(altered_rows), **FAST).predict_quantiles(
        history_of(altered_rows), list(SERIES), ORIGIN, QUANTILES
    )
    pd.testing.assert_frame_equal(prediction, altered)


def test_noisy_data_the_upper_quantile_is_above_the_lower_one_in_most_rows() -> None:
    """Series con ruido conocido (Poisson alrededor de 6): antes de reordenar, q0,9 > q0,1 en la
    mayoría de las filas (con 5 filas de 8 en el caso peor sería azar)."""
    generator = np.random.default_rng(0)
    noisy = [
        make_row(f"N{i}", n, int(generator.poisson(6)))
        for i in range(4)
        for n in range(1, N_DAYS + 1)
    ]
    connection = build_connection(noisy)
    ids = [f"N{i}" for i in range(4)]
    history = pd.DataFrame(noisy)
    history = history.loc[history["date"] <= ORIGIN, ["id", "date", "sales"]]

    result = LightGBMQuantileForecaster(connection, **FAST).predict_quantiles(
        history, ids, ORIGIN, (0.1, 0.9)
    )

    wide = result.pivot(index=["id", "date"], columns="quantile", values="value")
    assert (wide[0.9] > wide[0.1]).mean() > 0.9
    assert ORIGIN_DAY < N_DAYS


# --- EmpiricalQuantileBaseline ---------------------------------------------------------------

BASE_ORIGIN = pd.Timestamp("2020-03-31")


def _day(k: int) -> pd.Timestamp:
    """Día k de la historia: k = 70 es el origen y k = 1 queda 69 días antes."""
    return BASE_ORIGIN - pd.Timedelta(days=70 - k)


def make_history() -> pd.DataFrame:
    """A vende k el día k; B igual salvo un día sin venta real (k = 65, NaN); los dos tienen 0 el
    día 60 (tienda cerrada: ventas totales 0). D solo tiene los 3 últimos días (5, 7, 9)."""
    records = []
    for k in range(1, 71):
        closed = k == 60
        records.append(("A", _day(k), 0 if closed else k))
        records.append(("B", _day(k), 0 if closed else (np.nan if k == 65 else k)))
    for k, sales in ((68, 5), (69, 7), (70, 9)):
        records.append(("D", _day(k), sales))
    for k, sales in ((59, 4), (60, 0), (61, 6)):  # E: tres días, uno de ellos el cerrado
        records.append(("E", _day(k), sales))
    return pd.DataFrame(records, columns=["id", "date", "sales"])


@pytest.fixture(scope="module")
def empirical() -> pd.DataFrame:
    return EmpiricalQuantileBaseline().predict_quantiles(
        make_history(), ["A", "B", "C", "D", "E"], BASE_ORIGIN, (0.1, 0.5, 0.9)
    )


def _value(frame: pd.DataFrame, series: str, quantile: float) -> float:
    values = frame[(frame["id"] == series) & (frame["quantile"] == quantile)]["value"].unique()
    assert len(values) == 1  # igual para los 28 días
    return float(values[0])


def test_empirical_values_by_hand(empirical: pd.DataFrame) -> None:
    """A: últimos 56 días reales sin el cerrado (k = 60): 14..59 y 61..70. Ordenados, el método
    "higher" toma el índice ⌈q·55⌉: q0,1 → 6 (valor 20), q0,5 → 28 (valor 42), q0,9 → 50
    (índice 46 en adelante son 61..70 → 65).
    B además no tiene real el día 65: 13..59, 61..64 y 66..70 → q0,1 = 19, q0,5 = 41, q0,9 = 64.
    E (4, el día cerrado 0 y 6): el cerrado no cuenta, así que quedan [4, 6] y las posiciones
    0,1 / 0,5 / 0,9 toman el índice 1 ("higher") → 6, 6, 6 (con el cero serían 4, 4, 6).
    D (3 días: 5, 7, 9): posiciones 0,2 / 1 / 1,8 → "higher" toma los índices 1, 1 y 2: 7, 7, 9."""
    assert [_value(empirical, "A", q) for q in (0.1, 0.5, 0.9)] == [20, 42, 65]
    assert [_value(empirical, "B", q) for q in (0.1, 0.5, 0.9)] == [19, 41, 64]
    assert [_value(empirical, "D", q) for q in (0.1, 0.5, 0.9)] == [7, 7, 9]
    assert [_value(empirical, "E", q) for q in (0.1, 0.5, 0.9)] == [6, 6, 6]


def test_empirical_series_without_history_is_zero_and_fallback(empirical: pd.DataFrame) -> None:
    only_c = empirical[empirical["id"] == "C"]
    assert (only_c["value"] == 0).all()
    assert only_c["is_fallback"].all()
    assert not empirical[empirical["id"].isin(["A", "B", "D", "E"])]["is_fallback"].any()


def test_empirical_contract(empirical: pd.DataFrame) -> None:
    assert list(empirical.columns) == QUANTILE_OUTPUT_COLUMNS
    assert len(empirical) == 5 * 28 * 3
    dates = empirical[(empirical["id"] == "A") & (empirical["quantile"] == 0.5)]["date"]
    assert list(dates) == list(pd.date_range(BASE_ORIGIN + pd.Timedelta(days=1), periods=28))


def test_empirical_history_after_the_origin_is_an_error() -> None:
    history = make_history()
    leaking = pd.concat(
        [
            history,
            pd.DataFrame({"id": ["A"], "date": [BASE_ORIGIN + pd.Timedelta(days=1)], "sales": [1]}),
        ]
    )
    with pytest.raises(ValueError, match="Fuga temporal"):
        EmpiricalQuantileBaseline().predict_quantiles(leaking, ["A"], BASE_ORIGIN, (0.5,))


def test_empirical_ignores_future_sales_after_the_origin_by_construction() -> None:
    """Las ventas anteriores a los últimos 56 días reales no influyen: cambiar el día 5 no mueve
    nada."""
    history = make_history()
    altered = history.assign(sales=np.where(history["date"] == _day(5), 9999, history["sales"]))
    base = EmpiricalQuantileBaseline().predict_quantiles(history, ["A"], BASE_ORIGIN, (0.9,))
    other = EmpiricalQuantileBaseline().predict_quantiles(altered, ["A"], BASE_ORIGIN, (0.9,))
    pd.testing.assert_frame_equal(base, other)
