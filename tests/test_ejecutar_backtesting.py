"""Pruebas del runner de backtesting con el mini-dataset y de sql/20 con clases a mano."""

import duckdb
import numpy as np
import pandas as pd
import pytest
from mini_dataset import write_mini_dataset

from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, split_window
from demandcast.evaluation.ejecutar_backtesting import (
    MEAN_WINDOW,
    METRIC_COLUMNS,
    PREDICTION_COLUMNS,
    load_demand_classes,
    run_backtest,
    save_results,
    summarize,
)
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, DEFAULT_SQL_DIR, run_pipeline
from demandcast.models.baselines import BASELINES

LATE_ID = "FOODS_2_001_CA_1_evaluation"
QUERY_16 = (DEFAULT_SQL_DIR / "16_clasificacion_adi_cv2.sql").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def con(tmp_path_factory: pytest.TempPathFactory) -> duckdb.DuckDBPyConnection:
    """Base en memoria con el pipeline ejecutado sobre el mini-dataset."""
    connection = duckdb.connect()
    run_pipeline(connection, write_mini_dataset(tmp_path_factory.mktemp("mini_runner")))
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def results(con: duckdb.DuckDBPyConnection) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(predictions, metrics) del runner sobre el mini-dataset, calculados una vez."""
    return run_backtest(con)


# --- sql/20 ------------------------------------------------------------------------------------


def hand_made_eda() -> duckdb.DuckDBPyConnection:
    """sales_eda mínima con una serie de cada clase, calculable a mano.

    Umbrales: ADI 1,32 y CV² 0,49. 10 días cada una:
    - S: ventas 2 todos los días -> ADI 1, CV² 0 -> smooth.
    - I: 2 en 5 días y 0 en el resto -> ADI 2, CV² 0 -> intermittent.
    - E: 1 y 9 alternados (10 días) -> ADI 1, media 5, std 4, CV² 0,64 -> erratic.
    - L: 1 y 9 en 5 días y 0 en el resto -> ADI 2, CV² 0,64 -> lumpy.
    - N: sin ventas -> no_sales.
    """
    patterns = {
        "S": ("FOODS", [2] * 10),
        "I": ("FOODS", [2, 0] * 5),
        "E": ("HOUSEHOLD", [1, 9] * 5),
        "L": ("HOUSEHOLD", [1, 0, 9, 0, 1, 0, 9, 0, 1, 0]),
        "N": ("HOBBIES", [0] * 10),
    }
    connection = duckdb.connect()
    connection.execute("CREATE TABLE sales_eda (id VARCHAR, cat_id VARCHAR, sales INTEGER)")
    for series_id, (cat_id, values) in patterns.items():
        connection.executemany(
            "INSERT INTO sales_eda VALUES (?, ?, ?)", [(series_id, cat_id, v) for v in values]
        )
    return connection


def test_sql_20_classifies_each_series_by_hand() -> None:
    with hand_made_eda() as connection:
        classes = load_demand_classes(connection)
    assert classes.to_dict() == {
        "S": "smooth",
        "I": "intermittent",
        "E": "erratic",
        "L": "lumpy",
        "N": "no_sales",
    }


def test_sql_20_matches_the_aggregate_of_sql_16() -> None:
    with hand_made_eda() as connection:
        per_series = connection.sql((DEFAULT_SQL_DIR / "20_clase_por_serie.sql").read_text()).df()
        reference = connection.sql(QUERY_16).df()
    assert_same_counts(per_series, reference)


def assert_same_counts(per_series: pd.DataFrame, reference: pd.DataFrame) -> None:
    counts = per_series.groupby(["cat_id", "demand_class"]).size().rename("n_series")
    expected = reference.set_index(["cat_id", "demand_class"])["n_series"]
    pd.testing.assert_series_equal(counts, expected, check_dtype=False)


def test_sql_20_on_the_mini_dataset_has_no_late_series(con: duckdb.DuckDBPyConnection) -> None:
    classes = load_demand_classes(con)
    assert LATE_ID not in classes.index  # Lanzada tras el corte: sin clase.
    assert set(classes) == {"smooth"}


# --- Integración con el mini-dataset -----------------------------------------------------------


def test_run_backtest_covers_every_model_and_window(
    results: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    predictions, metrics = results
    assert list(predictions.columns) == PREDICTION_COLUMNS
    assert list(metrics.columns) == METRIC_COLUMNS
    models = {model.name for model in BASELINES}
    assert set(predictions["model"]) == models
    assert set(metrics["model"]) == models
    assert sorted(set(metrics["backtest_window"])) == ["W1", "W2", "W3", "W4"]
    global_rows = metrics[metrics["scope"] == "global"]
    assert len(global_rows) == 12
    assert set(global_rows["group"]) == {"all"}


def test_n_obs_adds_up_to_the_actuals_of_each_window(
    con: duckdb.DuckDBPyConnection, results: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    _, metrics = results
    for window in BACKTEST_WINDOWS:
        _, actuals = split_window(con, window)
        in_window = metrics[metrics["backtest_window"] == window.name]
        for scope in ("global", "cat_id", "dept_id", "demand_class"):
            per_model = in_window[in_window["scope"] == scope].groupby("model")["n_obs"].sum()
            assert (per_model == len(actuals)).all(), (window.name, scope)


def test_demand_class_scope_includes_sin_clase_for_the_late_series(
    results: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, metrics = results
    by_class = metrics[(metrics["scope"] == "demand_class") & (metrics["model"] == "naive")]
    w1 = by_class[by_class["backtest_window"] == "W1"].set_index("group")["n_obs"]
    assert w1.to_dict() == {"sin_clase": 16, "smooth": 56}  # 2 series × 28 días + 16 de la tardía.
    w2 = by_class[by_class["backtest_window"] == "W2"]
    assert set(w2["group"]) == {"smooth", "sin_clase"}  # La tardía sigue sin clase en W2.


def test_global_without_fallback_excludes_the_marked_series(
    con: duckdb.DuckDBPyConnection, results: tuple[pd.DataFrame, pd.DataFrame]
) -> None:
    predictions, metrics = results
    marked = predictions[predictions["is_fallback"]]
    assert LATE_ID in set(marked.loc[marked["backtest_window"] == "W1", "id"])
    w1 = metrics[(metrics["backtest_window"] == "W1") & (metrics["model"] == "naive")]
    with_all = w1[w1["scope"] == "global"]["n_obs"].iloc[0]
    without = w1[w1["scope"] == "global_without_fallback"]["n_obs"].iloc[0]
    assert (with_all, without) == (72, 56)  # Sin los 16 días de la serie tardía.
    # Con la serie constante y sin fallback, el naive de W1 solo falla en los ceros.
    assert w1[w1["scope"] == "global_without_fallback"]["mae"].iloc[0] > 0


def test_summarize_mean_is_the_arithmetic_mean_of_the_four_wapes(
    results: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    _, metrics = results
    summary = summarize(metrics)
    assert set(summary["scope"]) == {"global", "global_without_fallback"}
    for scope in ("global", "global_without_fallback"):
        for model in {model.name for model in BASELINES}:
            rows = summary[(summary["scope"] == scope) & (summary["model"] == model)]
            assert list(rows["backtest_window"]) == ["W1", "W2", "W3", "W4", MEAN_WINDOW]
            wapes = rows[rows["backtest_window"] != MEAN_WINDOW]["wape"]
            mean = rows[rows["backtest_window"] == MEAN_WINDOW]["wape"].iloc[0]
            assert mean == pytest.approx(sum(wapes) / 4)
            # Sin NaN en el mini-dataset; el valor coincide con las filas de metrics.
            source = metrics[(metrics["scope"] == scope) & (metrics["model"] == model)]
            assert np.allclose(source["wape"].to_numpy(), wapes.to_numpy())


def test_summarize_mean_is_not_the_pooled_wape() -> None:
    """Dos ventanas con distinto volumen: la media de WAPE no es la WAPE combinada."""
    metrics = pd.DataFrame(
        {
            "model": ["m", "m"],
            "backtest_window": ["W1", "W2"],
            "scope": ["global", "global"],
            "group": ["all", "all"],
            "n_obs": [10, 10],
            "wape": [0.2, 0.6],
            "mae": [1.0, 3.0],
            "rmse": [2.0, 4.0],
        }
    )
    mean = summarize(metrics).query("backtest_window == @MEAN_WINDOW").iloc[0]
    assert (mean["wape"], mean["mae"], mean["rmse"]) == pytest.approx((0.4, 2.0, 3.0))


def test_save_results_writes_two_readable_parquets(
    results: tuple[pd.DataFrame, pd.DataFrame], tmp_path
) -> None:
    predictions, metrics = results
    out_dir = tmp_path / "nuevo" / "backtesting"  # No existe: se crea.
    save_results(predictions, metrics, out_dir)
    with duckdb.connect() as reader:
        for name, frame in (("predictions", predictions), ("metrics", metrics)):
            path = out_dir / f"{name}.parquet"
            read_back = reader.execute(f"SELECT * FROM read_parquet('{path.as_posix()}')").df()
            assert list(read_back.columns) == list(frame.columns)
            assert len(read_back) == len(frame)


def test_parquet_column_is_queryable_without_quotes(
    results: tuple[pd.DataFrame, pd.DataFrame], tmp_path
) -> None:
    """`window` es palabra reservada de DuckDB; backtest_window se consulta sin comillas."""
    predictions, metrics = results
    save_results(predictions, metrics, tmp_path)
    path = (tmp_path / "metrics.parquet").as_posix()
    with duckdb.connect() as reader:
        found = reader.execute(
            f"SELECT DISTINCT backtest_window FROM read_parquet('{path}') ORDER BY backtest_window"
        ).fetchall()
    assert [row[0] for row in found] == ["W1", "W2", "W3", "W4"]


# --- Base real ---------------------------------------------------------------------------------


@pytest.mark.datos_reales
@pytest.mark.skipif(
    not DEFAULT_DB_PATH.is_file(),
    reason="Base real no construida: ejecuta python -m demandcast.features.cargar_duckdb.",
)
def test_real_sql_20_has_3048_series_and_matches_sql_16() -> None:
    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as real:
        per_series = real.sql((DEFAULT_SQL_DIR / "20_clase_por_serie.sql").read_text()).df()
        reference = real.sql(QUERY_16).df()
    assert len(per_series) == 3048
    assert per_series["id"].is_unique
    assert_same_counts(per_series, reference)
