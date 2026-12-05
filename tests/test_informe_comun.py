"""Pruebas de las utilidades comunes de los informes (`informe_comun`, tarea 4.5)."""

import logging
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from informe_helpers import MINI_ORIGIN, write_mini_db, write_mini_predictions

from demandcast.evaluation import (
    analisis_naive_estacional,
    informe_bootstrap,
    informe_coste,
    informe_intervalos,
    informe_modelos,
)
from demandcast.evaluation.backtesting import BacktestWindow
from demandcast.evaluation.informe_comun import (
    DIRECT_MODEL,
    EMPIRICAL_MODEL,
    LAG_MODEL,
    MODEL_NAMES,
    NAIVE_MODEL,
    QUANTILE_MODEL,
    REFERENCE_MODEL,
    SEASONAL_MODEL,
    attach_forecasts,
    command,
    evaluation_connection,
    format_count,
    format_euros,
    format_number,
    format_percent,
    format_share,
    markdown_table,
    report_path,
    run_report_main,
    write_markdown,
)

LATE_ID = "FOODS_2_001_CA_1_evaluation"
FULL_ID = "FOODS_1_001_CA_1_evaluation"

# --- Formato español -------------------------------------------------------------------------


def test_attach_forecasts_rejects_a_duplicated_forecast_key_with_merge_error() -> None:
    # Dos previsiones para la misma (ventana, id, fecha): el merge m:1 debe fallar.
    day_two = pd.Timestamp("2020-03-02")
    base = pd.DataFrame({"backtest_window": ["W1"], "id": ["F0"], "date": [day_two]})
    forecasts = pd.DataFrame(
        {
            "backtest_window": ["W1", "W1"],
            "id": ["F0", "F0"],
            "date": [day_two, day_two],
            "forecast": [1.0, 2.0],
        }
    )
    with pytest.raises(pd.errors.MergeError):
        attach_forecasts(base, forecasts, DIRECT_MODEL)


def test_markdown_table_has_header_separator_and_alignment() -> None:
    """Primera columna a la izquierda y el resto a la derecha."""
    table = markdown_table(["Modelo", "WAPE"], [["a", "0,500"], ["bb", "0,250"]])

    assert table.splitlines() == [
        "| Modelo | WAPE |",
        "| :--- | ---: |",
        "| a | 0,500 |",
        "| bb | 0,250 |",
    ]


def test_markdown_table_escapes_pipes() -> None:
    """Un `|` dentro de una celda rompería la tabla: se escapa."""
    assert "a\\|b" in markdown_table(["x"], [["a|b"]])


def test_number_formats_use_spanish_separators() -> None:
    """Métricas con 3 decimales y coma; recuentos con punto de millar; NaN → n/d."""
    assert format_number(0.7481) == "0,748"
    assert format_number(float("nan")) == "n/d"
    assert format_number(None) == "n/d"
    assert format_number(1234.5678) == "1.234,568"
    assert format_number(1234.5678, 1) == "1.234,6"
    assert format_count(85360) == "85.360"
    assert format_count(85369.5) == "85.369,5"
    assert format_count(float("nan")) == "n/d"
    assert format_count(12.0) == "12"


def test_euro_format() -> None:
    assert format_euros(12345.4) == "12.345 €"
    assert format_euros(-1234567.6) == "-1.234.568 €"
    assert format_euros(0) == "0 €"


def test_percent_formats_take_points_or_proportions() -> None:
    """`format_percent` recibe puntos (3,3 → 3,3 %) y `format_share` una proporción
    (0,123 → 12,3 %); el nº de decimales es configurable y NaN → n/d."""
    assert format_percent(3.3) == "3,3 %"
    assert format_percent(-1234.56, 0) == "-1.235 %"
    assert format_percent(54.329, 3) == "54,329 %"
    assert format_percent(float("nan")) == "n/d"
    assert format_share(0.123) == "12,3 %"
    assert format_share(0.54329, 3) == "54,329 %"
    assert format_share(1.0) == "100,0 %"
    assert format_share(float("nan")) == "n/d"


# --- Nombres, rutas y comandos ---------------------------------------------------------------


def test_model_names_come_from_the_model_classes() -> None:
    assert (NAIVE_MODEL, SEASONAL_MODEL, REFERENCE_MODEL) == (
        "naive",
        "seasonal_naive_7",
        "moving_average_28",
    )
    assert (LAG_MODEL, DIRECT_MODEL) == ("lightgbm_lag28", "lightgbm_direct")
    assert (QUANTILE_MODEL, EMPIRICAL_MODEL) == ("lightgbm_quantile", "empirical_quantile")
    assert MODEL_NAMES == (NAIVE_MODEL, SEASONAL_MODEL, REFERENCE_MODEL, LAG_MODEL, DIRECT_MODEL)


def test_commands_and_report_paths() -> None:
    assert command("informe_coste") == "uv run python -m demandcast.evaluation.informe_coste"
    path = report_path("coste")
    assert path.name == "coste.md"
    assert path.parent.name == "resultados"


# --- Escritura y main común ------------------------------------------------------------------


def test_write_markdown_is_utf8_with_lf_and_creates_the_folder(tmp_path: Path) -> None:
    path = tmp_path / "nueva" / "informe.md"
    write_markdown(path, "línea 1\nlínea 2 Σ€\n")
    assert path.read_bytes() == "línea 1\nlínea 2 Σ€\n".encode()


def test_run_report_main_stops_without_inputs_and_points_to_the_runner(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    output = tmp_path / "informe.md"
    calls = []

    code = run_report_main(
        [tmp_path / "no_existe.parquet"], "uv run runner", output, lambda: calls.append(1)
    )

    assert code == 1
    assert "uv run runner" in caplog.text and "no_existe.parquet" in caplog.text
    assert calls == [] and not output.exists()


def test_run_report_main_writes_and_logs_the_extra_text(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    existing = tmp_path / "entrada.parquet"
    existing.write_bytes(b"")
    output = tmp_path / "informe.md"
    caplog.set_level(logging.INFO)

    code = run_report_main(
        [existing], "uv run runner", output, lambda: (write_markdown(output, "x\n"), "12 s")[1]
    )

    assert code == 0
    assert output.read_text(encoding="utf-8") == "x\n"
    assert "Informe escrito en" in caplog.text and "(12 s)" in caplog.text


# --- Unión previsión + real -----------------------------------------------------------------------


def test_attach_forecasts_adds_the_forecast_and_requires_every_actual() -> None:
    base = pd.DataFrame(
        {
            "backtest_window": ["W1", "W1"],
            "id": ["A", "B"],
            "date": pd.to_datetime(["2020-02-01", "2020-02-01"]),
            "sales": [3.0, 4.0],
        }
    )
    forecasts = pd.DataFrame(
        {
            "backtest_window": ["W1", "W1"],
            "id": ["A", "A"],
            "date": pd.to_datetime(["2020-02-01", "2020-02-02"]),  # el 2/feb de A no tiene real
            "forecast": [2.5, 9.0],
        }
    )
    with pytest.raises(ValueError, match="1 reales sin previsión de naive"):
        attach_forecasts(base, forecasts, "naive")
    complete = pd.concat(
        [
            forecasts,
            pd.DataFrame(
                {
                    "backtest_window": ["W1"],
                    "id": ["B"],
                    "date": pd.to_datetime(["2020-02-01"]),
                    "forecast": [1.0],
                }
            ),
        ]
    )
    merged = attach_forecasts(base, complete, "naive")
    assert merged["forecast"].tolist() == [2.5, 1.0]
    assert len(merged) == len(base)


@pytest.fixture(scope="module")
def mini_db(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    """Base mínima y predicciones completas de W1 (una vez: el pipeline tarda unos segundos)."""
    folder = tmp_path_factory.mktemp("mini_informes")
    db_path = write_mini_db(folder)
    return db_path, write_mini_predictions(folder, db_path)


def test_evaluation_connection_builds_the_views_on_the_real_database(
    mini_db: tuple[Path, Path],
) -> None:
    """FOODS_1_001 y HOUSEHOLD_1_001 tienen 28 reales y FOODS_2_001 (lanzada el d_1842) 16; la
    previsión de los 12 días anteriores a su lanzamiento no tiene real y no se evalúa."""
    db_path, predictions_path = mini_db

    with evaluation_connection(
        predictions_path, db_path, ("id", "date", "sales", "cat_id", "sell_price")
    ) as con:
        evaluated = con.sql("SELECT * FROM evaluated").df()
        origins = con.sql("SELECT * FROM window_origins").df()
        predicted = con.sql("SELECT count(*) FROM predictions").fetchall()[0][0]

    assert pd.Timestamp(origins["origin"][0]).date() == MINI_ORIGIN
    assert len(origins) == 4 and origins["backtest_window"].tolist() == ["W1", "W2", "W3", "W4"]
    assert predicted == 2 * 3 * 28  # dos modelos × tres series × 28 días
    assert len(evaluated) == 2 * (28 + 28 + 16)
    assert evaluated[evaluated["id"] == LATE_ID]["date"].min() == pd.Timestamp("2016-02-13")
    assert {"model", "forecast", "sales", "cat_id", "sell_price", "day", "week"} <= set(
        evaluated.columns
    )
    assert set(evaluated["week"]) == {1.0, 2.0, 3.0, 4.0}
    first = evaluated[(evaluated["id"] == FULL_ID) & (evaluated["model"] == REFERENCE_MODEL)]
    assert (
        first.sort_values("date")["week"].tolist() == [1.0] * 7 + [2.0] * 7 + [3.0] * 7 + [4.0] * 7
    )


def test_evaluation_connection_accepts_an_extra_calibration_window(
    mini_db: tuple[Path, Path],
) -> None:
    """W0 (origen 28 días antes que W1) se resuelve contra el calendario y no se evalúa."""
    db_path, predictions_path = mini_db
    windows = (BacktestWindow("W0", "d_1801"), BacktestWindow("W1", "d_1829"))

    with evaluation_connection(predictions_path, db_path, windows=windows) as con:
        origins = con.sql("SELECT * FROM window_origins ORDER BY backtest_window").df()
        windows_evaluated = set(
            con.sql("SELECT backtest_window FROM evaluated").df()["backtest_window"]
        )

    assert origins["origin"].dt.date.tolist() == [date(2016, 1, 3), date(2016, 1, 31)]
    assert windows_evaluated == {"W1"}


def test_evaluation_connection_requires_the_keys_and_is_read_only(
    mini_db: tuple[Path, Path],
) -> None:
    db_path, predictions_path = mini_db
    with pytest.raises(ValueError, match="id y date"):
        with evaluation_connection(predictions_path, db_path, ("sales",)):
            pass
    with evaluation_connection(predictions_path, db_path) as con:
        with pytest.raises(duckdb.Error):
            con.execute("DELETE FROM real.sales_daily")


@pytest.fixture(scope="module")
def incomplete_predictions(mini_db: tuple[Path, Path]) -> Path:
    """Predicciones sin la de `lightgbm_direct` para FOODS_1_001 el 2016-02-01 (tiene real)."""
    db_path, predictions_path = mini_db
    return write_mini_predictions(
        predictions_path.parent, db_path, (DIRECT_MODEL, FULL_ID, date(2016, 2, 1))
    )


def test_a_real_without_forecast_is_an_error_in_the_common_connection(
    mini_db: tuple[Path, Path], incomplete_predictions: Path
) -> None:
    db_path, _ = mini_db
    expected = f"Hay ventas reales sin previsión \\(D6\\): {DIRECT_MODEL} W1: 1 filas"

    with pytest.raises(ValueError, match=expected):
        with evaluation_connection(incomplete_predictions, db_path):
            pass
    # con check=False la unión descarta ese real en silencio (por eso el control está activo)
    with evaluation_connection(incomplete_predictions, db_path, check=False) as con:
        assert len(con.sql("SELECT * FROM evaluated").df()) == 2 * (28 + 28 + 16) - 1


def _write_modelos(tmp_path: Path, predictions: Path, db_path: Path) -> None:
    informe_modelos.write_report(
        tmp_path / "no_hace_falta.parquet", predictions, db_path, tmp_path / "modelos.md"
    )


def _write_coste(tmp_path: Path, predictions: Path, db_path: Path) -> None:
    informe_coste.write_report(predictions, db_path, tmp_path / "coste.md")


def _write_naive(tmp_path: Path, predictions: Path, db_path: Path) -> None:
    analisis_naive_estacional.write_report(predictions, db_path, tmp_path / "naive.md")


def _load_intervalos(tmp_path: Path, predictions: Path, db_path: Path) -> None:
    informe_intervalos.load_inputs(tmp_path / "cuantiles.parquet", predictions, db_path)


def _load_bootstrap(tmp_path: Path, predictions: Path, db_path: Path) -> None:
    informe_bootstrap.load_rows(tmp_path / "cuantiles.parquet", predictions, db_path)


@pytest.mark.parametrize(
    "entry_point",
    [_write_modelos, _write_coste, _write_naive, _load_intervalos, _load_bootstrap],
    ids=["modelos", "coste", "naive_estacional", "intervalos", "bootstrap"],
)
def test_every_report_that_joins_forecasts_with_actuals_applies_d6(
    entry_point, mini_db: tuple[Path, Path], incomplete_predictions: Path, tmp_path: Path
) -> None:
    """La comprobación D6 común corta cada informe antes de generar nada: un real sin previsión
    es un ValueError y no se descarta en silencio."""
    db_path, _ = mini_db

    with pytest.raises(ValueError, match="sin previsión \\(D6\\)"):
        entry_point(tmp_path, incomplete_predictions, db_path)
