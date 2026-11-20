"""Pruebas del informe de baselines con un metrics.parquet sintético (no la base real).

Cada cifra esperada está calculada a mano en el docstring del test.
"""

from datetime import date
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from demandcast.evaluation.ejecutar_backtesting import MEAN_WINDOW, summarize
from demandcast.evaluation.informe_baselines import (
    build_report,
    format_count,
    format_metric,
    load_model_means,
    main,
    markdown_table,
    register_metrics,
    write_report,
)

COLUMNS = ["model", "backtest_window", "scope", "group", "n_obs", "wape", "mae", "rmse"]
GENERATED_ON = date(2026, 11, 20)
SYNTHETIC_MODELS = ("a", "b")  # Los modelos sintéticos no son baselines reales.


def synthetic_metrics() -> pd.DataFrame:
    """Resultados de 2 modelos en 2 ventanas (formato largo del runner).

    Global (WAPE W1, W2): `a` 0,4 y 0,6 → media 0,5 · `b` 0,2 y 0,3 → media 0,25. Sin fallback,
    `a` pierde 10 observaciones en W1 y ninguna en W2. Por categoría, `Y` solo aparece en W2 y
    la clase `sin_clase` solo en W1.
    """
    rows = [
        # model, window, scope, group, n_obs, wape, mae, rmse
        ("a", "W1", "global", "all", 100, 0.4, 1.0, 2.0),
        ("a", "W2", "global", "all", 110, 0.6, 3.0, 4.0),
        ("b", "W1", "global", "all", 100, 0.2, 0.5, 1.0),
        ("b", "W2", "global", "all", 110, 0.3, 1.5, 2.0),
        ("a", "W1", "global_without_fallback", "all", 90, 0.5, 1.0, 2.0),
        ("a", "W2", "global_without_fallback", "all", 110, 0.7, 3.0, 4.0),
        ("b", "W1", "global_without_fallback", "all", 100, 0.25, 0.5, 1.0),
        ("b", "W2", "global_without_fallback", "all", 110, 0.35, 1.5, 2.0),
        # Categoría X en las dos ventanas; Y solo en W2.
        ("a", "W1", "cat_id", "X", 60, 0.1, 1.0, 1.0),
        ("a", "W2", "cat_id", "X", 80, 0.3, 1.0, 1.0),
        ("b", "W1", "cat_id", "X", 60, 0.4, 1.0, 1.0),
        ("b", "W2", "cat_id", "X", 80, 0.6, 1.0, 1.0),
        ("a", "W2", "cat_id", "Y", 30, 0.8, 1.0, 1.0),
        ("b", "W2", "cat_id", "Y", 30, 0.5, 1.0, 1.0),
        ("a", "W1", "dept_id", "X_1", 100, 0.4, 1.0, 1.0),
        ("b", "W1", "dept_id", "X_1", 100, 0.2, 1.0, 1.0),
        # La clase sin_clase solo tiene datos en W1.
        ("a", "W1", "demand_class", "sin_clase", 16, 1.0, 1.0, 1.0),
        ("b", "W1", "demand_class", "sin_clase", 16, 0.5, 1.0, 1.0),
        ("a", "W1", "demand_class", "smooth", 84, 0.2, 1.0, 1.0),
        ("b", "W1", "demand_class", "smooth", 84, 0.1, 1.0, 1.0),
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def write_metrics(metrics: pd.DataFrame, path: Path) -> Path:
    """Escribe el DataFrame como parquet con DuckDB, igual que el runner (D5)."""
    with duckdb.connect() as con:
        con.register("metrics_frame", metrics)
        target = path.as_posix().replace("'", "''")
        con.execute(f"COPY metrics_frame TO '{target}' (FORMAT parquet)")
    return path


@pytest.fixture
def report(tmp_path: Path) -> str:
    """El informe generado sobre los resultados sintéticos."""
    path = write_metrics(synthetic_metrics(), tmp_path / "metrics.parquet")
    with duckdb.connect() as con:
        register_metrics(con, path, SYNTHETIC_MODELS)
        return build_report(con, GENERATED_ON)


def section(report: str, title: str) -> str:
    """Texto de una sección `## título` hasta la siguiente."""
    after = report.split(f"## {title}\n", 1)[1]
    return after.split("\n## ", 1)[0]


# --- Formateador -----------------------------------------------------------------------------


def test_markdown_table_has_header_separator_and_alignment() -> None:
    """Primera columna a la izquierda (`:---`) y el resto a la derecha (`---:`)."""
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
    assert format_metric(0.7481) == "0,748"
    assert format_metric(float("nan")) == "n/d"
    assert format_count(85360) == "85.360"
    assert format_count(85369.5) == "85.369,5"
    assert format_count(float("nan")) == "n/d"


# --- Tabla principal -------------------------------------------------------------------------


def test_main_table_mean_of_windows_and_order(report: str) -> None:
    """A mano: `a` WAPE (0,4 + 0,6)/2 = 0,5 · MAE (1 + 3)/2 = 2 · RMSE (2 + 4)/2 = 3;
    `b` WAPE (0,2 + 0,3)/2 = 0,25 · MAE (0,5 + 1,5)/2 = 1 · RMSE (1 + 2)/2 = 1,5.
    Se ordena por la media de WAPE: `b` (0,25) por encima de `a` (0,5)."""
    table = section(report, "Todas las series")

    assert "| Modelo | WAPE W1 | WAPE W2 | Media WAPE | Media MAE | Media RMSE |" in table
    assert "| b | 0,200 | 0,300 | 0,250 | 1,000 | 1,500 |" in table
    assert "| a | 0,400 | 0,600 | 0,500 | 2,000 | 3,000 |" in table
    assert table.index("| b |") < table.index("| a |")


def test_means_match_the_runner_summary() -> None:
    """Las medias del informe son las mismas que `summarize()` del runner (D4)."""
    metrics = synthetic_metrics()
    summary = summarize(metrics)

    with duckdb.connect() as con:
        con.register("metrics", metrics)
        for scope in ("global", "global_without_fallback"):
            means = load_model_means(con, scope).set_index("model")
            expected = summary[
                (summary["scope"] == scope) & (summary["backtest_window"] == MEAN_WINDOW)
            ].set_index("model")
            for name in ("wape", "mae", "rmse"):
                assert means[name].to_dict() == pytest.approx(expected[name].to_dict())


def test_without_fallback_table_and_excluded_observations(report: str) -> None:
    """Sin fallback, `a` tiene WAPE 0,5 y 0,7 → media 0,6, y `b` 0,25 y 0,35 → media 0,3.
    Excluidas = n_obs global − n_obs sin fallback: `a` 100 − 90 = 10 en W1 y 110 − 110 = 0
    en W2; `b` 0 en las dos."""
    table = section(report, "Sin las series con fallback (D2)")

    assert "| b | 0,250 | 0,350 | 0,300 |" in table
    assert "| a | 0,500 | 0,700 | 0,600 |" in table
    assert "- `a`: W1 10, W2 0" in table
    assert "- `b`: W1 0, W2 0" in table


# --- Tablas por grupo ------------------------------------------------------------------------


def test_group_table_means_only_over_windows_where_the_group_appears(report: str) -> None:
    """Columnas de modelo en orden de mejor a peor global (`b`, `a`).
    - X (W1 y W2): `b` (0,4 + 0,6)/2 = 0,5 · `a` (0,1 + 0,3)/2 = 0,2 · 2 ventanas ·
      n_obs medio (60 + 80)/2 = 70.
    - Y (solo W2): `b` 0,5 y `a` 0,8, sin dividir entre 2 · 1 ventana · n_obs 30."""
    table = section(report, "Por categoría (`cat_id`)")

    assert "| Categoría | WAPE b | WAPE a | Ventanas | n_obs medio |" in table
    assert "| X | 0,500 | 0,200 | 2 | 70 |" in table
    assert "| Y | 0,500 | 0,800 | 1 | 30 |" in table


def test_demand_class_table_shows_the_unclassified_row(report: str) -> None:
    """`sin_clase` aparece con sus 16 observaciones y 1 sola ventana; el resto de filas
    se ordenan alfabéticamente."""
    table = section(report, "Por clase de demanda ADI/CV² (`demand_class`)")

    assert "| sin_clase | 0,500 | 1,000 | 1 | 16 |" in table
    assert "| smooth | 0,100 | 0,200 | 1 | 84 |" in table
    assert table.index("| sin_clase |") < table.index("| smooth |")


def test_department_table_is_present(report: str) -> None:
    assert "| X_1 | 0,200 | 0,400 | 1 | 100 |" in section(report, "Por departamento (`dept_id`)")


# --- Cabecera, determinismo y errores --------------------------------------------------------


def test_header_has_date_command_and_definitions(report: str) -> None:
    assert "- Fecha de generación: 2026-11-20" in report
    assert "uv run python -m demandcast.evaluation.informe_baselines" in report
    assert "**WAPE** = Σ|real − previsión| / Σ real" in report
    assert "media aritmética de las 2 WAPE por ventana" in report


def test_two_runs_give_the_same_file_except_the_date(tmp_path: Path) -> None:
    """Determinismo: mismos resultados → mismo archivo; solo cambia la línea de la fecha."""
    metrics_path = write_metrics(synthetic_metrics(), tmp_path / "metrics.parquet")
    first, second, other_day = (tmp_path / f"{name}.md" for name in ("1", "2", "3"))

    write_report(metrics_path, first, GENERATED_ON, SYNTHETIC_MODELS)
    write_report(metrics_path, second, GENERATED_ON, SYNTHETIC_MODELS)
    write_report(metrics_path, other_day, date(2027, 1, 1), SYNTHETIC_MODELS)

    assert first.read_bytes() == second.read_bytes()
    different = [
        (a, b)
        for a, b in zip(
            first.read_text(encoding="utf-8").splitlines(),
            other_day.read_text(encoding="utf-8").splitlines(),
            strict=True,
        )
        if a != b
    ]
    assert different == [("- Fecha de generación: 2026-11-20", "- Fecha de generación: 2027-01-01")]


def test_main_writes_the_report(tmp_path: Path) -> None:
    metrics_path = write_metrics(synthetic_metrics(), tmp_path / "metrics.parquet")
    output_path = tmp_path / "resultados" / "baselines.md"

    assert main(metrics_path, output_path, SYNTHETIC_MODELS) == 0
    assert output_path.read_text(encoding="utf-8").startswith("# Resultados de los baselines")


def test_missing_parquet_returns_exit_code_1(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Sin metrics.parquet: código 1, mensaje que remite al runner y ningún archivo escrito."""
    output_path = tmp_path / "baselines.md"

    code = main(tmp_path / "no_existe.parquet", output_path)

    assert code == 1
    assert "ejecutar_backtesting" in caplog.text
    assert not output_path.exists()


def test_report_ignores_models_that_are_not_baselines(tmp_path: Path) -> None:
    """Un parquet con un modelo extra (p. ej. LightGBM) produce el mismo informe."""
    baselines = synthetic_metrics().assign(
        model=lambda frame: frame["model"].map({"a": "naive", "b": "moving_average_28"})
    )
    extra = baselines[baselines["model"] == "naive"].assign(model="lightgbm_direct", wape=0.01)
    only = write_metrics(baselines, tmp_path / "solo.parquet")
    both = write_metrics(pd.concat([baselines, extra]), tmp_path / "ambos.parquet")
    report_only, report_both = tmp_path / "solo.md", tmp_path / "ambos.md"

    write_report(only, report_only, GENERATED_ON)
    write_report(both, report_both, GENERATED_ON)

    assert report_only.read_bytes() == report_both.read_bytes()
    assert "lightgbm_direct" not in report_both.read_text(encoding="utf-8")
