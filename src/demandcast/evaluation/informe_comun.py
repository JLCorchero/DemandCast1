"""Utilidades comunes de los informes de `docs/resultados/` (tarea 4.5).

Reúne lo que antes se repetía en cada generador de informes:
- formato español (coma decimal, punto de millar, %, €, recuentos) y `markdown_table`;
- rutas por defecto de los parquet y de los `.md`, y los comandos que se citan en las cabeceras;
- los nombres de modelo, definidos una sola vez a partir de los `.name` de las clases;
- la unión previsión + real: `evaluation_connection` (conexión a la base en SOLO LECTURA con las
  vistas `predictions`, `actuals`, `window_origins` y `evaluated`) y la comprobación D6;
- el `main()` común (`run_report_main`) y la escritura del `.md` en UTF-8 con saltos LF.
"""

import logging
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, HORIZON_DAYS, resolve_window_dates
from demandcast.evaluation.ejecutar_backtesting import DEFAULT_OUT_DIR
from demandcast.evaluation.ejecutar_cuantiles import QUANTILE_PREDICTIONS_FILE
from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, PROJECT_ROOT
from demandcast.models.baselines import MovingAverage28, Naive, SeasonalNaive7
from demandcast.models.lightgbm_direct import LightGBMDirectForecaster
from demandcast.models.lightgbm_model import LightGBMForecaster
from demandcast.models.quantile_models import EmpiricalQuantileBaseline, LightGBMQuantileForecaster

# --- Nombres de modelo (una sola definición, desde los `.name` de las clases) --------------------

NAIVE_MODEL = Naive.name
SEASONAL_MODEL = SeasonalNaive7.name
REFERENCE_MODEL = MovingAverage28.name  # la referencia de las comparaciones (media móvil 28)
LAG_MODEL = LightGBMForecaster.name
DIRECT_MODEL = LightGBMDirectForecaster.name
QUANTILE_MODEL = LightGBMQuantileForecaster.name
EMPIRICAL_MODEL = EmpiricalQuantileBaseline.name
MODEL_NAMES = (NAIVE_MODEL, SEASONAL_MODEL, REFERENCE_MODEL, LAG_MODEL, DIRECT_MODEL)

# --- Rutas y comandos ------------------------------------------------------------------------

RESULTS_DIR = PROJECT_ROOT / "docs" / "resultados"
METRICS_PATH = DEFAULT_OUT_DIR / "metrics.parquet"
PREDICTIONS_PATH = DEFAULT_OUT_DIR / "predictions.parquet"
QUANTILE_PATH = DEFAULT_OUT_DIR / QUANTILE_PREDICTIONS_FILE


def command(module: str) -> str:
    """Comando que se cita en las cabeceras para ejecutar un módulo de `demandcast.evaluation`."""
    return f"uv run python -m demandcast.evaluation.{module}"


BACKTESTING_RUNNER = command("ejecutar_backtesting")
QUANTILE_RUNNER = command("ejecutar_cuantiles")


def report_path(name: str) -> Path:
    """Ruta de un informe en `docs/resultados/`."""
    return RESULTS_DIR / f"{name}.md"


# --- Formato español ---------------------------------------------------------------------------


def format_number(value: float | None, decimals: int = 3) -> str:
    """Número con coma decimal y punto de millar ("n/d" si no está definido)."""
    if pd.isna(value):
        return "n/d"
    return f"{value:,.{decimals}f}".translate(str.maketrans(",.", ".,"))


def format_count(value: float | None) -> str:
    """Recuento: entero con puntos de millar; con un decimal si no es exacto."""
    if pd.isna(value):
        return "n/d"
    if float(value).is_integer():
        return format_number(int(value), 0)
    return format_number(value, 1)


def format_euros(value: float) -> str:
    """Euros con 0 decimales y punto de millar: 12.345 €."""
    return f"{format_number(value, 0)} €"


def format_percent(value: float | None, decimals: int = 1) -> str:
    """Porcentaje de un valor YA en puntos porcentuales (3,3 → "3,3 %")."""
    if pd.isna(value):
        return "n/d"
    return f"{format_number(value, decimals)} %"


def format_share(fraction: float | None, decimals: int = 1) -> str:
    """Porcentaje de una proporción (0,123 → "12,3 %")."""
    return format_percent(None if pd.isna(fraction) else fraction * 100, decimals)


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    """Tabla Markdown mínima: la primera columna alineada a la izquierda y el resto a la derecha."""

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(str(cell).replace("|", "\\|") for cell in cells) + " |"

    separator = [":---"] + ["---:"] * (len(headers) - 1)
    return "\n".join([line(headers), line(separator), *(line(row) for row in rows)])


# --- Unión previsión + real --------------------------------------------------------------------

EVALUATED_QUERY = """
SELECT p.model, p.backtest_window, p.id, p.date, p.forecast, a.* EXCLUDE (id, date),
       date_diff('day', o.origin, p.date) AS day,
       ceil(date_diff('day', o.origin, p.date) / 7.0) AS week
FROM predictions AS p
JOIN window_origins AS o ON p.backtest_window = o.backtest_window
JOIN actuals AS a ON p.id = a.id AND p.date = a.date
WHERE p.date > o.origin AND p.date <= o.origin + INTERVAL 28 DAYS
"""
MISSING_FORECASTS_QUERY = f"""
SELECT m.model, m.backtest_window, count(*) AS missing
FROM (SELECT DISTINCT model, backtest_window FROM predictions) AS m
JOIN window_origins AS o ON m.backtest_window = o.backtest_window
JOIN actuals AS a ON a.date > o.origin AND a.date <= o.origin + INTERVAL {HORIZON_DAYS} DAYS
LEFT JOIN predictions AS p
  ON p.model = m.model AND p.backtest_window = m.backtest_window
 AND p.id = a.id AND p.date = a.date
WHERE p.id IS NULL
GROUP BY ALL
ORDER BY ALL
"""
DEFAULT_ACTUAL_COLUMNS = ("id", "date", "sales", "cat_id", "dept_id")


def register_predictions(con: duckdb.DuckDBPyConnection, predictions_path: Path) -> None:
    """Crea la vista `predictions` sobre el parquet de predicciones."""
    target = predictions_path.as_posix().replace("'", "''")
    con.execute(f"CREATE OR REPLACE VIEW predictions AS SELECT * FROM read_parquet('{target}')")


def check_forecasts_cover_actuals(con: duckdb.DuckDBPyConnection) -> None:
    """D6 estricto: todo real de la ventana debe tener previsión, por modelo y ventana."""
    missing = con.sql(MISSING_FORECASTS_QUERY).fetchall()
    if missing:
        detail = "; ".join(f"{model} {window}: {count} filas" for model, window, count in missing)
        raise ValueError(f"Hay ventas reales sin previsión (D6): {detail}.")


def create_evaluated_view(con: duckdb.DuckDBPyConnection) -> None:
    """Vista `evaluated`: predicciones con real observado (D6); los demás días no entran."""
    con.execute(f"CREATE OR REPLACE VIEW evaluated AS {EVALUATED_QUERY}")


def window_origins(con: duckdb.DuckDBPyConnection, windows: Sequence) -> pd.DataFrame:
    """Origen de cada ventana resuelto contra el calendario: [backtest_window, origin]."""
    return pd.DataFrame(
        [
            {"backtest_window": window.name, "origin": resolve_window_dates(con, window).origin}
            for window in windows
        ]
    )


@contextmanager
def evaluation_connection(
    predictions_path: Path,
    db_path: Path = DEFAULT_DB_PATH,
    actual_columns: Sequence[str] = DEFAULT_ACTUAL_COLUMNS,
    windows: Sequence = BACKTEST_WINDOWS,
    *,
    single_thread: bool = False,
    with_eda: bool = False,
    check: bool = True,
) -> Iterator[duckdb.DuckDBPyConnection]:
    """Conexión en memoria con la base real en SOLO LECTURA (catálogo `real`) y las vistas:

    - `predictions`: el parquet de predicciones;
    - `actuals`: `sales_daily` con las columnas `actual_columns` (`id` y `date` incluidas);
    - `window_origins`: [backtest_window, origin] de `windows` (`resolve_window_dates`);
    - `evaluated`: predicciones con real observado (días del horizonte), con las columnas de
      `actuals` más `day` y `week` (⌈(día − origen)/7⌉).

    Con `check` (por defecto) falla con ValueError si algún real de la ventana no tiene
    previsión (D6, `check_forecasts_cover_actuals`): el INNER JOIN de `evaluated` lo descartaría
    en silencio. `single_thread` fija el orden de reducción de las sumas; `with_eda` añade la vista
    `sales_eda`.
    """
    if "id" not in actual_columns or "date" not in actual_columns:
        raise ValueError("actual_columns debe incluir id y date.")
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        if single_thread:
            con.execute("SET threads = 1")
        register_predictions(con, predictions_path)
        target = db_path.as_posix().replace("'", "''")
        con.execute(f"ATTACH '{target}' AS real (READ_ONLY)")
        columns = ", ".join(actual_columns)
        con.execute(f"CREATE OR REPLACE VIEW actuals AS SELECT {columns} FROM real.sales_daily")
        con.execute("USE real")
        origins = window_origins(con, windows)
        con.execute("USE memory")
        con.register("window_origins", origins)
        if with_eda:
            con.execute("CREATE OR REPLACE TEMP VIEW sales_eda AS SELECT * FROM real.sales_eda")
        if check:
            check_forecasts_cover_actuals(con)
        create_evaluated_view(con)
        yield con


def attach_forecasts(base: pd.DataFrame, forecasts: pd.DataFrame, model: str) -> pd.DataFrame:
    """Une las previsiones de `model` a las filas evaluadas `base`; todo real debe tener (D6).

    `forecasts`: [backtest_window, id, date, forecast]; devuelve `base` con `forecast`.
    """
    merged = base.merge(forecasts, on=["backtest_window", "id", "date"], how="left", validate="m:1")
    if merged["forecast"].isna().any():
        raise ValueError(
            f"{int(merged['forecast'].isna().sum())} reales sin previsión de {model} (D6)."
        )
    return merged


# --- Escritura y main común ----------------------------------------------------------------------


def write_markdown(path: Path, text: str) -> None:
    """Escribe el informe en UTF-8 con saltos de línea LF en cualquier sistema."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")


def run_report_main(
    required: Sequence[Path],
    runner_command: str,
    output_path: Path,
    write: Callable[[], str | None],
) -> int:
    """`main()` común: comprueba las entradas, genera el informe y registra el resultado.

    Si falta alguna entrada, loguea el comando del runner y devuelve 1 sin escribir nada. `write`
    genera el `.md` y puede devolver un texto extra (p. ej. tiempos) para el log final.
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        logging.error(
            "Faltan resultados (%s). Ejecuta antes %s.", ", ".join(missing), runner_command
        )
        return 1
    extra = write()
    logging.info("Informe escrito en %s%s.", output_path, f" ({extra})" if extra else "")
    return 0
