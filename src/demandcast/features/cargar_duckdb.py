"""Carga el subconjunto de M5 en DuckDB ejecutando en orden las consultas de sql/.

Uso: uv run python -m demandcast.features.cargar_duckdb
"""

import logging
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SQL_DIR = PROJECT_ROOT / "sql"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "demandcast.duckdb"
# Solo las consultas de construcción de tablas; las de análisis se numeran a partir de 10.
PIPELINE_QUERIES = (
    "01_cargar_tablas.sql",
    "02_ventas_largo.sql",
    "03_ventas_diarias.sql",
    "04_ventas_eda.sql",
    "05_dias_futuros.sql",
    "05_features.sql",
)
# Último día que se mira al explorar (d_1829). Los 112 días siguientes son las 4 ventanas
# de backtesting de 28 días (decisión aprobada el 2026-11-20).
EDA_CUTOFF = date(2016, 1, 31)


@dataclass(frozen=True)
class SourcePaths:
    """Rutas de los CSV de entrada."""

    sales: Path
    prices: Path
    calendar: Path

    @classmethod
    def default(cls) -> "SourcePaths":
        data_dir = PROJECT_ROOT / "data"
        return cls(
            sales=data_dir / "interim" / "ventas_ca1.csv",
            prices=data_dir / "interim" / "precios_ca1.csv",
            calendar=data_dir / "raw" / "calendar.csv",
        )

    def check_exist(self) -> None:
        missing = [
            str(path) for path in (self.sales, self.prices, self.calendar) if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"Faltan los CSV de entrada: {', '.join(missing)}. "
                "Ejecuta primero data/descargar_m5.py."
            )


def run_pipeline(
    con: duckdb.DuckDBPyConnection,
    sources: SourcePaths,
    sql_dir: Path = DEFAULT_SQL_DIR,
    eda_cutoff: date = EDA_CUTOFF,
) -> None:
    """Ejecuta las consultas del pipeline sobre una conexión abierta.

    Recibe la conexión desde fuera para que los tests usen una base en memoria y el
    script, el archivo persistente. Todas las consultas usan CREATE OR REPLACE, así que
    repetir la carga deja el mismo resultado (idempotente).
    """
    sources.check_exist()
    # Las rutas se pasan como variables de DuckDB: el SQL queda igual para datos reales y de test.
    con.execute("SET VARIABLE sales_path = ?", [str(sources.sales)])
    con.execute("SET VARIABLE prices_path = ?", [str(sources.prices)])
    con.execute("SET VARIABLE calendar_path = ?", [str(sources.calendar)])
    con.execute("SET VARIABLE eda_cutoff = ?::DATE", [eda_cutoff])

    for filename in PIPELINE_QUERIES:
        logging.info("Ejecutando %s.", filename)
        con.execute((sql_dir / filename).read_text(encoding="utf-8"))


def log_summary(con: duckdb.DuckDBPyConnection) -> None:
    """Registra el tamaño de cada tabla y cuántas filas eliminó el recorte."""
    # En DuckDB 2.0 las relaciones ya no tienen fetchone(): se usa fetchall() y la única fila.
    [(long_rows,)] = con.sql("SELECT COUNT(*) FROM sales_long").fetchall()
    [(daily_rows, series, first_date, last_date)] = con.sql(
        "SELECT COUNT(*), COUNT(DISTINCT id), MIN(date), MAX(date) FROM sales_daily"
    ).fetchall()
    trimmed = long_rows - daily_rows

    logging.info("sales_long: %d filas.", long_rows)
    logging.info(
        "sales_daily: %d filas, %d series, de %s a %s.", daily_rows, series, first_date, last_date
    )
    logging.info(
        "Recorte previo al lanzamiento: %d filas eliminadas (%.1f %%).",
        trimmed,
        100 * trimmed / long_rows,
    )
    [(eda_rows, eda_last_date, closed_days)] = con.sql(
        "SELECT COUNT(*), MAX(date), COUNT(DISTINCT date) FILTER (WHERE store_closed) "
        "FROM sales_eda"
    ).fetchall()
    logging.info(
        "sales_eda: %d filas hasta %s, %d días de tienda cerrada.",
        eda_rows,
        eda_last_date,
        closed_days,
    )


def main() -> int:
    """Construye data/demandcast.duckdb desde los CSV del subconjunto."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        with duckdb.connect(str(DEFAULT_DB_PATH)) as con:
            run_pipeline(con, SourcePaths.default())
            log_summary(con)
    except Exception:
        logging.exception("No se pudo cargar M5 en DuckDB.")
        return 1

    logging.info("Base de datos guardada en %s.", DEFAULT_DB_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
