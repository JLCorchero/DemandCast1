"""Ejecuta las consultas de análisis de sql/ (numeradas del 10 al 19) sobre la tabla sales_eda.

Uso: uv run python -m demandcast.features.consultas_analisis
"""

import logging
from pathlib import Path

import duckdb
import pandas as pd

from demandcast.features.cargar_duckdb import DEFAULT_DB_PATH, DEFAULT_SQL_DIR

# Las consultas de construcción de tablas van del 01 al 09; las de análisis, del 10 al 19.
# Del 20 en adelante son auxiliares del backtesting (p. ej. 20_clase_por_serie) y no
# se ejecutan aquí.
ANALYSIS_PATTERN = "1[0-9]_*.sql"


def list_analysis_queries(sql_dir: Path = DEFAULT_SQL_DIR) -> list[Path]:
    """Devuelve las consultas de análisis ordenadas por número."""
    return sorted(sql_dir.glob(ANALYSIS_PATTERN))


def run_analysis_query(con: duckdb.DuckDBPyConnection, query_path: Path) -> pd.DataFrame:
    """Ejecuta una consulta de análisis y devuelve su resultado como DataFrame."""
    return con.sql(query_path.read_text(encoding="utf-8")).df()


def main() -> int:
    """Imprime el resultado de las 10 consultas sobre la base real (solo lectura)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if not DEFAULT_DB_PATH.is_file():
        logging.error(
            "No existe %s. Ejecuta antes python -m demandcast.features.cargar_duckdb.",
            DEFAULT_DB_PATH,
        )
        return 1

    with duckdb.connect(str(DEFAULT_DB_PATH), read_only=True) as con:
        with pd.option_context("display.width", 160, "display.max_columns", None):
            for query_path in list_analysis_queries():
                print(f"\n=== {query_path.name} ===")
                print(run_analysis_query(con, query_path).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
