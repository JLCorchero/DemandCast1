"""Escritura de parquet con DuckDB (D5, sin pyarrow): único sitio que escapa la ruta."""

from pathlib import Path

import duckdb
import pandas as pd


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Escribe `frame` en `path` (la carpeta debe existir)."""
    target = path.as_posix().replace("'", "''")
    with duckdb.connect() as con:
        con.register("frame", frame)
        con.execute(f"COPY frame TO '{target}' (FORMAT parquet)")
