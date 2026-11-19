"""Descarga los archivos necesarios de M5 y crea el subconjunto de CA_1."""

import argparse
import logging
from pathlib import Path

import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

COMPETITION = "m5-forecasting-accuracy"
TARGET_STORE = "CA_1"
TARGET_CATEGORIES = ("FOODS", "HOUSEHOLD", "HOBBIES")
DEFAULT_RAW_DIR = Path(__file__).resolve().parent / "raw"
SOURCE_FILES = ("sales_train_validation.csv", "sell_prices.csv", "calendar.csv")
SUBSET_FILENAMES = ("ventas_ca1.csv", "precios_ca1.csv", "calendario.csv")


def filter_subset(
    sales: pd.DataFrame,
    prices: pd.DataFrame,
    calendar: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filtra ventas y precios sin modificar los DataFrames recibidos."""
    sales_mask = sales["store_id"].eq(TARGET_STORE) & sales["cat_id"].isin(
        TARGET_CATEGORIES
    )
    filtered_sales = sales.loc[sales_mask].copy()
    prices_mask = prices["store_id"].eq(TARGET_STORE) & prices["item_id"].isin(
        filtered_sales["item_id"]
    )
    filtered_prices = prices.loc[prices_mask].copy()

    # Se devuelve una copia para que las tres salidas sean independientes de las entradas.
    return filtered_sales, filtered_prices, calendar.copy()


def download_files(raw_dir: Path, force: bool = False) -> None:
    """Descarga por separado los tres CSV originales desde la API de Kaggle."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    files_to_download = []
    for filename in SOURCE_FILES:
        if (raw_dir / filename).exists() and not force:
            logging.info("Se omite %s: el archivo original ya existe.", filename)
        else:
            files_to_download.append(filename)

    # La repetición local no necesita credenciales ni conexión si no hay nada que descargar.
    if not files_to_download:
        return

    api = KaggleApi()
    try:
        api.authenticate()
    except Exception as exc:
        raise RuntimeError(
            "No se pudo autenticar en Kaggle. Comprueba que ~/.kaggle/kaggle.json "
            f"existe y es válido. Detalle: {exc}"
        ) from exc

    for filename in files_to_download:
        destination = raw_dir / filename
        logging.info("Descargando %s de la competición %s.", filename, COMPETITION)
        # unzip=True evita descargar el ZIP completo de la competición y borra cada ZIP parcial.
        api.competition_download_file(
            competition=COMPETITION,
            file_name=filename,
            path=str(raw_dir),
            force=force,
            unzip=True,
        )
        logging.info("Archivo original guardado en %s.", destination)


def log_sales_summary(sales: pd.DataFrame) -> None:
    """Registra el tamaño del subconjunto para poder validar la descarga."""
    day_count = sum(column.startswith("d_") for column in sales.columns)
    category_counts = sales["cat_id"].value_counts()

    logging.info("El subconjunto contiene %d series y %d días de ventas.", len(sales), day_count)
    for category in TARGET_CATEGORIES:
        logging.info(
            "Categoría %s: %d series.",
            category,
            int(category_counts.get(category, 0)),
        )


def filter_files(raw_dir: Path) -> None:
    """Lee los originales locales y guarda el subconjunto en formato CSV."""
    missing_files = [filename for filename in SOURCE_FILES if not (raw_dir / filename).is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Faltan los archivos originales: "
            f"{', '.join(missing_files)}. Ejecuta primero el paso de descarga."
        )

    sales_path, prices_path, calendar_path = (raw_dir / name for name in SOURCE_FILES)
    logging.info("Leyendo los archivos originales desde %s.", raw_dir)
    sales, prices, calendar = filter_subset(
        pd.read_csv(sales_path),
        pd.read_csv(prices_path),
        pd.read_csv(calendar_path),
    )

    sales_output, prices_output, calendar_output = (
        raw_dir / name for name in SUBSET_FILENAMES
    )
    sales.to_csv(sales_output, index=False)
    prices.to_csv(prices_output, index=False)
    calendar.to_csv(calendar_output, index=False)

    log_sales_summary(sales)
    logging.info("Precios: %d filas para %d productos.", len(prices), prices["item_id"].nunique())
    logging.info("Calendario completo: %d fechas y todos sus eventos.", len(calendar))
    logging.info(
        "Subconjunto guardado en %s, %s y %s.",
        sales_output,
        prices_output,
        calendar_output,
    )


def parse_args() -> argparse.Namespace:
    """Define los argumentos de la interfaz de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Descarga M5 y genera el subconjunto de CA_1 con las tres categorías."
    )
    parser.add_argument(
        "--paso",
        choices=("todo", "descargar", "filtrar"),
        default="todo",
        help="Paso que se ejecuta; por defecto, descarga y filtra.",
    )
    parser.add_argument(
        "--forzar",
        action="store_true",
        help="Vuelve a descargar los archivos aunque los originales ya existan.",
    )
    return parser.parse_args()


def main() -> int:
    """Ejecuta el paso solicitado y convierte los errores en mensajes legibles."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    try:
        if args.paso in ("todo", "descargar"):
            download_files(DEFAULT_RAW_DIR, force=args.forzar)
        if args.paso in ("todo", "filtrar"):
            filter_files(DEFAULT_RAW_DIR)
    except Exception as exc:
        logging.error("No se pudo completar la preparación de M5: %s", exc)
        return 1

    logging.info("Preparación de M5 completada correctamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
