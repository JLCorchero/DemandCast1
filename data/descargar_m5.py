"""Descarga los archivos necesarios de M5 y crea el subconjunto de CA_1."""

import argparse
import logging
from pathlib import Path

import pandas as pd

COMPETITION = "m5-forecasting-accuracy"
TARGET_STORE = "CA_1"
TARGET_CATEGORIES = ("FOODS", "HOUSEHOLD", "HOBBIES")
DATA_DIR = Path(__file__).resolve().parent
# raw/ guarda los originales de Kaggle tal cual; interim/, los datos derivados.
DEFAULT_RAW_DIR = DATA_DIR / "raw"
DEFAULT_INTERIM_DIR = DATA_DIR / "interim"
# evaluation incluye 28 días más que validation (d_1914..d_1941), con sus ventas reales.
SALES_FILE = "sales_train_evaluation.csv"
PRICES_FILE = "sell_prices.csv"
CALENDAR_FILE = "calendar.csv"
SOURCE_FILES = (SALES_FILE, PRICES_FILE, CALENDAR_FILE)
# El calendario no se filtra: se lee directamente de raw/ en los pasos siguientes.
SUBSET_SALES_FILE = "ventas_ca1.csv"
SUBSET_PRICES_FILE = "precios_ca1.csv"


def filter_subset(
    sales: pd.DataFrame,
    prices: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filtra ventas y precios a CA_1 y las categorías aprobadas, sin modificar las entradas."""
    sales_mask = sales["store_id"].eq(TARGET_STORE) & sales["cat_id"].isin(TARGET_CATEGORIES)
    filtered_sales = sales.loc[sales_mask].copy()
    # Se filtra también por item_id para que ventas y precios cubran los mismos productos.
    prices_mask = prices["store_id"].eq(TARGET_STORE) & prices["item_id"].isin(
        filtered_sales["item_id"]
    )
    filtered_prices = prices.loc[prices_mask].copy()
    return filtered_sales, filtered_prices


def create_kaggle_api():
    """Crea y autentica el cliente de Kaggle.

    La importación va aquí dentro porque kaggle es una dependencia opcional (extra [datos])
    y porque solo hace falta cuando realmente hay algo que descargar.
    """
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    # Si no encuentra credenciales, kaggle llama a exit(1), que lanza SystemExit (no Exception).
    except (Exception, SystemExit) as exc:
        raise RuntimeError(
            "No se pudo autenticar en Kaggle. Inicia sesión con `uv run kaggle auth login` "
            "(OAuth, recomendado) o define un token en KAGGLE_API_TOKEN o "
            f"~/.kaggle/access_token. Detalle: {exc!r}"
        ) from exc
    return api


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

    api = create_kaggle_api()
    for filename in files_to_download:
        logging.info("Descargando %s de la competición %s.", filename, COMPETITION)
        # unzip=True evita descargar el ZIP completo de la competición y borra cada ZIP parcial.
        api.competition_download_file(
            competition=COMPETITION,
            file_name=filename,
            path=str(raw_dir),
            force=force,
            unzip=True,
        )
        logging.info("Archivo original guardado en %s.", raw_dir / filename)


def log_sales_summary(sales: pd.DataFrame) -> None:
    """Registra el tamaño del subconjunto para poder validar la descarga."""
    day_count = sum(column.startswith("d_") for column in sales.columns)
    category_counts = sales["cat_id"].value_counts()

    logging.info("El subconjunto contiene %d series y %d días de ventas.", len(sales), day_count)
    for category in TARGET_CATEGORIES:
        logging.info("Categoría %s: %d series.", category, int(category_counts.get(category, 0)))


def filter_files(raw_dir: Path, interim_dir: Path) -> None:
    """Lee los originales de raw/ y guarda el subconjunto en interim/."""
    missing_files = [filename for filename in SOURCE_FILES if not (raw_dir / filename).is_file()]
    if missing_files:
        raise FileNotFoundError(
            "Faltan los archivos originales: "
            f"{', '.join(missing_files)}. Ejecuta primero el paso de descarga."
        )

    logging.info("Leyendo los archivos originales desde %s.", raw_dir)
    sales, prices = filter_subset(
        pd.read_csv(raw_dir / SALES_FILE),
        pd.read_csv(raw_dir / PRICES_FILE),
    )

    interim_dir.mkdir(parents=True, exist_ok=True)
    sales_output = interim_dir / SUBSET_SALES_FILE
    prices_output = interim_dir / SUBSET_PRICES_FILE
    sales.to_csv(sales_output, index=False)
    prices.to_csv(prices_output, index=False)

    log_sales_summary(sales)
    logging.info("Precios: %d filas para %d productos.", len(prices), prices["item_id"].nunique())
    logging.info("Subconjunto guardado en %s y %s.", sales_output, prices_output)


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
    """Ejecuta el paso solicitado y registra los errores con su traza completa."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()

    try:
        if args.paso in ("todo", "descargar"):
            download_files(DEFAULT_RAW_DIR, force=args.forzar)
        if args.paso in ("todo", "filtrar"):
            filter_files(DEFAULT_RAW_DIR, DEFAULT_INTERIM_DIR)
    except Exception:
        # logging.exception añade la traza: se ve qué falló y dónde, no solo el mensaje.
        logging.exception("No se pudo completar la preparación de M5.")
        return 1

    logging.info("Preparación de M5 completada correctamente.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
