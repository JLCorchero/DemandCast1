"""Pruebas del conjunto de datos con features desde el origen (sql/21 + features_origen).

Series sintéticas (día 1 = 2011-01-29, 120 días; el día 40 la tienda entera vende 0, así que
es día de tienda cerrada):
- A: vende n el día n (1, 2, ..., 120), salvo el día 40 (0). Ventanas limpias calculables.
- B: vende 1 cada día, salvo el día 40 (0). Acompaña a A para cerrar la tienda.
- Z: vende 3 los días pares y 0 los impares (y el 40): la mitad de días a cero.
- N: nunca vende (0 todos los días).
- L: lanzada el día 90 (ventas = 100 + n): con origen 80 no existe todavía.

Orígenes de los tests: día 80 (ventanas limpias), día 42 (el día 40 cae dentro de las ventanas
y es el ancla del naive estacional para h = 5) y día 43 (Z, impar, vendió por última vez el 42).
"""

import duckdb
import pandas as pd
import pytest
from test_features import CLOSED_DAY, create_sales_daily, day, make_row

from demandcast.features.cargar_duckdb import DEFAULT_SQL_DIR
from demandcast.features.features_origen import (
    HORIZON_DAYS,
    build_origin_dataset,
    training_origins,
)

N_DAYS = 120
ORIGIN_DAY = 80
CLOSED_WINDOW_ORIGIN_DAY = 42
ODD_ORIGIN_DAY = 43
LATE_LAUNCH_DAY = 90
ORIGIN = pd.Timestamp(day(ORIGIN_DAY))
SALES_FEATURES = [
    "last_sales",
    "mean_7",
    "mean_28",
    "mean_56",
    "std_28",
    "zero_share_28",
    "days_since_last_sale",
    "history_days",
    "same_wday_last",
    "same_wday_mean_4",
]
# Las 8 primeras solo miran el origen; same_wday_* dependen además del día de semana del objetivo.
STATE_FEATURES = SALES_FEATURES[:8]
# Contrato de columnas del conjunto (claves, objetivo, features de ventas, covariables).
EXPECTED_COLUMNS = [
    "origin",
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "date",
    "h",
    "sales",
    "store_closed",
    *SALES_FEATURES[:8],
    "days_since_launch",
    "same_wday_last",
    "same_wday_mean_4",
    "wday",
    "month",
    "day_of_month",
    "week_of_year",
    "snap_ca",
    "event_name_1",
    "event_type_1",
    "is_event",
    "sell_price",
    "price_change_pct",
    "price_rel_max",
]


def sales_of(series_id: str, n: int) -> int:
    """Ventas de cada serie el día n."""
    if n == CLOSED_DAY:
        return 0  # Día de tienda cerrada: nadie vende.
    if series_id == "A":
        return n
    if series_id == "B":
        return 1
    if series_id == "Z":
        return 0 if n % 2 else 3
    if series_id == "N":
        return 0
    if series_id == "L":
        return 100 + n
    raise AssertionError(f"Serie desconocida: {series_id}")


def build_rows(sales_after_day: int | None = None, value: int = 999) -> list[dict]:
    """Filas de sales_daily; con sales_after_day = d, A/B/Z/N venden value tras el día d."""
    rows = []
    for series_id in ("A", "B", "Z", "N"):
        for n in range(1, N_DAYS + 1):
            sales = sales_of(series_id, n)
            if sales_after_day is not None and n > sales_after_day:
                sales = value
            rows.append(make_row(series_id, n, sales))
    for n in range(LATE_LAUNCH_DAY, N_DAYS + 1):
        rows.append(make_row("L", n, sales_of("L", n)))
    return rows


def build_connection(rows: list[dict]) -> duckdb.DuckDBPyConnection:
    """Base en memoria con sales_daily y features_daily (la real, de sql/06)."""
    con = duckdb.connect()
    create_sales_daily(con, rows)
    con.execute((DEFAULT_SQL_DIR / "06_features.sql").read_text(encoding="utf-8"))
    return con


@pytest.fixture(scope="module")
def con() -> duckdb.DuckDBPyConnection:
    connection = build_connection(build_rows())
    yield connection
    connection.close()


@pytest.fixture(scope="module")
def dataset(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """El conjunto con los orígenes de los tests (días 42, 43 y 80), una sola construcción."""
    origins = [pd.Timestamp(day(d)) for d in (CLOSED_WINDOW_ORIGIN_DAY, ODD_ORIGIN_DAY, ORIGIN_DAY)]
    return build_origin_dataset(con, origins)


def at(dataset: pd.DataFrame, series_id: str, origin_day: int, h: int) -> pd.Series:
    """La fila (serie, origen, h)."""
    selected = dataset[
        (dataset["id"] == series_id)
        & (dataset["origin"] == pd.Timestamp(day(origin_day)))
        & (dataset["h"] == h)
    ]
    assert len(selected) == 1, f"Debe haber una fila ({series_id}, {origin_day}, {h})."
    return selected.iloc[0]


# --- Estructura y tipos ----------------------------------------------------------------------


def test_columns_and_rows(dataset: pd.DataFrame) -> None:
    """Columnas exactas del encargo y filas solo donde existe el día objetivo: con origen 80,
    A/B/Z/N tienen 28 filas y L (lanzada el día 90) solo h = 10..28; con origen 42, L aún no
    existe (42 + 28 = 70 < 90): 4 × 28 + 19 = 131 filas del origen 80, 4 × 28 = 112 del 42
    (y del 43: 43 + 28 = 71 < 90)."""
    assert list(dataset.columns) == EXPECTED_COLUMNS
    by_origin = dataset.groupby("origin").size()
    assert by_origin[pd.Timestamp(day(ORIGIN_DAY))] == 131
    assert by_origin[pd.Timestamp(day(CLOSED_WINDOW_ORIGIN_DAY))] == 112
    assert by_origin[pd.Timestamp(day(ODD_ORIGIN_DAY))] == 112

    late = dataset[dataset["id"] == "L"]
    assert sorted(late["h"].unique()) == list(range(10, 29))
    assert late["origin"].unique() == [pd.Timestamp(day(ORIGIN_DAY))]


def test_compact_types(dataset: pd.DataFrame) -> None:
    """float32 en las numéricas, category en las repetidas, fechas datetime64[ns], h int8."""
    assert str(dataset["origin"].dtype) == "datetime64[ns]"
    assert str(dataset["date"].dtype) == "datetime64[ns]"
    assert str(dataset["h"].dtype) == "int8"
    assert str(dataset["days_since_launch"].dtype) == "int32"
    for column in (
        "sales",
        "mean_7",
        "mean_28",
        "mean_56",
        "std_28",
        "zero_share_28",
        "days_since_last_sale",
        "history_days",
        "same_wday_last",
        "same_wday_mean_4",
        "sell_price",
    ):
        assert str(dataset[column].dtype) == "float32", column
    for column in ("item_id", "dept_id", "cat_id", "event_name_1", "event_type_1"):
        assert str(dataset[column].dtype) == "category", column
    assert dataset["is_event"].dtype == bool and dataset["store_closed"].dtype == bool


def test_ids_filter_and_key_uniqueness(con: duckdb.DuckDBPyConnection) -> None:
    """Con ids, solo esas series; las claves (origen, id, h) no se duplican."""
    filtered = build_origin_dataset(con, [ORIGIN], ids=["A", "L"])

    assert set(filtered["id"]) == {"A", "L"}
    assert len(filtered) == 28 + 19
    assert not filtered.duplicated(["origin", "id", "h"]).any()
    assert at(filtered, "A", ORIGIN_DAY, 28)["date"] == pd.Timestamp(day(108))


# --- Cálculos a mano en el origen 80 --------------------------------------------------------


def test_sales_features_of_series_a_at_origin_80(dataset: pd.DataFrame) -> None:
    """Serie A el día 80 (ventas = número de día; ventanas limpias, el día 40 queda fuera):
    last_sales 80 · mean_7 (74..80) = 77 · mean_28 (53..80) = 66,5 · mean_56 (25..80 sin el 40
    cerrado) = 2900/55 ≈ 52,727 · std_28 de 28 enteros consecutivos = sqrt(28·29/12) ·
    zero_share_28 = 0 (ningún cero) · days_since_last_sale = 0 (el origen mismo vende) ·
    history_days = 80. Además el bloque del origen no depende de h: igual en h = 1 y h = 28."""
    row = at(dataset, "A", ORIGIN_DAY, 28)

    assert row["last_sales"] == 80.0
    assert row["mean_7"] == pytest.approx(77.0)
    assert row["mean_28"] == pytest.approx(66.5)
    assert row["mean_56"] == pytest.approx(2900 / 55)
    assert row["std_28"] == pytest.approx((28 * 29 / 12) ** 0.5, rel=1e-6)
    assert row["zero_share_28"] == pytest.approx(0.0)
    assert row["days_since_last_sale"] == 0.0
    assert row["history_days"] == 80.0

    other = at(dataset, "A", ORIGIN_DAY, 1)
    pd.testing.assert_series_equal(
        row[STATE_FEATURES].astype("float64"),
        other[STATE_FEATURES].astype("float64"),
        check_names=False,
    )


def test_zero_share_and_never_sold_series(dataset: pd.DataFrame) -> None:
    """Z alterna 0 (impares) y 3 (pares): zero_share_28 = 14/28 = 0,5 y mean_28 = 1,5.
    N nunca vende: zero_share_28 = 1 y days_since_last_sale NULL (sin última venta)."""
    z = at(dataset, "Z", ORIGIN_DAY, 1)
    n = at(dataset, "N", ORIGIN_DAY, 1)

    assert z["zero_share_28"] == pytest.approx(0.5)
    assert z["mean_28"] == pytest.approx(1.5)
    assert n["zero_share_28"] == pytest.approx(1.0)
    assert n["last_sales"] == 0.0
    assert pd.isna(n["days_since_last_sale"])


def test_same_wday_features_by_hand(dataset: pd.DataFrame) -> None:
    """Serie A, origen 80: el ancla del naive estacional es origin + h − 7·⌈h/7⌉.
    - h = 1: ancla el día 74 → same_wday_last 74; media de {74, 67, 60, 53} = 63,5.
    - h = 7: ancla el día 80 → 80; media de {80, 73, 66, 59} = 69,5.
    - h = 8: ancla otra vez el 74 (⌈8/7⌉ = 2) → 74.
    - h = 28: ancla el 80 → 80. El wday del objetivo (día 81, wday 4) es el del ancla (74)."""
    for h, anchor in ((1, 74), (7, 80), (8, 74), (28, 80)):
        row = at(dataset, "A", ORIGIN_DAY, h)
        assert row["same_wday_last"] == pytest.approx(float(anchor)), h

    assert at(dataset, "A", ORIGIN_DAY, 1)["same_wday_mean_4"] == pytest.approx(63.5)
    assert at(dataset, "A", ORIGIN_DAY, 28)["same_wday_mean_4"] == pytest.approx(69.5)
    assert at(dataset, "A", ORIGIN_DAY, 1)["wday"] == 4


def test_target_and_covariates_of_the_horizon_day(dataset: pd.DataFrame) -> None:
    """El objetivo y las covariables son del día origin + h: A en h = 1 vende 81 el día 81,
    con precio 2,0; days_since_launch del día objetivo (L el día 90: 0, y 18 el día 108)."""
    row = at(dataset, "A", ORIGIN_DAY, 1)
    assert row["date"] == pd.Timestamp(day(81))
    assert row["sales"] == 81.0
    assert row["sell_price"] == pytest.approx(2.0)
    assert not row["is_event"]
    assert row["days_since_launch"] == 80.0

    assert at(dataset, "L", ORIGIN_DAY, 10)["days_since_launch"] == 0.0
    assert at(dataset, "L", ORIGIN_DAY, 28)["days_since_launch"] == 18.0


# --- Tienda cerrada dentro de las ventanas ---------------------------------------------------


def test_closed_days_are_ignored_by_the_means(dataset: pd.DataFrame) -> None:
    """Origen 42: el día 40 (cerrado) cae dentro de las ventanas y es el ancla de h = 5.
    - mean_7 (36..42 sin el 40) = 233/6 ≈ 38,833; mean_28 (15..42 sin el 40) = 758/27 ≈ 28,074.
    - h = 5: el ancla es el día 40 → same_wday_last NULL y la media de las 4 semanas ignora
      ese día: media de {33, 26, 19} = 26 (no 26,75 con el 40 como cero)."""
    row = at(dataset, "A", CLOSED_WINDOW_ORIGIN_DAY, 1)
    assert row["mean_7"] == pytest.approx(233 / 6)
    assert row["mean_28"] == pytest.approx(758 / 27)
    assert row["history_days"] == 42.0

    closed_anchor = at(dataset, "A", CLOSED_WINDOW_ORIGIN_DAY, 5)
    assert pd.isna(closed_anchor["same_wday_last"])
    assert closed_anchor["same_wday_mean_4"] == pytest.approx(26.0)


def test_remaining_features_by_hand_with_a_closed_day_in_the_windows(
    dataset: pd.DataFrame,
) -> None:
    """Origen 42, con el día 40 (cerrado) dentro de todas las ventanas.
    - A mean_56 (ventana parcial: días 1..42 sin el 40): suma 1..42 = 903, menos 40 = 863, con
      41 días abiertos → 863/41 ≈ 21,0488 (con el 40 como cero serían 42 días: 20,5476).
    - A std_28 (días 15..42 sin el 40, 27 valores): suma = 798 − 40 = 758; suma de cuadrados =
      (25585 − 1015) − 1600 = 22970 (25585 = Σ n² de 1..42, 1015 = Σ n² de 1..14); varianza
      muestral = (22970 − 758²/27)/26 = 1689,8519/26 ≈ 64,9943 → std ≈ 8,0619.
    - Z zero_share_28 (días 15..42; impares = ceros, pares = 3): 14 impares y 14 pares, pero el
      40 (par) está cerrado → 27 días observados y 14 ceros: 14/27 ≈ 0,5185 (contar el día
      cerrado como cero daría 15/28 ≈ 0,5357).
    - days_since_last_sale: Z vende el 42 (par) → 0 en el origen 42; en el origen 43 (impar,
      vende 0) la última venta fue el día 42 → 1. A vende el propio origen → 0."""
    a = at(dataset, "A", CLOSED_WINDOW_ORIGIN_DAY, 1)
    z = at(dataset, "Z", CLOSED_WINDOW_ORIGIN_DAY, 1)

    assert a["mean_56"] == pytest.approx(863 / 41, rel=1e-6)
    assert a["std_28"] == pytest.approx(8.061904, rel=1e-6)
    assert a["zero_share_28"] == pytest.approx(0.0)
    assert z["zero_share_28"] == pytest.approx(14 / 27, rel=1e-6)
    assert a["days_since_last_sale"] == 0.0
    assert z["days_since_last_sale"] == 0.0
    assert at(dataset, "Z", ODD_ORIGIN_DAY, 1)["last_sales"] == 0.0
    assert at(dataset, "Z", ODD_ORIGIN_DAY, 1)["days_since_last_sale"] == 1.0


# --- Series lanzadas después del origen -----------------------------------------------------


def test_a_series_launched_after_the_origin_has_null_sales_features(
    dataset: pd.DataFrame,
) -> None:
    """L se lanza el día 90, con origen 80: sin historia → todas las features de ventas NULL
    (también history_days y days_since_last_sale); su objetivo sí existe desde h = 10."""
    row = at(dataset, "L", ORIGIN_DAY, 10)

    for feature in SALES_FEATURES:
        assert pd.isna(row[feature]), feature
    assert row["sales"] == sales_of("L", LATE_LAUNCH_DAY)
    assert not row["store_closed"]


# --- Sin fuga --------------------------------------------------------------------------------


def test_sales_after_the_origin_never_change_the_sales_features(
    dataset: pd.DataFrame,
) -> None:
    """Origen 80 solo: se cambian las ventas de TODAS las series posteriores al día 80 (a 999)
    y el bloque de features de ventas no cambia; el objetivo sí (h = 1 de A pasa a 999).
    Ojo: aquí open_sales (<= MAX(origen)) ya no tiene futuro, así que no basta (ver el test
    multi-origen)."""
    altered_con = build_connection(build_rows(sales_after_day=ORIGIN_DAY))

    altered = build_origin_dataset(altered_con, [ORIGIN])
    before = dataset[dataset["origin"] == pd.Timestamp(day(ORIGIN_DAY))]

    pd.testing.assert_frame_equal(
        altered[SALES_FEATURES].astype("float64").reset_index(drop=True),
        before[SALES_FEATURES].astype("float64").reset_index(drop=True),
    )
    assert at(altered, "A", ORIGIN_DAY, 1)["sales"] == 999.0
    assert at(before, "A", ORIGIN_DAY, 1)["sales"] == 81.0


def test_future_sales_do_not_leak_when_building_several_origins(
    dataset: pd.DataFrame,
) -> None:
    """Orígenes 42 y 80 a la vez (como en el entrenamiento real) sobre una base cuyas ventas
    posteriores al día 42 valen 999: el filtro de fechas de sql/21 solo protege al último origen,
    así que aquí el futuro del origen 42 (días 43..80+) sí existe en la base. Las 10 features de
    ventas de las filas del origen 42 deben coincidir con las de la base original; el objetivo
    sí cambia (h = 1 de A: 43 → 999)."""
    altered_con = build_connection(build_rows(sales_after_day=CLOSED_WINDOW_ORIGIN_DAY))
    early = pd.Timestamp(day(CLOSED_WINDOW_ORIGIN_DAY))

    altered = build_origin_dataset(altered_con, [early, ORIGIN])
    altered_early = altered[altered["origin"] == early]
    before_early = dataset[dataset["origin"] == early]

    assert len(altered_early) == len(before_early) == 112
    pd.testing.assert_frame_equal(
        altered_early[["id", "h", *SALES_FEATURES]]
        .astype({f: "float64" for f in SALES_FEATURES})
        .reset_index(drop=True),
        before_early[["id", "h", *SALES_FEATURES]]
        .astype({f: "float64" for f in SALES_FEATURES})
        .reset_index(drop=True),
    )
    assert at(altered, "A", CLOSED_WINDOW_ORIGIN_DAY, 1)["sales"] == 999.0
    assert at(before_early, "A", CLOSED_WINDOW_ORIGIN_DAY, 1)["sales"] == 43.0


# --- training_origins ------------------------------------------------------------------------


def test_training_origins_never_pass_the_origin() -> None:
    """Con n_origins = 4 y paso 7 desde el 2016-01-31: el más reciente es 2016-01-03
    (= origen − 28) y los anteriores restan 7 días. Ningún o cumple o + 28 > origen."""
    origin = pd.Timestamp("2016-01-31")
    origins = training_origins(origin, n_origins=4, step_days=7)

    assert origins == [
        pd.Timestamp("2016-01-03").date() - pd.Timedelta(days=21),
        pd.Timestamp("2016-01-03").date() - pd.Timedelta(days=14),
        pd.Timestamp("2016-01-03").date() - pd.Timedelta(days=7),
        pd.Timestamp("2016-01-03").date(),
    ]
    assert all((pd.Timestamp(o) + pd.Timedelta(days=HORIZON_DAYS)) <= origin for o in origins)


def test_training_origins_defaults() -> None:
    """Por defecto: 52 orígenes semanales (un año), el último a origen − 28 y el primero
    a origen − 28 − 51·7 días."""
    origin = pd.Timestamp("2016-01-31")
    origins = training_origins(origin)

    assert len(origins) == 52
    assert origins[-1] == (origin - pd.Timedelta(days=28)).date()
    assert origins[0] == (origin - pd.Timedelta(days=28 + 51 * 7)).date()
    gaps = {
        (pd.Timestamp(later) - pd.Timestamp(earlier)).days
        for earlier, later in zip(origins, origins[1:], strict=False)
    }
    assert gaps == {7}


@pytest.mark.parametrize("kwargs", [{"n_origins": 0}, {"step_days": 0}])
def test_training_origins_rejects_non_positive_arguments(kwargs: dict) -> None:
    with pytest.raises(ValueError, match="debe ser positivo"):
        training_origins(pd.Timestamp("2016-01-31"), **kwargs)


# --- Errores de entrada ----------------------------------------------------------------------


def test_empty_origins_are_rejected(con: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="origins está vacío"):
        build_origin_dataset(con, [])


def test_duplicate_origins_are_rejected(con: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="fechas duplicadas"):
        build_origin_dataset(con, [ORIGIN, ORIGIN])


def test_duplicate_or_empty_ids_are_rejected(con: duckdb.DuckDBPyConnection) -> None:
    with pytest.raises(ValueError, match="ids está vacío"):
        build_origin_dataset(con, [ORIGIN], ids=[])
    with pytest.raises(ValueError, match="series duplicadas"):
        build_origin_dataset(con, [ORIGIN], ids=["A", "A"])


def test_missing_features_daily_is_reported() -> None:
    """Sin features_daily, mensaje claro que remite al pipeline de carga."""
    empty = duckdb.connect()

    with pytest.raises(ValueError, match="features_daily"):
        build_origin_dataset(empty, [ORIGIN])
