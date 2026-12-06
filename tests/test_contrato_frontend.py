"""Contrato backend ↔ JSON ↔ frontend (T1b, bloque 7.1b).

Comprueba, sin dependencias nuevas, que el dashboard y la API hablan el mismo lenguaje:

- CA1: los campos de cada modelo de `api/esquemas.py` coinciden con la interfaz homónima de
  `frontend/src/types/api.ts` (nombre y anulabilidad `| null` ↔ `| None`).
- CA3: `DEFAULT_CATEGORIES` de `OverviewView.tsx` coincide con los supuestos de `coste.py` y los
  `tau` del resumen.
- Fixture `frontend/src/lib/policyCost.fixture.json`: sus sumas y su coste medio C3 salen de
  `coste.daily_cost` (lo consume también `contrato.test.ts` en node).

La lectura de TypeScript es deliberadamente simple: solo nombres de campo, anulabilidad y las
constantes de `DEFAULT_CATEGORIES`. Las firmas de índice (`phi_${string}`) no son campos con nombre
y se excluyen de forma explícita (`_campos_ts`). Los negativos mutan una copia en `tmp_path` o un
diccionario en memoria, nunca los archivos reales.
"""

import json
import re
import typing
from pathlib import Path
from types import UnionType

import pandas as pd
import pytest

pytest.importorskip("fastapi")

from pydantic import BaseModel  # noqa: E402

from demandcast.api import esquemas  # noqa: E402
from demandcast.evaluation.coste import OVERSTOCK_RATE, STOCKOUT_MARGIN, daily_cost  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
API_TS = RAIZ / "frontend/src/types/api.ts"
OVERVIEW_TSX = RAIZ / "frontend/src/views/OverviewView.tsx"
RESUMEN = RAIZ / "docs/resultados/resumen_backtesting.json"
FIXTURE = RAIZ / "frontend/src/lib/policyCost.fixture.json"

# Modelos de esquemas.py que NO son respuestas y, por tanto, no tienen interfaz en `types/api.ts`.
# Todo modelo de respuesta nuevo entra solo en la comparación (CA1): si falta su interfaz, falla.
MODELOS_EXCLUIDOS = {"ErrorResponse", "ForecastRequest"}

MODELOS_COMPARADOS = {
    nombre
    for nombre, clase in vars(esquemas).items()
    if isinstance(clase, type)
    and issubclass(clase, BaseModel)
    and clase.__module__ == esquemas.__name__
    and nombre not in MODELOS_EXCLUIDOS
}

# Tolerancia del coste en euros frente a C3 (CA4).
TOLERANCIA_EUR = 0.01


# --- CA1: lectura de campos ---------------------------------------------------------------------


def _anulable_ts(tipo: str) -> bool:
    return re.search(r"\|\s*null\b", tipo) is not None


def _campos_ts(ruta: Path) -> dict[str, dict[str, bool]]:
    """Mapa `interfaz -> {campo: anulable}` de las interfaces exportadas de `api.ts`.

    Las firmas de índice (líneas que empiezan por `[`, p. ej. `[phiKey: phi_${string}]`) se
    saltan a propósito: no son campos con nombre y la API las documenta en `ShapDailyRow`.
    """
    texto = ruta.read_text(encoding="utf-8")
    interfaces: dict[str, dict[str, bool]] = {}
    for nombre, cuerpo in re.findall(r"export interface (\w+)\s*\{(.*?)\n\}", texto, re.DOTALL):
        campos: dict[str, bool] = {}
        for linea in cuerpo.splitlines():
            linea = linea.strip()
            if not linea or linea.startswith("["):
                continue
            encontrado = re.match(r"(\w+)\??:\s*(.+?);$", linea)
            if encontrado:
                campos[encontrado.group(1)] = _anulable_ts(encontrado.group(2))
        interfaces[nombre] = campos
    return interfaces


def _anulable_py(anotacion: object) -> bool:
    if typing.get_origin(anotacion) is typing.Annotated:
        anotacion = typing.get_args(anotacion)[0]
    if isinstance(anotacion, UnionType) or typing.get_origin(anotacion) is typing.Union:
        return type(None) in typing.get_args(anotacion)
    return anotacion is type(None)


def _campos_py(modelos: dict[str, type[BaseModel]] | None = None) -> dict[str, dict[str, bool]]:
    """Mapa `modelo -> {campo: anulable}` de los `BaseModel` de `esquemas.py` comparados."""
    if modelos is None:
        modelos = {
            nombre: clase
            for nombre, clase in vars(esquemas).items()
            if isinstance(clase, type)
            and issubclass(clase, BaseModel)
            and clase.__module__ == esquemas.__name__
        }
    return {
        nombre: {campo: _anulable_py(info.annotation) for campo, info in clase.model_fields.items()}
        for nombre, clase in modelos.items()
        if nombre in MODELOS_COMPARADOS
    }


def _diferencias(py: dict[str, dict[str, bool]], ts: dict[str, dict[str, bool]]) -> list[str]:
    """Lista de desalineaciones entre los modelos homónimos de ambos lados."""
    problemas: list[str] = []
    for nombre in sorted(MODELOS_COMPARADOS):
        if nombre not in py or nombre not in ts:
            problemas.append(f"{nombre}: falta en un lado")
            continue
        solo_py = sorted(set(py[nombre]) - set(ts[nombre]))
        solo_ts = sorted(set(ts[nombre]) - set(py[nombre]))
        problemas += [f"{nombre}.{campo}: solo en backend" for campo in solo_py]
        problemas += [f"{nombre}.{campo}: solo en frontend" for campo in solo_ts]
        for campo in sorted(set(py[nombre]) & set(ts[nombre])):
            if py[nombre][campo] != ts[nombre][campo]:
                problemas.append(f"{nombre}.{campo}: anulabilidad distinta")
    return problemas


def test_campos_de_esquemas_coinciden_con_api_ts():
    ts = _campos_ts(API_TS)
    py = _campos_py()
    assert MODELOS_COMPARADOS <= set(py), "falta un modelo de esquemas.py"
    assert MODELOS_COMPARADOS <= set(ts), "falta una interfaz de api.ts"
    assert _diferencias(py, ts) == []


def test_campo_solo_en_frontend_se_detecta(tmp_path: Path):
    copia = tmp_path / "api.ts"
    texto = API_TS.read_text(encoding="utf-8").replace(
        "  created_at: string;\n}", "  created_at: string;\n  extra_campo: string;\n}", 1
    )
    copia.write_text(texto, encoding="utf-8")
    problemas = _diferencias(_campos_py(), _campos_ts(copia))
    assert problemas == ["HealthResponse.extra_campo: solo en frontend"]


def test_campo_solo_en_backend_se_detecta():
    py = _campos_py()
    py["HealthResponse"]["campo_fantasma"] = False
    problemas = _diferencias(py, _campos_ts(API_TS))
    assert problemas == ["HealthResponse.campo_fantasma: solo en backend"]


def test_anulabilidad_distinta_se_detecta(tmp_path: Path):
    copia = tmp_path / "api.ts"
    texto = API_TS.read_text(encoding="utf-8")
    # `days_since_last_sale` es anulable en ambos lados; quitar `| null` en TS debe fallar.
    texto = texto.replace(
        "days_since_last_sale: number | null;\n  warning: string | null;\n}\n\n"
        "export interface SeriesListResponse",
        "days_since_last_sale: number;\n  warning: string | null;\n}\n\n"
        "export interface SeriesListResponse",
        1,
    )
    copia.write_text(texto, encoding="utf-8")
    problemas = _diferencias(_campos_py(), _campos_ts(copia))
    assert problemas == ["SeriesListItem.days_since_last_sale: anulabilidad distinta"]


def test_firma_de_indice_no_cuenta_como_campo():
    ts = _campos_ts(API_TS)
    assert "ShapDailyRow" in ts
    assert not any(campo.startswith("[") or "phi_" in campo for campo in ts["ShapDailyRow"])
    assert set(ts["ShapDailyRow"]) == {"date", "h", "base_value", "raw_score"}


# --- CA3: DEFAULT_CATEGORIES ↔ coste.py y resumen ------------------------------------------------


def _default_categories(ruta: Path) -> dict[str, dict[str, float]]:
    texto = ruta.read_text(encoding="utf-8")
    bloque = re.search(r"const DEFAULT_CATEGORIES = \[(.*?)\n\];", texto, re.DOTALL)
    assert bloque, "no se encuentra DEFAULT_CATEGORIES en OverviewView.tsx"
    categorias: dict[str, dict[str, float]] = {}
    for objeto in re.findall(r"\{(.*?)\}", bloque.group(1), re.DOTALL):
        cat_id = re.search(r'cat_id:\s*"(\w+)"', objeto).group(1)
        categorias[cat_id] = {
            campo: float(re.search(rf"{campo}:\s*([\d.]+)", objeto).group(1))
            for campo in ("tau", "stockout_margin", "overstock_rate")
        }
    return categorias


def test_default_categories_coincide_con_coste_y_resumen():
    categorias = _default_categories(OVERVIEW_TSX)
    assert set(categorias) == set(STOCKOUT_MARGIN) == set(OVERSTOCK_RATE)
    supuestos = json.loads(RESUMEN.read_text(encoding="utf-8"))["order_policy_sweep"]["assumptions"]
    for cat_id, valores in categorias.items():
        assert valores["stockout_margin"] == STOCKOUT_MARGIN[cat_id]
        assert valores["overstock_rate"] == OVERSTOCK_RATE[cat_id]
        assert valores["tau"] == pytest.approx(supuestos[cat_id]["tau"], abs=1e-12)


def test_default_categories_detecta_margen_cambiado(tmp_path: Path):
    copia = tmp_path / "OverviewView.tsx"
    texto = OVERVIEW_TSX.read_text(encoding="utf-8").replace(
        "stockout_margin: 0.3,", "stockout_margin: 0.35,", 1
    )
    copia.write_text(texto, encoding="utf-8")
    # El parser lee la copia mutada (0,35), no el archivo real; la comparación con coste.py la
    # rechazaría (0,30) en `test_default_categories_coincide_con_coste_y_resumen`.
    assert _default_categories(copia)["FOODS"]["stockout_margin"] == 0.35
    assert STOCKOUT_MARGIN["FOODS"] == 0.30


# --- Fixture de coste (CA4 en node; aquí, que sale de coste.py) ----------------------------------


def _fixture() -> dict:
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_fixture_supuestos_coinciden_con_coste_py():
    for cat_id, supuesto in _fixture()["supuestos"].items():
        assert supuesto["stockout_margin"] == STOCKOUT_MARGIN[cat_id]
        assert supuesto["overstock_rate"] == OVERSTOCK_RATE[cat_id]


def test_fixture_sumas_del_sweep_salen_de_daily_cost():
    fixture = _fixture()
    coste = daily_cost(pd.DataFrame(fixture["filas"]))
    esperadas = {}
    for (politica, _nivel, cat, ventana), grupo in coste.groupby(
        ["policy", "level", "cat_id", "backtest_window"], dropna=False
    ):
        clave = (politica, cat, ventana)
        esperadas[clave] = (
            float((grupo["shortage"] * grupo["sell_price"]).sum()),
            float((grupo["excess"] * grupo["sell_price"]).sum()),
            len(grupo),
        )
    filas_sweep = fixture["sweep"]["rows"]
    assert len(filas_sweep) == len(esperadas)
    for fila in filas_sweep:
        clave = (fila["policy"], fila["cat_id"], fila["backtest_window"])
        faltante, sobrante, n = esperadas[clave]
        assert fila["shortage_value_eur"] == pytest.approx(faltante, abs=TOLERANCIA_EUR)
        assert fila["excess_value_eur"] == pytest.approx(sobrante, abs=TOLERANCIA_EUR)
        assert fila["n_rows"] == n


def test_fixture_coste_medio_coincide_con_c3():
    fixture = _fixture()
    coste = daily_cost(pd.DataFrame(fixture["filas"]))
    for esperado in fixture["esperado"]:
        sub = coste[
            (coste["policy"] == esperado["policy"]) & (coste["cat_id"] == esperado["cat_id"])
        ]
        por_ventana = sub.groupby("backtest_window")[
            ["stockout_cost", "overstock_cost", "cost"]
        ].sum()
        assert esperado["stockout"] == pytest.approx(
            por_ventana["stockout_cost"].mean(), abs=TOLERANCIA_EUR
        )
        assert esperado["overstock"] == pytest.approx(
            por_ventana["overstock_cost"].mean(), abs=TOLERANCIA_EUR
        )
        assert esperado["cost"] == pytest.approx(por_ventana["cost"].mean(), abs=TOLERANCIA_EUR)
        assert esperado["cost"] == pytest.approx(
            esperado["stockout"] + esperado["overstock"], abs=1e-9
        )
