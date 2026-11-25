"""Prueba de humo de las imágenes Docker de DemandCast (6.1).

Comprueba que la API de la imagen sirve la MISMA previsión que la 5.2
(`reference_forecast.parquet`) y que la demo responde. Se ejecuta en el host, con
`docker compose up` ya arrancado:

    uv run python docker/humo.py

Las URL se configuran con las variables `API_URL` y `DEMO_URL` (por defecto
`http://localhost:8000` y `http://localhost:8501`), para que la 6.2 pueda apuntarlo a Azure.
Sale con código 0 si todo cuadra y distinto de 0 si algo falla, con la diferencia concreta.
"""

import json
import os
import sys
from pathlib import Path

import duckdb
import httpx

API_URL = os.environ.get("API_URL", "http://localhost:8000").rstrip("/")
DEMO_URL = os.environ.get("DEMO_URL", "http://localhost:8501").rstrip("/")
ARTIFACTS_DIR = Path("artifacts") / "forecast"
TOLERANCE = 1e-6

# Un id real por categoría; FOODS_3_524 lleva aviso (52 días sin ventas).
IDS = [
    "FOODS_3_524_CA_1_evaluation",
    "HOUSEHOLD_1_001_CA_1_evaluation",
    "HOBBIES_1_001_CA_1_evaluation",
]
WARNING_ID = "FOODS_3_524_CA_1_evaluation"

errores: list[str] = []


def _fallo(mensaje: str) -> None:
    print(f"✗ {mensaje}")
    errores.append(mensaje)


def _ok(mensaje: str) -> None:
    print(f"✓ {mensaje}")


def _reference() -> dict[tuple[str, str], dict[str, float | int]]:
    """`reference_forecast.parquet` como `{(id, fecha): {mean, lo_80, hi_80, order_qty}}`."""
    with duckdb.connect() as con:
        con.execute("SET enable_progress_bar = false")
        frame = con.execute(
            "SELECT * FROM read_parquet(?)",
            [str(ARTIFACTS_DIR / "reference_forecast.parquet")],
        ).df()
    result: dict[tuple[str, str], dict[str, float | int]] = {}
    for row in frame.itertuples(index=False):
        result[(row.id, str(row.date)[:10])] = {
            "mean": float(row.mean),
            "lo_80": float(row.lo_80),
            "hi_80": float(row.hi_80),
            "order_qty": int(row.order_qty),
        }
    return result


def comprobar_health() -> None:
    antes = len(errores)
    response = httpx.get(f"{API_URL}/health", timeout=30.0)
    if response.status_code != 200:
        _fallo(f"/health responde {response.status_code} (se esperaba 200).")
        return
    body = response.json()
    metadata = json.loads((ARTIFACTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    if body.get("n_series") != 3049:
        _fallo(f"/health: n_series = {body.get('n_series')}, se esperaba 3049.")
    if body.get("model_version") != metadata["model_version"]:
        _fallo(
            f"/health: model_version = {body.get('model_version')}, se esperaba "
            f"{metadata['model_version']}."
        )
    if len(errores) == antes:
        _ok(
            f"/health 200: n_series = {body.get('n_series')}, "
            f"model_version = {body.get('model_version')}."
        )


def comprobar_prevision() -> None:
    referencia = _reference()
    for series_id in IDS:
        antes = len(errores)
        response = httpx.post(f"{API_URL}/forecast", json={"ids": [series_id]}, timeout=60.0)
        if response.status_code != 200:
            _fallo(f"/forecast de {series_id}: estado {response.status_code} (se esperaba 200).")
            continue
        serie = response.json()["series"][0]
        filas = serie["forecast"]
        if len(filas) != 28:
            _fallo(f"/forecast de {series_id}: {len(filas)} filas, se esperaban 28.")
            continue
        for fila in filas:
            clave = (series_id, fila["date"])
            if clave not in referencia:
                _fallo(f"{series_id} {fila['date']}: no está en reference_forecast.parquet.")
                continue
            esperado = referencia[clave]
            for campo in ("mean", "lo_80", "hi_80"):
                real = float(fila[campo])
                referencia_valor = float(esperado[campo])
                if abs(real - referencia_valor) > TOLERANCE:
                    _fallo(
                        f"{series_id} {fila['date']} {campo}: {real} ≠ {referencia_valor} "
                        f"(diferencia {abs(real - referencia_valor):.2e} > {TOLERANCE})."
                    )
            if int(fila["order_qty"]) != int(esperado["order_qty"]):
                _fallo(
                    f"{series_id} {fila['date']} order_qty: {fila['order_qty']} ≠ "
                    f"{esperado['order_qty']}."
                )
        if series_id == WARNING_ID and not serie.get("warning"):
            _fallo(f"{series_id}: se esperaba aviso y no lo trae.")
        if series_id != WARNING_ID and serie.get("warning"):
            _fallo(f"{series_id}: trae aviso sin esperarlo ({serie.get('warning')}).")
        if len(errores) == antes:
            aviso = " y aviso presente" if series_id == WARNING_ID else ""
            _ok(f"/forecast de {series_id}: 28 filas correctas{aviso}.")


def comprobar_explicacion() -> None:
    series_id = IDS[0]
    response = httpx.get(f"{API_URL}/explain/{series_id}", timeout=30.0)
    if response.status_code != 200:
        _fallo(f"/explain/{series_id}: estado {response.status_code} (se esperaba 200).")
    else:
        _ok(f"/explain/{series_id}: 200.")


def comprobar_demo() -> None:
    response = httpx.get(f"{DEMO_URL}/_stcore/health", timeout=30.0)
    if response.status_code != 200:
        _fallo(f"demo /_stcore/health: estado {response.status_code} (se esperaba 200).")
    else:
        _ok("demo /_stcore/health: 200.")


def main() -> int:
    print("Prueba de humo de las imágenes Docker de DemandCast.")
    comprobar_health()
    comprobar_prevision()
    comprobar_explicacion()
    comprobar_demo()
    if errores:
        print(f"\n{len(errores)} error(es).")
        return 1
    print("\nTodo correcto.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
