"""Pruebas de la API FastAPI (5.4): /health, /forecast y /explain/{id}.

Usan el fixture `artifacts_dir` (artefactos de juguete del mini-dataset: 3 series) y `TestClient`
como context manager para que se ejecute el `lifespan` (la carga de artefactos).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from demandcast.api.app import create_app  # noqa: E402
from demandcast.api.servicio import (  # noqa: E402
    STALE_SALES_DAYS,
    UnknownSeriesError,
    build_indexes,
    resolve_series_ids,
    warning_for,
)
from demandcast.models.inferencia import load_artifacts, predict_from_artifacts  # noqa: E402


@pytest.fixture(scope="module")
def client(artifacts_dir: Path):
    with TestClient(create_app(artifacts_dir)) as client:
        yield client


def _series_ids(artifacts_dir: Path) -> list[str]:
    return sorted(load_artifacts(artifacts_dir).future_rows["id"].unique())


# --- /health -----------------------------------------------------------------------------------


def test_health(client, artifacts_dir: Path) -> None:
    artifacts = load_artifacts(artifacts_dir)
    metadata = artifacts.metadata

    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_version"] == metadata["model_version"]
    assert body["origin"] == metadata["origin"]
    assert body["horizon"] == metadata["horizon"]
    assert body["n_series"] == artifacts.future_rows["id"].nunique()
    assert body["created_at"] == metadata["created_at"]


# --- /forecast ---------------------------------------------------------------------------------


def test_forecast_one_id_matches_predict(client, artifacts_dir: Path) -> None:
    artifacts = load_artifacts(artifacts_dir)
    series_id = _series_ids(artifacts_dir)[0]
    response = client.post("/forecast", json={"ids": [series_id]})
    assert response.status_code == 200
    body = response.json()
    assert body["interval_level"] == 0.8

    assert len(body["series"]) == 1
    series = body["series"][0]
    assert series["id"] == series_id
    forecast = series["forecast"]
    assert len(forecast) == 28

    dates = [row["date"] for row in forecast]
    assert dates == sorted(dates)
    origin = pd.Timestamp(artifacts.metadata["origin"])
    assert pd.Timestamp(dates[0]) == origin + pd.Timedelta(days=1)
    assert pd.Timestamp(dates[-1]) == origin + pd.Timedelta(days=28)
    assert [row["h"] for row in forecast] == list(range(1, 29))

    expected = predict_from_artifacts(artifacts, ids=[series_id]).to_dict("records")
    for row, exp in zip(forecast, expected, strict=True):
        assert row["mean"] == pytest.approx(exp["mean"], abs=1e-12)
        assert row["lo_80"] == pytest.approx(exp["lo_80"], abs=1e-12)
        assert row["hi_80"] == pytest.approx(exp["hi_80"], abs=1e-12)
        assert row["order_qty"] == exp["order_qty"]
        assert row["lo_80"] <= row["hi_80"]
        assert isinstance(row["order_qty"], int)
        assert row["order_qty"] >= 0


def test_item_id_and_full_id_return_the_same(client, artifacts_dir: Path) -> None:
    artifacts = load_artifacts(artifacts_dir)
    id_item = artifacts.future_rows[["id", "item_id"]].drop_duplicates().iloc[0]

    by_id = client.post("/forecast", json={"ids": [id_item["id"]]}).json()
    by_item = client.post("/forecast", json={"ids": [id_item["item_id"]]}).json()
    assert by_id == by_item


def test_mixed_list_deduplicates_keeping_order(client, artifacts_dir: Path) -> None:
    ids = _series_ids(artifacts_dir)
    artifacts = load_artifacts(artifacts_dir)
    id_to_item = dict(
        zip(artifacts.future_rows["id"], artifacts.future_rows["item_id"], strict=True)
    )
    items = [id_to_item[i] for i in ids]

    payload = [items[0], ids[1], ids[0], items[1]]
    body = client.post("/forecast", json={"ids": payload}).json()
    assert [series["id"] for series in body["series"]] == [ids[0], ids[1]]


def test_unknown_ids_return_404_with_sorted_detail(client) -> None:
    # Ids pedidos en orden inverso al alfabético: el detail los devuelve ordenados.
    response = client.post("/forecast", json={"ids": ["NO_EXISTE_2", "NO_EXISTE_1", "FOODS_1_001"]})
    assert response.status_code == 404
    assert response.json()["detail"] == "Series desconocidas: NO_EXISTE_1, NO_EXISTE_2."
    assert "series" not in response.json()


def test_limits_zero_and_more_than_100(client) -> None:
    assert client.post("/forecast", json={"ids": []}).status_code == 422

    response = client.post("/forecast", json={"ids": ["FOODS_1_001"] * 101})
    assert response.status_code == 422
    assert "100" in response.text

    response = client.post("/forecast", json={"ids": ["FOODS_1_001"] * 100})
    assert response.status_code == 200
    assert len(response.json()["series"]) == 1


def test_include_history(client, artifacts_dir: Path) -> None:
    artifacts = load_artifacts(artifacts_dir)
    series_id = _series_ids(artifacts_dir)[0]

    body = client.post("/forecast", json={"ids": [series_id]}).json()
    assert body["series"][0]["history"] is None

    body = client.post("/forecast", json={"ids": [series_id], "include_history": True}).json()
    history = body["series"][0]["history"]
    assert history is not None
    hist = artifacts.recent_history[artifacts.recent_history["id"] == series_id].sort_values(
        "date", kind="stable"
    )
    assert len(history) == len(hist)
    assert history[-1]["date"] == artifacts.metadata["origin"]
    assert [row["sales"] for row in history] == [int(s) for s in hist["sales"]]


# --- /series -----------------------------------------------------------------------------------


def test_series_lists_all_ids_ordered(client, artifacts_dir: Path) -> None:
    artifacts = load_artifacts(artifacts_dir)
    ids = sorted(artifacts.future_rows["id"].unique())
    body = client.get("/series").json()

    assert body["n_series"] == len(ids)
    assert [series["id"] for series in body["series"]] == ids
    for series in body["series"]:
        assert set(series) == {"id", "item_id", "cat_id", "days_since_last_sale", "warning"}


def test_series_matches_forecast_warning_and_days(client, artifacts_dir: Path) -> None:
    body = client.get("/series").json()
    for series in body["series"]:
        forecast = client.post("/forecast", json={"ids": [series["id"]]}).json()["series"][0]
        assert series["warning"] == forecast["warning"]
        assert series["days_since_last_sale"] == forecast["days_since_last_sale"]


def test_series_warning_threshold_27_vs_28(artifacts_dir: Path, tmp_path: Path) -> None:
    """Solo la serie con 28 días sin ventas lleva aviso; la de 27, no."""
    ids = _series_ids(artifacts_dir)
    first, second = ids[0], ids[1]
    destination = tmp_path / "modified"
    shutil.copytree(artifacts_dir, destination, dirs_exist_ok=True)
    future_rows = load_artifacts(artifacts_dir).future_rows.copy()
    future_rows.loc[future_rows["id"] == first, "days_since_last_sale"] = 27
    future_rows.loc[future_rows["id"] == second, "days_since_last_sale"] = 28
    with duckdb.connect() as con:
        con.register("frame", future_rows)
        target = (destination / "future_features.parquet").as_posix()
        con.execute(f"COPY frame TO '{target}' (FORMAT parquet)")

    with TestClient(create_app(destination)) as client:
        body = client.get("/series").json()

    by_id = {series["id"]: series for series in body["series"]}
    assert by_id[first]["days_since_last_sale"] == 27
    assert by_id[first]["warning"] is None
    assert by_id[second]["days_since_last_sale"] == 28
    assert "28 días" in by_id[second]["warning"]


# --- Aviso -------------------------------------------------------------------------------------


def test_warning_pure_function() -> None:
    assert warning_for(0) is None
    assert warning_for(27) is None
    assert warning_for(None) is None
    message = warning_for(28)
    assert "28 días" in message
    assert "52 días" in warning_for(52)
    assert STALE_SALES_DAYS == 28


def _modified_artifacts_dir(artifacts_dir: Path, tmp_path: Path, series_id: str, days: int) -> Path:
    """Copia los artefactos y cambia `days_since_last_sale` de una serie en future_features."""
    destination = tmp_path / "modified"
    shutil.copytree(artifacts_dir, destination, dirs_exist_ok=True)
    artifacts = load_artifacts(artifacts_dir)
    future_rows = artifacts.future_rows.copy()
    future_rows.loc[future_rows["id"] == series_id, "days_since_last_sale"] = days
    with duckdb.connect() as con:
        con.register("frame", future_rows)
        target = (destination / "future_features.parquet").as_posix()
        con.execute(f"COPY frame TO '{target}' (FORMAT parquet)")
    return destination


def test_warning_endpoint_does_not_change_forecast(artifacts_dir: Path, tmp_path: Path) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    modified_dir = _modified_artifacts_dir(artifacts_dir, tmp_path, series_id, 52)
    expected = predict_from_artifacts(load_artifacts(modified_dir), ids=[series_id]).to_dict(
        "records"
    )

    with TestClient(create_app(modified_dir)) as client:
        body = client.post("/forecast", json={"ids": [series_id]}).json()

    series = body["series"][0]
    assert series["days_since_last_sale"] == 52
    assert "52 días" in series["warning"]
    for row, exp in zip(series["forecast"], expected, strict=True):
        assert row["mean"] == pytest.approx(exp["mean"], abs=1e-12)
        assert row["order_qty"] == exp["order_qty"]


# --- /explain ----------------------------------------------------------------------------------


def test_explain_daily_additivity(client, artifacts_dir: Path) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    body = client.get(f"/explain/{series_id}").json()
    assert len(body["daily"]) == 28
    for row in body["daily"]:
        phi_sum = sum(value for key, value in row.items() if key.startswith("phi_"))
        assert row["base_value"] + phi_sum == pytest.approx(row["raw_score"], abs=1e-6)


def test_explain_mean_forecast_matches_forecast(client, artifacts_dir: Path) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    forecast = client.post("/forecast", json={"ids": [series_id]}).json()
    sum_mean = sum(row["mean"] for row in forecast["series"][0]["forecast"])
    body = client.get(f"/explain/{series_id}").json()
    assert body["mean_forecast"] == pytest.approx(sum_mean, abs=1e-6)


def test_explain_item_id_and_unknown(client, artifacts_dir: Path) -> None:
    artifacts = load_artifacts(artifacts_dir)
    id_item = artifacts.future_rows[["id", "item_id"]].drop_duplicates().iloc[0]

    by_id = client.get(f"/explain/{id_item['id']}").json()
    by_item = client.get(f"/explain/{id_item['item_id']}").json()
    assert by_id == by_item
    assert client.get("/explain/NO_EXISTE").status_code == 404


def test_explain_json_has_no_nan(client, artifacts_dir: Path) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    response = client.get(f"/explain/{series_id}")
    assert response.status_code == 200

    def reject(value: str) -> None:
        raise AssertionError(f"valor no finito en el JSON: {value}")

    json.loads(response.text, parse_constant=reject)


# --- Arranque e aislamiento ---------------------------------------------------------------------


def test_startup_with_missing_artifacts(tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="no_existe"):
        with TestClient(create_app(tmp_path / "no_existe")):
            pass


def test_import_app_does_not_import_shap_matplotlib_mlflow() -> None:
    code = (
        "import sys\n"
        "import demandcast.api.app  # noqa: F401\n"
        "print(','.join(sorted(m for m in ('shap', 'matplotlib', 'mlflow') if m in sys.modules)))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""


# --- Servicio (funciones puras) -----------------------------------------------------------------


def test_build_indexes_rejects_non_injective_item_id() -> None:
    frame = pd.DataFrame(
        {
            "id": ["a", "b"],
            "item_id": ["item", "item"],  # dos ids con el mismo item_id
            "cat_id": ["FOODS", "FOODS"],
            "h": [1, 1],
            "days_since_last_sale": [0.0, 0.0],
        }
    )
    with pytest.raises(ValueError, match="1:1"):
        build_indexes(frame)


def test_resolve_series_ids_raises_unknown() -> None:
    id_to_item = {"A": "a", "B": "b"}
    item_to_id = {"a": "A", "b": "B"}
    with pytest.raises(UnknownSeriesError) as info:
        resolve_series_ids(["A", "desconocido", "otro"], id_to_item, item_to_id)
    assert info.value.unknown == ["desconocido", "otro"]
