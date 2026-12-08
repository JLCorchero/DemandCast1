"""Pruebas de la API: /health, /forecast, /series, /explain/{id}, /overview, /summary y CORS.

También las funciones puras de `demandcast.api.servicio`.

Usan el fixture `artifacts_dir` (artefactos de juguete del mini-dataset: 3 series) y `TestClient`
como context manager para que se ejecute el `lifespan` (la carga de artefactos).
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import duckdb
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from demandcast.api.app import create_app  # noqa: E402
from demandcast.api.servicio import (  # noqa: E402
    STALE_SALES_DAYS,
    SeriesMeta,
    UnknownSeriesError,
    build_indexes,
    build_overview_response,
    build_series_list_response,
    resolve_series_ids,
    warning_for,
)
from demandcast.evaluation.coste import OVERSTOCK_RATE, STOCKOUT_MARGIN  # noqa: E402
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


def test_openapi_declares_404_error_schema_on_three_routes(client) -> None:
    paths = client.get("/openapi.json").json()["paths"]
    routes = [("/forecast", "post"), ("/explain/{series_id}", "get"), ("/summary", "get")]
    for path, method in routes:
        response_404 = paths[path][method]["responses"]["404"]
        assert response_404["description"]
        schema_ref = response_404["content"]["application/json"]["schema"]["$ref"]
        assert schema_ref.endswith("/ErrorResponse")


def test_openapi_forecast_ids_declares_limits_and_description(client) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    ids_schema = schemas["ForecastRequest"]["properties"]["ids"]
    assert ids_schema["minItems"] == 1
    assert ids_schema["maxItems"] == 100
    assert ids_schema["description"]
    assert "minLength" not in ids_schema and "maxLength" not in ids_schema


def test_openapi_explain_series_id_has_description(client) -> None:
    parameters = client.get("/openapi.json").json()["paths"]["/explain/{series_id}"]["get"]
    series_param = next(p for p in parameters["parameters"] if p["name"] == "series_id")
    assert series_param["description"] == "Id completo o item_id"


def test_forecast_rechaza_id_de_65_caracteres(client) -> None:
    # Frontera: 64 caracteres pasan la validación; 65 no.
    response = client.post("/forecast", json={"ids": ["X" * 65]})
    assert response.status_code == 422
    assert "ids" in response.json()["detail"][0]["loc"]


def test_forecast_rechaza_id_vacio(client) -> None:
    response = client.post("/forecast", json={"ids": [""]})
    assert response.status_code == 422
    assert "ids" in response.json()["detail"][0]["loc"]


def test_forecast_lista_con_id_largo_rechaza_la_peticion_entera(
    client, artifacts_dir: Path
) -> None:
    valid_id = _series_ids(artifacts_dir)[0]
    response = client.post("/forecast", json={"ids": [valid_id, "X" * 65]})
    assert response.status_code == 422
    assert "ids" in response.json()["detail"][0]["loc"]
    assert "series" not in response.json()


def test_forecast_id_desconocido_de_64_caracteres_sigue_siendo_404(client) -> None:
    # Frontera inferior: 64 caracteres superan la validación y llegan a la resolución (404).
    unknown = "X" * 64
    response = client.post("/forecast", json={"ids": [unknown]})
    assert response.status_code == 404
    assert response.json()["detail"] == f"Series desconocidas: {unknown}."


def test_explain_rechaza_series_id_de_65_caracteres(client) -> None:
    response = client.get(f"/explain/{'X' * 65}")
    assert response.status_code == 422
    assert "series_id" in response.json()["detail"][0]["loc"]


def test_explain_desconocido_de_64_caracteres_devuelve_404(client) -> None:
    unknown = "X" * 64
    response = client.get(f"/explain/{unknown}")
    assert response.status_code == 404
    assert response.json()["detail"] == f"Series desconocidas: {unknown}."


def test_openapi_limita_longitud_de_ids_del_forecast(client) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    items_schema = schemas["ForecastRequest"]["properties"]["ids"]["items"]
    assert items_schema.get("minLength") == 1
    assert items_schema.get("maxLength") == 64


def test_openapi_limita_longitud_del_series_id_de_explain(client) -> None:
    parameters = client.get("/openapi.json").json()["paths"]["/explain/{series_id}"]["get"]
    series_param = next(p for p in parameters["parameters"] if p["name"] == "series_id")
    assert series_param["schema"].get("minLength") == 1
    assert series_param["schema"].get("maxLength") == 64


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


def _modified_artifacts_dir(
    artifacts_dir: Path, tmp_path: Path, days: dict[str, int | float]
) -> Path:
    """Copia los artefactos y cambia `days_since_last_sale` en future_features.

    `days` va por prefijo de `id` (vale el id completo o el `item_id`).
    """
    destination = tmp_path / "modified"
    shutil.copytree(artifacts_dir, destination, dirs_exist_ok=True)
    future_rows = load_artifacts(artifacts_dir).future_rows.copy()
    for prefix, value in days.items():
        future_rows.loc[future_rows["id"].str.startswith(prefix), "days_since_last_sale"] = value
    with duckdb.connect() as con:
        con.register("frame", future_rows)
        target = (destination / "future_features.parquet").as_posix()
        con.execute(f"COPY frame TO '{target}' (FORMAT parquet)")
    return destination


def test_series_warning_threshold_27_vs_28(artifacts_dir: Path, tmp_path: Path) -> None:
    """Solo la serie con 28 días sin ventas lleva aviso; la de 27, no."""
    ids = _series_ids(artifacts_dir)
    first, second = ids[0], ids[1]
    destination = _modified_artifacts_dir(artifacts_dir, tmp_path, {first: 27, second: 28})

    with TestClient(create_app(destination)) as client:
        body = client.get("/series").json()

    by_id = {series["id"]: series for series in body["series"]}
    assert by_id[first]["days_since_last_sale"] == 27
    assert by_id[first]["warning"] is None
    assert by_id[second]["days_since_last_sale"] == 28
    assert "28 días" in by_id[second]["warning"]


# --- Series que nunca vendieron ---------------------------------------------------------------


def test_health_starts_when_a_series_has_never_sold(artifacts_dir: Path, tmp_path: Path) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    destination = _modified_artifacts_dir(artifacts_dir, tmp_path, {series_id: float("nan")})
    response = None
    startup_error = None

    try:
        with TestClient(create_app(destination)) as test_client:
            response = test_client.get("/health")
    except Exception as error:
        startup_error = error

    assert startup_error is None, f"La app no arrancó con una serie sin ventas: {startup_error}"
    assert response is not None
    assert response.status_code == 200


def test_series_and_forecast_expose_null_for_never_sold_and_keep_integer(
    artifacts_dir: Path, tmp_path: Path
) -> None:
    ids = _series_ids(artifacts_dir)
    never_sold_id, active_id = ids[0], ids[1]
    artifacts = load_artifacts(artifacts_dir)
    never_sold_item = artifacts.future_rows.loc[
        artifacts.future_rows["id"] == never_sold_id, "item_id"
    ].iloc[0]
    destination = _modified_artifacts_dir(
        artifacts_dir,
        tmp_path,
        {never_sold_id: float("nan"), active_id: 27},
    )
    series_body = None
    forecast_body = None
    startup_error = None

    try:
        with TestClient(create_app(destination)) as test_client:
            series_body = test_client.get("/series").json()
            forecast_body = test_client.post(
                "/forecast", json={"ids": [never_sold_item, active_id]}
            ).json()
    except Exception as error:
        startup_error = error

    assert startup_error is None, f"La app no arrancó con una serie sin ventas: {startup_error}"
    assert series_body is not None
    assert forecast_body is not None
    series_by_id = {item["id"]: item for item in series_body["series"]}
    forecast_by_id = {item["id"]: item for item in forecast_body["series"]}
    assert series_by_id[never_sold_id]["days_since_last_sale"] is None
    assert series_by_id[never_sold_id]["warning"] is None
    assert forecast_by_id[never_sold_id]["days_since_last_sale"] is None
    assert forecast_by_id[never_sold_id]["warning"] is None
    assert series_by_id[active_id]["days_since_last_sale"] == 27
    assert forecast_by_id[active_id]["days_since_last_sale"] == 27


def test_overview_ignores_null_days_and_returns_null_for_all_null_category(
    artifacts_dir: Path, tmp_path: Path
) -> None:
    destination = _modified_artifacts_dir(
        artifacts_dir,
        tmp_path,
        {
            "FOODS_1_001": float("nan"),
            "FOODS_2_001": 30,
            "HOUSEHOLD_1_001": float("nan"),
        },
    )
    response = None
    startup_error = None

    try:
        with TestClient(create_app(destination)) as test_client:
            response = test_client.get("/overview")
    except Exception as error:
        startup_error = error

    assert startup_error is None, f"La app no arrancó con series sin ventas: {startup_error}"
    assert response is not None
    assert response.status_code == 200
    categories = {item["cat_id"]: item for item in response.json()["categories"]}
    assert categories["FOODS"]["avg_days_since_last_sale"] == 30.0
    assert categories["HOUSEHOLD"]["avg_days_since_last_sale"] is None


def test_openapi_declares_days_since_last_sale_as_nullable(client) -> None:
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for model, field in (
        ("SeriesListItem", "days_since_last_sale"),
        ("ForecastSeriesItem", "days_since_last_sale"),
        ("CategoryOverview", "avg_days_since_last_sale"),
    ):
        schema = schemas[model]["properties"][field]
        assert any(option.get("type") == "null" for option in schema.get("anyOf", []))


@pytest.mark.parametrize("seed", [17, 42])
def test_random_metadata_responses_have_no_nan_and_correct_category_means(seed: int) -> None:
    rng = np.random.default_rng(seed)
    values = rng.integers(0, 100, size=20).astype(float)
    values[rng.random(20) < 0.3] = np.nan
    values[14:] = np.nan  # HOBBIES queda como categoría completamente nula en ambos seeds.
    categories = ["FOODS"] * 8 + ["HOUSEHOLD"] * 6 + ["HOBBIES"] * 6
    future_rows = pd.DataFrame(
        {
            "id": [f"SERIES_{index:02d}" for index in range(20)],
            "item_id": [f"ITEM_{index:02d}" for index in range(20)],
            "cat_id": categories,
            "h": [1] * 20,
            "days_since_last_sale": values,
        }
    )
    _, meta = build_indexes(future_rows)
    artifacts = SimpleNamespace(
        tau_by_category={"FOODS": 0.75, "HOUSEHOLD": 0.921, "HOBBIES": 0.93},
        metadata={"origin": "2016-05-22", "horizon": 28, "model_version": "test"},
    )
    series_response = None
    overview_response = None
    build_error = None

    try:
        series_response = build_series_list_response(meta)
        overview_response = build_overview_response(artifacts, meta)
    except Exception as error:
        build_error = error

    assert build_error is None, f"No se pudieron construir respuestas con nulos: {build_error}"
    assert series_response is not None
    assert overview_response is not None
    json.dumps(series_response, allow_nan=False)
    json.dumps(overview_response, allow_nan=False)
    actual_means = {
        category["cat_id"]: category["avg_days_since_last_sale"]
        for category in overview_response["categories"]
    }
    for cat_id in sorted(set(categories)):
        non_null = [
            value
            for value, item_category in zip(values, categories, strict=True)
            if item_category == cat_id and not np.isnan(value)
        ]
        expected = round(float(np.mean(non_null)), 2) if non_null else None
        assert actual_means[cat_id] == expected


# --- Aviso -------------------------------------------------------------------------------------


def test_warning_pure_function() -> None:
    assert warning_for(0) is None
    assert warning_for(27) is None
    assert warning_for(None) is None
    message = warning_for(28)
    assert "28 días" in message
    assert "52 días" in warning_for(52)
    assert STALE_SALES_DAYS == 28


def test_warning_endpoint_does_not_change_forecast(artifacts_dir: Path, tmp_path: Path) -> None:
    series_id = _series_ids(artifacts_dir)[0]
    modified_dir = _modified_artifacts_dir(artifacts_dir, tmp_path, {series_id: 52})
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


def test_startup_sin_repo_no_llama_a_descarga(artifacts_dir: Path, monkeypatch) -> None:
    import demandcast.api.app as api_app

    monkeypatch.delenv("DEMANDCAST_ARTIFACTS_REPO", raising=False)

    def fail_download(*args, **kwargs):
        pytest.fail("No se debe intentar descargar si no se configura el repositorio")

    monkeypatch.setattr(
        api_app,
        "ensure_artifacts",
        fail_download,
    )

    with TestClient(create_app(artifacts_dir)):
        pass


def test_startup_repo_configurado_descarga_antes_de_cargar(
    artifacts_dir: Path, monkeypatch
) -> None:
    import demandcast.api.app as api_app

    events = []
    load_artifacts = api_app._load_artifacts
    monkeypatch.setenv("DEMANDCAST_ARTIFACTS_REPO", "cuenta/modelo")
    monkeypatch.delenv("DEMANDCAST_ARTIFACTS_REVISION", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_secreto_de_prueba")

    def record_download(*args, **kwargs):
        events.append(("descarga", args, kwargs))

    def record_load(directory):
        events.append(("carga", directory))
        return load_artifacts(directory)

    monkeypatch.setattr(api_app, "ensure_artifacts", record_download)
    monkeypatch.setattr(api_app, "_load_artifacts", record_load)

    with TestClient(create_app(artifacts_dir)):
        pass

    assert events[0] == (
        "descarga",
        (artifacts_dir, "cuenta/modelo", "main", "hf_secreto_de_prueba"),
        {},
    )
    assert events[1] == ("carga", artifacts_dir)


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


# --- /overview, /summary y CORS -----------------------------------------------------------------


def test_overview_per_category_counts_and_assumptions(artifacts_dir: Path, tmp_path: Path) -> None:
    """Mini-dataset: FOODS = 2 series (FOODS_1_001, FOODS_2_001), HOUSEHOLD = 1, sin HOBBIES.

    Se fijan los días sin venta: FOODS_1_001 = 30 (alerta), FOODS_2_001 = 27 (sin alerta) y
    HOUSEHOLD_1_001 = 52 (alerta), así que hay 1 alerta por categoría y 2 en total.
    """
    artifacts = load_artifacts(artifacts_dir)
    days = {"FOODS_1_001": 30, "FOODS_2_001": 27, "HOUSEHOLD_1_001": 52}
    destination = _modified_artifacts_dir(artifacts_dir, tmp_path, days)

    with TestClient(create_app(destination)) as test_client:
        body = test_client.get("/overview").json()

    by_cat = {cat["cat_id"]: cat for cat in body["categories"]}
    assert set(by_cat) == {"FOODS", "HOUSEHOLD"}
    assert by_cat["FOODS"]["n_series"] == 2
    assert by_cat["FOODS"]["n_warnings"] == 1
    assert by_cat["HOUSEHOLD"]["n_series"] == 1
    assert by_cat["HOUSEHOLD"]["n_warnings"] == 1
    assert by_cat["FOODS"]["avg_days_since_last_sale"] == pytest.approx((30 + 27) / 2)
    assert by_cat["HOUSEHOLD"]["avg_days_since_last_sale"] == pytest.approx(52)
    assert body["n_series"] == 3
    assert body["n_warnings"] == 2
    assert len(body["warnings"]) == 2
    assert sum(cat["n_series"] for cat in body["categories"]) == body["n_series"]
    assert body["origin"] == artifacts.metadata["origin"]
    assert body["horizon"] == artifacts.metadata["horizon"]
    assert body["stale_sales_days"] == STALE_SALES_DAYS
    # Supuestos C1-C4 escritos a mano (FOODS 30/10, HOUSEHOLD 35/3) y τ_c de los metadatos.
    assert by_cat["FOODS"]["stockout_margin"] == 0.30
    assert by_cat["FOODS"]["overstock_rate"] == 0.10
    assert by_cat["HOUSEHOLD"]["stockout_margin"] == 0.35
    assert by_cat["HOUSEHOLD"]["overstock_rate"] == 0.03
    for cat_id, cat in by_cat.items():
        assert cat["tau"] == pytest.approx(artifacts.metadata["tau_by_category"][cat_id])
    assert STOCKOUT_MARGIN["HOBBIES"] == 0.40 and OVERSTOCK_RATE["HOBBIES"] == 0.03


def _fake_artifacts() -> SimpleNamespace:
    return SimpleNamespace(
        tau_by_category={"FOODS": 0.75, "HOUSEHOLD": 0.921},
        metadata={"origin": "2016-05-22", "horizon": 28, "model_version": "test"},
    )


def test_overview_warnings_order_days_descending_then_item_id() -> None:
    meta = {
        "B_CA_1": SeriesMeta(item_id="FOODS_1_B", cat_id="FOODS", days_since_last_sale=40),
        "A_CA_1": SeriesMeta(item_id="FOODS_1_A", cat_id="FOODS", days_since_last_sale=40),
        "C_CA_1": SeriesMeta(item_id="HOUSEHOLD_1_C", cat_id="HOUSEHOLD", days_since_last_sale=90),
        "D_CA_1": SeriesMeta(item_id="FOODS_1_D", cat_id="FOODS", days_since_last_sale=28),
        "E_CA_1": SeriesMeta(item_id="FOODS_1_E", cat_id="FOODS", days_since_last_sale=27),
    }
    body = build_overview_response(_fake_artifacts(), meta)
    assert [w["item_id"] for w in body["warnings"]] == [
        "HOUSEHOLD_1_C",  # 90 días
        "FOODS_1_A",  # 40 días, desempate por item_id
        "FOODS_1_B",
        "FOODS_1_D",  # 28 días; la de 27 no avisa
    ]
    assert body["n_warnings"] == 4


def test_overview_unknown_category_raises_key_error() -> None:
    meta = {"X_CA_1": SeriesMeta(item_id="TOYS_1_X", cat_id="TOYS", days_since_last_sale=0)}
    artifacts = SimpleNamespace(
        tau_by_category={"TOYS": 0.5},
        metadata={"origin": "2016-05-22", "horizon": 28, "model_version": "test"},
    )
    with pytest.raises(KeyError):
        build_overview_response(artifacts, meta)


def test_summary_endpoint_and_missing_404(artifacts_dir: Path, tmp_path: Path) -> None:
    summary_file = tmp_path / "resumen.json"
    summary_file.write_text(json.dumps({"windows": ["W1"], "models": []}), encoding="utf-8")
    with TestClient(create_app(artifacts_dir, summary_path=summary_file)) as test_client:
        response = test_client.get("/summary")
        assert response.status_code == 200
        assert response.json()["windows"] == ["W1"]

    with TestClient(create_app(artifacts_dir, summary_path=tmp_path / "no.json")) as test_client:
        assert test_client.get("/summary").status_code == 404


def test_cors_headers_and_openapi_title(client) -> None:
    # El comportamiento CORS por defecto (sin variable) se prueba en `test_cors_*_sin_variable`.
    schema = client.get("/openapi.json").json()
    assert schema["info"]["title"] == "DemandCast API"


def _origin_header(artifacts_dir: Path, origin: str) -> str | None:
    """Cabecera `access-control-allow-origin` de un GET /health con ese `Origin`."""
    with TestClient(create_app(artifacts_dir)) as test_client:
        response = test_client.get("/health", headers={"Origin": origin})
        assert response.status_code == 200
        return response.headers.get("access-control-allow-origin")


def test_cors_sin_variable_permite_los_origenes_locales(artifacts_dir: Path, monkeypatch) -> None:
    monkeypatch.delenv("DEMANDCAST_CORS_ORIGINS", raising=False)
    assert _origin_header(artifacts_dir, "http://localhost:5173") == "http://localhost:5173"
    assert _origin_header(artifacts_dir, "http://localhost:8501") == "http://localhost:8501"


def test_cors_sin_variable_rechaza_el_origen_publico(artifacts_dir: Path, monkeypatch) -> None:
    monkeypatch.delenv("DEMANDCAST_CORS_ORIGINS", raising=False)
    assert _origin_header(artifacts_dir, "https://demandcast.vercel.app") is None


@pytest.mark.parametrize("value", ["", "   ", ", "])
def test_cors_variable_vacia_o_solo_separadores_equivale_a_no_definirla(
    artifacts_dir: Path, monkeypatch, value: str
) -> None:
    monkeypatch.setenv("DEMANDCAST_CORS_ORIGINS", value)
    assert _origin_header(artifacts_dir, "http://localhost:5173") == "http://localhost:5173"
    assert _origin_header(artifacts_dir, "http://localhost:8501") == "http://localhost:8501"
    assert _origin_header(artifacts_dir, "https://demandcast.vercel.app") is None


def test_cors_asterisco_explicito_permite_cualquier_origen(
    artifacts_dir: Path, monkeypatch
) -> None:
    monkeypatch.setenv("DEMANDCAST_CORS_ORIGINS", "*")
    assert _origin_header(artifacts_dir, "https://demandcast.vercel.app") == "*"


def test_cors_origins_from_environment(artifacts_dir: Path, monkeypatch) -> None:
    monkeypatch.setenv("DEMANDCAST_CORS_ORIGINS", "https://a.app, https://b.app")
    with TestClient(create_app(artifacts_dir)) as test_client:
        allowed = test_client.get("/health", headers={"Origin": "https://a.app"})
        assert allowed.headers.get("access-control-allow-origin") == "https://a.app"
        denied = test_client.get("/health", headers={"Origin": "https://c.app"})
        assert denied.status_code == 200
        assert "access-control-allow-origin" not in denied.headers

        preflight = test_client.options(
            "/forecast",
            headers={
                "Origin": "https://a.app",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "content-type",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://a.app"
