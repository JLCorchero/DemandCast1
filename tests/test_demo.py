"""Pruebas de la demo Streamlit (5.5): cliente HTTP, gráficos Plotly, resumen e interfaz.

El cliente se prueba con `httpx.MockTransport` (sin red); los gráficos y el resumen, con datos de
juguete; la interfaz, con `streamlit.testing.v1.AppTest` apuntando a un puerto sin servidor; y el
aislamiento, en un subproceso que importa los módulos de `demandcast.demo`.
"""

import math
import subprocess
import sys
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from demandcast.demo.cliente import (
    ApiError,
    ApiUnavailableError,
    Cliente,
    UnknownSeriesError,
)
from demandcast.demo.formato import format_es, format_euros
from demandcast.demo.graficos import (
    TRACE_BANDA_ALTA,
    TRACE_BANDA_BAJA,
    TRACE_HISTORIA,
    TRACE_MEDIA,
    TRACE_PEDIDO,
    figura_prevision,
    figura_shap,
)
from demandcast.demo.resumen import (
    cargar_resumen,
    figura_coste,
    filas_modelos,
    textos_bootstrap,
)


def _cliente(handler) -> Cliente:
    return Cliente(base_url="http://test", transport=httpx.MockTransport(handler))


# --- Cliente -----------------------------------------------------------------------------------


def test_health_200() -> None:
    cliente = _cliente(lambda request: httpx.Response(200, json={"status": "ok"}))
    assert cliente.health() == {"status": "ok"}


def test_series_200() -> None:
    cliente = _cliente(lambda request: httpx.Response(200, json={"n_series": 1, "series": []}))
    assert cliente.series()["n_series"] == 1


def test_forecast_200_envia_una_serie_y_historia() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = request.read().decode("utf-8")
        assert "X" in body and "include_history" in body
        return httpx.Response(200, json={"series": [{"id": "X"}]})

    cliente = _cliente(handler)
    assert cliente.forecast("X", include_history=True)["series"][0]["id"] == "X"


def test_explain_200() -> None:
    cliente = _cliente(lambda request: httpx.Response(200, json={"id": "X"}))
    assert cliente.explain("X")["id"] == "X"


def test_404_lanza_unknown_series_con_el_detail() -> None:
    cliente = _cliente(
        lambda request: httpx.Response(404, json={"detail": "Series desconocidas: X."})
    )
    with pytest.raises(UnknownSeriesError) as info:
        cliente.forecast("X")
    assert "Series desconocidas" in str(info.value)


def test_500_lanza_error_generico_con_estado_y_cuerpo() -> None:
    cliente = _cliente(lambda request: httpx.Response(500, text="error interno"))
    with pytest.raises(ApiError) as info:
        cliente.health()
    assert "500" in str(info.value)
    assert "error interno" in str(info.value)


def test_connect_error_lanza_unavailable_con_url_y_comando() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    cliente = _cliente(handler)
    with pytest.raises(ApiUnavailableError) as info:
        cliente.health()
    assert "http://test" in str(info.value)
    assert "uvicorn" in str(info.value)


def test_timeout_lanza_unavailable_con_url_y_comando() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    cliente = _cliente(handler)
    with pytest.raises(ApiUnavailableError) as info:
        cliente.health()
    assert "http://test" in str(info.value)
    assert "uvicorn" in str(info.value)


# --- Gráficos -----------------------------------------------------------------------------------


def _serie() -> dict:
    return {
        "item_id": "FOODS_3_090",
        "history": [{"date": "2016-05-01", "sales": 10}, {"date": "2016-05-02", "sales": 11}],
        "forecast": [
            {"date": "2016-05-03", "h": 1, "mean": 5.0, "lo_80": 2.0, "hi_80": 8.0, "order_qty": 7},
            {"date": "2016-05-04", "h": 2, "mean": 6.0, "lo_80": 3.0, "hi_80": 9.0, "order_qty": 8},
        ],
    }


def test_figura_prevision_trazas_y_valores() -> None:
    fig = figura_prevision(_serie())
    by_name = {trace.name: trace for trace in fig.data}
    assert {TRACE_HISTORIA, TRACE_MEDIA, TRACE_PEDIDO, TRACE_BANDA_ALTA, TRACE_BANDA_BAJA} <= set(
        by_name
    )

    assert list(by_name[TRACE_HISTORIA].y) == [10, 11]
    assert list(by_name[TRACE_MEDIA].y) == [5.0, 6.0]
    assert list(by_name[TRACE_PEDIDO].y) == [7, 8]

    # La banda usa exactamente lo_80 por abajo y hi_80 por arriba.
    assert list(by_name[TRACE_BANDA_BAJA].y) == [2.0, 3.0]
    assert list(by_name[TRACE_BANDA_ALTA].y) == [8.0, 9.0]

    # Línea vertical en el origen (último día de historia).
    assert fig.layout.shapes is not None and len(fig.layout.shapes) == 1
    assert fig.layout.shapes[0].x0 == "2016-05-02"


def test_figura_shap_orden_numero_y_factor() -> None:
    summary = [
        {"feature": "a", "mean_shap": 0.0, "mean_abs_shap": 1.0},
        {"feature": "b", "mean_shap": math.log(2), "mean_abs_shap": 3.0},
        {"feature": "c", "mean_shap": -0.5, "mean_abs_shap": 2.0},
    ]
    fig = figura_shap(summary, top_n=2)
    bar = fig.data[0]

    assert len(bar.y) == 2
    # top_n por mean_abs_shap: b (3,0) y c (2,0); invertidas para que la mayor quede arriba.
    assert list(bar.y) == ["c · ×0,61", "b · ×2,00"]
    # Colores por signo de mean_shap: b positiva (roja), c negativa (azul).
    assert list(bar.marker.color) == ["#1f77b4", "#d62728"]


def test_formato_espanol() -> None:
    assert format_es(1596.368, 1) == "1.596,4"
    assert format_es(2.0, 2) == "2,00"
    assert format_es(1234567.0, 0) == "1.234.567"
    assert format_euros(64652.0) == "64.652 €"


# --- Resumen ------------------------------------------------------------------------------------


def test_cargar_resumen_no_existe(tmp_path: Path) -> None:
    assert cargar_resumen(tmp_path / "no.json") is None


def test_filas_modelos_orden_y_formato() -> None:
    summary = {
        "models": [
            {
                "model": "A",
                "wape": {"mean": 0.3},
                "mae": {"mean": 1.1},
                "rmse": {"mean": 2.2},
                "cost_eur": {"mean": 100.0},
            },
            {
                "model": "B",
                "wape": {"mean": 0.2},
                "mae": {"mean": 1.0},
                "rmse": {"mean": 2.0},
                "cost_eur": {"mean": 50.0},
            },
        ]
    }
    headers, rows = filas_modelos(summary)
    assert headers == ["Modelo", "WAPE media", "MAE media", "RMSE media", "Coste medio"]
    assert rows[0] == ["B", "0,200", "1,000", "2,000", "50 €"]
    assert rows[1][0] == "A" and rows[1][4] == "100 €"


def test_figura_coste_incluye_pedido() -> None:
    summary = {
        "models": [
            {"model": "A", "cost_eur": {"mean": 100.0}},
            {"model": "B", "cost_eur": {"mean": 50.0}},
        ],
        "order_policy": {"model": "pedido τ_c", "cost_eur": {"mean": 40.0}},
    }
    fig = figura_coste(summary)
    assert list(fig.data[0].x) == ["B", "A", "pedido τ_c"]
    assert list(fig.data[0].y) == [50.0, 100.0, 40.0]


def test_textos_bootstrap() -> None:
    summary = {
        "bootstrap": [
            {
                "first": "A",
                "second": "B",
                "metric": "wape",
                "point": -0.023,
                "ci_low": -0.027,
                "ci_high": -0.019,
                "verdict": "mejora real",
            },
            {
                "first": "C",
                "second": "A",
                "metric": "eur",
                "point": 19854.0,
                "ci_low": 18646.0,
                "ci_high": 21098.0,
                "verdict": "mejora real",
            },
        ]
    }
    lines = textos_bootstrap(summary)
    assert "A − B" in lines[0] and "-0,023" in lines[0]
    assert "C − A" in lines[1] and "19.854 €" in lines[1]


# --- Interfaz (AppTest) -------------------------------------------------------------------------


def test_app_sin_api_muestra_error_y_no_hay_excepcion(monkeypatch) -> None:
    monkeypatch.setenv("DEMANDCAST_API_URL", "http://127.0.0.1:9")
    app_path = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
    at = AppTest.from_file(str(app_path), default_timeout=30).run()

    assert not at.exception
    mensajes = "\n".join(str(error.value) for error in at.error)
    assert "API" in mensajes
    assert "uvicorn" in mensajes


# --- Aislamiento --------------------------------------------------------------------------------


def test_demo_no_importa_dependencias_pesadas() -> None:
    code = (
        "import sys\n"
        "import demandcast.demo.cliente\n"
        "import demandcast.demo.graficos\n"
        "import demandcast.demo.resumen\n"
        "heavy = 'duckdb lightgbm shap mlflow demandcast.models demandcast.evaluation'.split()\n"
        "print(','.join(sorted(m for m in heavy if m in sys.modules)))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == ""
