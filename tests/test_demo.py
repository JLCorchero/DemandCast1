"""Pruebas de gráficos, resumen e interfaz de la demo (5.5).

Necesitan el extra `demo` (streamlit y plotly); se omiten si no está instalado. Las del cliente
HTTP (solo `httpx`) están en `test_demo_cliente.py`.
"""

import math
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

import streamlit as st  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

import demandcast.demo.cliente as cliente_mod  # noqa: E402
from demandcast.demo.graficos import (  # noqa: E402
    TRACE_BANDA_ALTA,
    TRACE_BANDA_BAJA,
    TRACE_HISTORIA,
    TRACE_MEDIA,
    TRACE_PEDIDO,
    figura_prevision,
    figura_shap,
)
from demandcast.demo.resumen import (  # noqa: E402
    cargar_resumen,
    figura_coste,
    filas_modelos,
    textos_bootstrap,
)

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


def test_figuras_usan_separadores_espanoles() -> None:
    """Las tres figuras configuran `separators=",."` (coma decimal, punto de millar)."""
    resumen = {
        "models": [{"model": "A", "cost_eur": {"mean": 100.0}}],
        "order_policy": {"model": "pedido τ_c", "cost_eur": {"mean": 40.0}},
    }
    for fig in (figura_prevision(_serie()), figura_shap([], top_n=1), figura_coste(resumen)):
        assert fig.layout.separators == ",."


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


def test_figura_coste_ordena_todo_y_distingue_el_pedido() -> None:
    summary = {
        "models": [
            {"model": "A", "cost_eur": {"mean": 100.0}},
            {"model": "B", "cost_eur": {"mean": 50.0}},
        ],
        "order_policy": {"model": "pedido τ_c", "cost_eur": {"mean": 40.0}},
    }
    fig = figura_coste(summary)
    bar = fig.data[0]

    # Las seis barras (2 modelos + pedido) ordenadas juntas por coste.
    assert list(bar.x) == ["pedido τ_c", "B", "A"]
    assert list(bar.y) == [40.0, 50.0, 100.0]
    # El pedido τ_c lleva otro color y cada barra, su valor en euros.
    assert list(bar.marker.color) == ["#d62728", "#1f77b4", "#1f77b4"]
    assert list(bar.text) == ["40 €", "50 €", "100 €"]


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


def _app_path() -> str:
    return str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def test_app_sin_api_muestra_error_y_no_hay_excepcion(monkeypatch) -> None:
    monkeypatch.setenv("DEMANDCAST_API_URL", "http://127.0.0.1:9")
    at = AppTest.from_file(_app_path(), default_timeout=30).run()

    assert not at.exception
    mensajes = "\n".join(str(error.value) for error in at.error)
    assert "API" in mensajes
    assert "uvicorn" in mensajes


def test_app_forecast_falla_muestra_error_sin_traza(monkeypatch) -> None:
    """Con /health y /series respondiendo pero /forecast fallando, se muestra el error y no hay
    excepción (la API puede caerse a mitad de sesión)."""

    class ClienteFake:
        base_url = "http://test"

        def health(self, timeout: float | None = None) -> dict:
            return {"model_version": "v", "origin": "2016-05-22", "n_series": 1}

        def series(self) -> dict:
            return {
                "n_series": 1,
                "series": [
                    {
                        "id": "FOODS_1_001_CA_1_evaluation",
                        "item_id": "FOODS_1_001",
                        "cat_id": "FOODS",
                        "days_since_last_sale": 0,
                        "warning": None,
                    }
                ],
            }

        def forecast(self, series_id: str, include_history: bool = True) -> dict:
            raise cliente_mod.ApiUnavailableError(
                "No se puede conectar con la API en http://test. "
                f"Arráncala con: {cliente_mod.API_COMMAND}."
            )

        def explain(self, series_id: str) -> dict:
            raise AssertionError("no debería llegar a /explain")

    monkeypatch.setattr(cliente_mod, "Cliente", ClienteFake)
    at = AppTest.from_file(_app_path(), default_timeout=30).run()

    assert not at.exception
    mensajes = "\n".join(str(error.value) for error in at.error)
    assert "API" in mensajes
    assert "uvicorn" in mensajes


def test_app_health_con_wake_timeout_y_series_sin_el(monkeypatch) -> None:
    """/health se pide con WAKE_TIMEOUT; /series (y el resto) con el timeout normal."""
    llamadas: list[tuple[str, float | None]] = []
    # Las cachés de la app persisten entre `AppTest` del mismo proceso: se vacían para que /health
    # llegue de verdad al cliente falso.
    st.cache_data.clear()
    st.cache_resource.clear()

    class ClienteFake:
        base_url = "http://test"

        def health(self, timeout: float | None = None) -> dict:
            llamadas.append(("health", timeout))
            return {"model_version": "v", "origin": "2016-05-22", "n_series": 0}

        def series(self) -> dict:
            llamadas.append(("series", None))
            return {"n_series": 0, "series": []}

    monkeypatch.setattr(cliente_mod, "Cliente", ClienteFake)
    at = AppTest.from_file(_app_path(), default_timeout=30).run()

    assert not at.exception
    assert llamadas[0] == ("health", cliente_mod.WAKE_TIMEOUT)
    assert ("series", None) in llamadas
    assert cliente_mod.WAKE_TIMEOUT == 60.0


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
