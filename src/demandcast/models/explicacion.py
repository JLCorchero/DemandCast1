"""Explicación SHAP del modelo de media con el TreeSHAP nativo de LightGBM (tarea 5.3).

La función pura `shap_contributions` calcula las contribuciones φ con
`booster.predict(X, pred_contrib=True)` (mismo TreeSHAP exacto que la librería `shap`, pero sin
dependencias nuevas: la API de la 5.4 solo necesita numpy, pandas y lightgbm). La librería `shap`
se usa únicamente en el informe (`evaluation/informe_shap.py`) para los gráficos y para comprobar
que coincide con la nativa; **nunca** se importa aquí.

Escala y significado (importante para leer los números):
- El modelo de media es Tweedie, así que `booster.predict(X, raw_score=True)` es el **logaritmo
  natural** de la media y `exp(raw_score) = booster.predict(X)` exacto. Los φ se calculan y se
  agregan en esa **escala log**, que es aditiva y exacta: `base_value + Σφ = raw_score`.
- `base_value` es el valor base (la media del modelo sin features, en log). El **factor**
  multiplicativo `exp(φ)` traduce cada φ a la escala de la previsión: p. ej. `exp(φ) = 0,85`
  significa que esa feature, en esa fila, «baja la previsión un 15 %».
- Los φ explican el **modelo de media** (`mean_model`), no los cuantiles ni el pedido de la 5.4.

Formato de `shap_contributions` (y de `ProductExplanation.daily`): una fila por día del futuro, en
el orden de `rows`, con las columnas:

    id, date, h, base_value, <una columna `phi_<feature>` por feature>, raw_score

Cada feature `f` de `DIRECT_FEATURE_COLUMNS` aporta una columna `phi_f` (p. ej. `phi_h`,
`phi_mean_28`); así no hay colisiones con la clave `h`. Para acceder a las φ de forma limpia se
usa `phi_frame`, que devuelve las 26 columnas φ con los nombres limpios de `DIRECT_FEATURE_COLUMNS`
(sin el prefijo y sin las claves).
"""

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from demandcast.models.inferencia import ForecastArtifacts
from demandcast.models.lightgbm_direct import DIRECT_FEATURE_COLUMNS, _feature_matrix

# Tolerancia de aditividad: |base + Σφ − raw_score| debe ser nula salvo error de coma flotante.
ADDITIVITY_TOLERANCE = 1e-6


def phi_column(feature: str) -> str:
    """Nombre de la columna φ de una feature: `phi_<feature>`."""
    return f"phi_{feature}"


def phi_frame(contrib: pd.DataFrame) -> pd.DataFrame:
    """Las 26 columnas φ de `shap_contributions`, con los nombres de `DIRECT_FEATURE_COLUMNS`.

    `contrib` lleva las claves `id, date, h, base_value` delante, una columna `phi_<feature>` por
    feature y `raw_score` detrás; esta vista selecciona por nombre las columnas φ y les devuelve el
    nombre limpio de la feature.
    """
    return contrib[[phi_column(feature) for feature in DIRECT_FEATURE_COLUMNS]].rename(
        columns={phi_column(feature): feature for feature in DIRECT_FEATURE_COLUMNS}
    )


def shap_contributions(
    booster: lgb.Booster, rows: pd.DataFrame, categories: dict[str, pd.Index]
) -> pd.DataFrame:
    """Contribuciones SHAP (φ) de las filas `rows` para el booster de media, en escala log.

    Construye la matriz de features con `_feature_matrix(rows, categories)` —las categóricas se
    alinean **siempre** con las del entrenamiento, nunca con las de `rows`— y devuelve una tabla
    ancha, en el orden de `rows`, con columnas `id, date, h, base_value`, una columna
    `phi_<feature>` por feature y `raw_score`.

    Comprueba la aditividad `|base_value + Σφ − raw_score| ≤ 1e-6` y lanza `ValueError` si no se
    cumple (indicaría un booster que no es de media/Tweedie o features desalineadas).
    """
    features, _ = _feature_matrix(rows, categories)
    # (n, n_features + 1): una columna φ por feature, en el orden de `features`, y la última es
    # el valor base. Para el modelo de media Tweedie, base + Σφ = raw_score = log(media).
    contrib = booster.predict(features, pred_contrib=True)
    phi = contrib[:, :-1]
    base_value = contrib[:, -1]
    raw_score = booster.predict(features, raw_score=True)

    residue = np.abs(base_value + phi.sum(axis=1) - raw_score)
    if float(residue.max()) > ADDITIVITY_TOLERANCE:
        raise ValueError(
            "La aditividad de SHAP falla: |base_value + Σφ − raw_score| = "
            f"{residue.max():.3e} (> {ADDITIVITY_TOLERANCE})."
        )

    keys = pd.DataFrame(
        {
            "id": rows["id"].to_numpy(),
            "date": rows["date"].to_numpy(),
            "h": rows["h"].to_numpy(),
            "base_value": base_value,
        }
    )
    features_phi = pd.DataFrame(
        phi, columns=[phi_column(feature) for feature in DIRECT_FEATURE_COLUMNS]
    )
    result = pd.concat([keys, features_phi], axis=1)
    result["raw_score"] = raw_score
    return result


def _feature_value_as_text(value: object) -> str:
    """Valor de una feature en h = 1 como texto para mostrar: NaN → "", si no `str(value)`."""
    if pd.isna(value):
        return ""
    return str(value)


def _summarize_series(daily: pd.DataFrame, series_rows: pd.DataFrame) -> pd.DataFrame:
    """Resumen por feature de una serie: media de φ, factor `exp`, media de |φ| y valor en h = 1.

    `daily` y `series_rows` están alineados por filas (mismo orden). Se devuelve una fila por
    feature, ordenada por `mean_abs_shap` descendente.
    """
    phi = phi_frame(daily)
    h1 = series_rows[series_rows["h"] == 1].iloc[0]
    records = []
    for feature in DIRECT_FEATURE_COLUMNS:
        mean_shap = float(phi[feature].mean())
        records.append(
            {
                "feature": feature,
                "value": _feature_value_as_text(h1[feature]),
                "mean_shap": mean_shap,
                "factor": float(np.exp(mean_shap)),
                "mean_abs_shap": float(phi[feature].abs().mean()),
            }
        )
    summary = pd.DataFrame(records)
    return summary.sort_values("mean_abs_shap", ascending=False, kind="stable").reset_index(
        drop=True
    )


@dataclass
class ProductExplanation:
    """Explicación SHAP de una serie completa (28 días del futuro), en escala log.

    - `mean_forecast` es la suma de la media prevista en los 28 días (coincide con Σ `mean` de
      `predict_from_artifacts` para esa serie).
    - `daily` es la tabla de `shap_contributions` de sus 28 filas, ordenada por `date`.
    - `summary` tiene una fila por feature (`feature, value, mean_shap, factor, mean_abs_shap`),
      ordenada por `mean_abs_shap` descendente.
    """

    series_id: str
    base_value: float
    mean_forecast: float
    daily: pd.DataFrame
    summary: pd.DataFrame


def explain_from_artifacts(artifacts: ForecastArtifacts, series_id: str) -> ProductExplanation:
    """Explicación SHAP de una serie completa a partir de los artefactos de la 5.2.

    Un `series_id` desconocido → `ValueError` con el mismo criterio que `predict_from_artifacts`
    (la 5.4 lo convertirá en 404).
    """
    rows = artifacts.future_rows
    if series_id not in set(rows["id"]):
        raise ValueError(f"Serie desconocida: {series_id}.")

    series_rows = rows[rows["id"] == series_id]
    daily = shap_contributions(artifacts.mean_booster, series_rows, artifacts.categories)
    daily = daily.sort_values("date", kind="stable").reset_index(drop=True)

    # Σ de la media en los 28 días: exp(raw_score) recortado a ≥ 0, como predict_from_artifacts.
    mean_forecast = float(
        np.clip(np.exp(daily["raw_score"].to_numpy(dtype="float64")), 0.0, None).sum()
    )

    return ProductExplanation(
        series_id=series_id,
        base_value=float(daily["base_value"].iloc[0]),
        mean_forecast=mean_forecast,
        daily=daily,
        summary=_summarize_series(daily, series_rows),
    )
