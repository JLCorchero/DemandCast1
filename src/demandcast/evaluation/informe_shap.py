"""Informe Markdown de SHAP del modelo de media (tarea 5.3).

Uso: uv run python -m demandcast.evaluation.informe_shap [--artifacts-dir DIR]

Lee SOLO los artefactos de la 5.2 (`artifacts/forecast/` por defecto: boosters, features del
futuro y metadata) —sin la base DuckDB, sin reentrenar y sin MLflow— y:
1. calcula las contribuciones φ de las 85.372 filas del futuro UNA sola vez con
   `shap_contributions` (TreeSHAP nativo de LightGBM, en escala log);
2. escribe `docs/resultados/shap.md` con 8 secciones;
3. guarda 5 PNG en `docs/resultados/shap/` (matplotlib, 150 ppp), construidos con
   `shap.Explanation` a partir de los φ YA calculados (solo la muestra de comprobación usa
   `shap.TreeExplainer`).

La librería `shap` (y matplotlib) se importan de forma perezosa: la función pura de la API
(`models/explicacion.py`) no depende de ellas.
"""

import argparse
import logging
import time
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from demandcast.evaluation.informe_comun import (
    format_number,
    format_share,
    markdown_table,
    report_path,
    write_markdown,
)
from demandcast.features.cargar_duckdb import PROJECT_ROOT
from demandcast.models.entrenamiento_final import DEFAULT_FINAL_OUT_DIR
from demandcast.models.explicacion import explain_from_artifacts, phi_frame, shap_contributions
from demandcast.models.inferencia import (
    MEAN_MODEL_FILE,
    METADATA_FILE,
    load_artifacts,
    predict_from_artifacts,
)
from demandcast.models.lightgbm_direct import (
    CATEGORICAL_COLUMNS,
    DIRECT_FEATURE_COLUMNS,
    _feature_matrix,
)

# Antes de importar shap/pyplot (se importan perezosamente): los gráficos se guardan sin ventana.
matplotlib.use("Agg")

RESULTS_DIR = PROJECT_ROOT / "docs" / "resultados"
SHAP_DIR = RESULTS_DIR / "shap"
DEFAULT_REPORT_PATH = report_path("shap")
REPORT_COMMAND = "uv run python -m demandcast.evaluation.informe_shap"
TRAINING_COMMAND = "uv run python -m demandcast.models.entrenamiento_final"

# Semilla y tamaños de las muestras fijas (las PNG se generan de forma reproducible).
SEED = 42
BEESWARM_SAMPLE = 5000
CHECK_SAMPLE = 1000
TOP_FEATURES = 15
DEPENDENCE_N_FEATURES = 3
DEPENDENCE_BINS = 5

# Las categorías de las que el informe muestra un ejemplo (encargo 5.3 §8). Si una no tiene
# series en los datos, se indica en vez de elegir un id.
EXAMPLE_CATEGORIES = ("FOODS", "HOBBIES")

# Definición ÚNICA de las familias (cubren las 26 features exactamente una vez; hay un test).
FEATURE_FAMILIES: dict[str, tuple[str, ...]] = {
    "Ventas hasta el origen": (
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
    ),
    "Identidad del producto": ("item_id", "dept_id", "cat_id"),
    "Calendario": ("wday", "month", "day_of_month", "week_of_year", "snap_ca"),
    "Eventos": ("is_event", "event_name_1", "event_type_1"),
    "Precio": ("sell_price", "price_change_pct", "price_rel_max"),
    "Antigüedad": ("days_since_launch",),
    "Horizonte": ("h",),
}

FEATURE_COLUMNS = list(DIRECT_FEATURE_COLUMNS)


def _mean_abs(contrib: pd.DataFrame) -> pd.Series:
    """Media de |φ| por feature (26), en el orden de `DIRECT_FEATURE_COLUMNS`."""
    return phi_frame(contrib).abs().mean()


def _global_shares(mean_abs: pd.Series) -> pd.Series:
    """Cuota (fracción) de la media de |φ| de cada feature: suman 1 (100 %)."""
    return mean_abs / mean_abs.sum()


def _family_shares(mean_abs: pd.Series) -> pd.Series:
    """Cuota (fracción) de la media de |φ| de cada familia: suman 1 (100 %)."""
    total = float(mean_abs.sum())
    return pd.Series(
        {
            family: float(mean_abs[list(features)].sum() / total)
            for family, features in FEATURE_FAMILIES.items()
        }
    )


def _sample_indices(n_rows: int, size: int) -> np.ndarray:
    """Índices de una muestra sin reemplazo, con la semilla fija (y `size` limitado a `n_rows`)."""
    rng = np.random.default_rng(SEED)
    return rng.choice(n_rows, size=min(size, n_rows), replace=False)


# --- Selección de ejemplos ---------------------------------------------------------------------


def pick_example_ids(
    forecast: pd.DataFrame, id_cat: pd.DataFrame, categories: Sequence[str]
) -> dict[str, str]:
    """El id con mayor Σ `mean` dentro de cada categoría de `categories` (solo las presentes).

    `forecast` lleva `[id, mean]` (salida de `predict_from_artifacts`); `id_cat`, `[id, cat_id]`.
    """
    sums = forecast.groupby("id")["mean"].sum()
    result: dict[str, str] = {}
    for category in categories:
        ids = id_cat.loc[id_cat["cat_id"] == category, "id"]
        if not ids.empty:
            result[category] = str(sums.loc[ids].idxmax())
    return result


# --- Secciones del informe ---------------------------------------------------------------------


def _comprobaciones_table(artifacts, contrib: pd.DataFrame, forecast: pd.DataFrame) -> str:
    """Sección 2: filas, series, aditividad y las dos comprobaciones frente a shap y a `mean`."""
    import shap

    n_rows = len(contrib)
    n_series = contrib["id"].nunique()

    phi_sum = phi_frame(contrib).sum(axis=1)
    additivity = float((contrib["base_value"] + phi_sum - contrib["raw_score"]).abs().max())

    idx = _sample_indices(n_rows, CHECK_SAMPLE)
    sample_rows = artifacts.future_rows.iloc[idx].reset_index(drop=True)
    features, _ = _feature_matrix(sample_rows, artifacts.categories)
    explainer = shap.TreeExplainer(artifacts.mean_booster)
    native_vs_shap = float(
        np.abs(explainer.shap_values(features) - phi_frame(contrib).iloc[idx].to_numpy()).max()
    )

    contrib_sorted = contrib.sort_values(["id", "date"], kind="stable")["raw_score"].to_numpy(
        dtype="float64"
    )
    exp_vs_mean = float(np.abs(np.exp(contrib_sorted) - forecast["mean"].to_numpy()).max())

    return markdown_table(
        ["Comprobación", "Valor"],
        [
            ["Filas del futuro (d_1942-d_1969)", format_number(n_rows, 0)],
            ["Series", format_number(n_series, 0)],
            ["Aditividad (máx. |base + Σφ − raw_score|)", f"{additivity:.3e}"],
            ["Nativo − shap.TreeExplainer (máx., 1.000 filas)", f"{native_vs_shap:.3e}"],
            ["exp(raw_score) − mean de predict_from_artifacts (máx.)", f"{exp_vs_mean:.3e}"],
        ],
    )


def _global_importance_table(contrib: pd.DataFrame, booster) -> tuple[str, float]:
    """Sección 3: las 26 features con media de |φ|, % del total, posición y posición por gain."""
    mean_abs = _mean_abs(contrib)
    total = float(mean_abs.sum())
    shares = _global_shares(mean_abs)

    gain = pd.Series(booster.feature_importance("gain"), index=FEATURE_COLUMNS)
    gain_position = gain.rank(ascending=False, method="min").astype(int)

    table = (
        pd.DataFrame(
            {
                "feature": FEATURE_COLUMNS,
                "mean_abs": mean_abs.to_numpy(),
                "share": shares.to_numpy(),
            }
        )
        .sort_values("mean_abs", ascending=False, kind="stable")
        .reset_index(drop=True)
    )
    table["position"] = table.index + 1
    table["gain_position"] = table["feature"].map(gain_position)

    rows = [
        [
            str(int(row.position)),
            row.feature,
            format_number(row.mean_abs, 3),
            format_share(row.share, 1),
            str(int(row.gain_position)),
        ]
        for row in table.itertuples()
    ]
    markdown = markdown_table(
        ["Posición (|φ|)", "Feature", "Media |φ|", "% del total", "Posición por gain"], rows
    )
    return markdown, total


def _families_table(mean_abs: pd.Series) -> tuple[str, float]:
    """Sección 4: cuota de la media de |φ| de cada familia, ordenada por cuota descendente."""
    total = float(mean_abs.sum())
    shares = _family_shares(mean_abs).sort_values(ascending=False, kind="stable")
    rows = [
        [family, str(len(FEATURE_FAMILIES[family])), format_share(share, 1)]
        for family, share in shares.items()
    ]
    return markdown_table(["Familia", "Features", "Cuota de la media de |φ|"], rows), total


def _category_top_features(contrib: pd.DataFrame, cat_id: pd.Series, category: str) -> str:
    """Sección 5: top 5 features por media de |φ| en una categoría."""
    mask = cat_id.to_numpy() == category
    mean_abs = phi_frame(contrib).loc[mask].abs().mean().sort_values(ascending=False, kind="stable")
    rows = [
        [str(position), feature, format_number(value, 3)]
        for position, (feature, value) in enumerate(mean_abs.head(5).items(), start=1)
    ]
    return markdown_table(["Posición", "Feature", "Media |φ|"], rows)


def _format_interval(interval: pd.Interval) -> str:
    """Intervalo de un quintil en formato español: `(0,286; 0,571]`."""
    left = format_number(interval.left, 3)
    right = format_number(interval.right, 3)
    if interval.closed == "right":
        return f"({left}; {right}]"
    if interval.closed == "left":
        return f"[{left}; {right})"
    return f"[{left}; {right}]"


def _dependence_bins(feature_values: np.ndarray, phi: np.ndarray) -> pd.DataFrame:
    """Sección 6: media de φ por tramo (quintiles, o por valor si hay ≤ 10 valores distintos)."""
    values = pd.Series(feature_values)
    if values.nunique() <= 10:
        frame = pd.DataFrame({"tramo": values.to_numpy(), "phi": phi})
        grouped = frame.groupby("tramo", sort=True)["phi"].agg(["mean", "count"]).reset_index()
        grouped["tramo"] = grouped["tramo"].map(lambda value: format_number(value, 3))
    else:
        try:
            bins = pd.qcut(values, DEPENDENCE_BINS, duplicates="drop")
        except ValueError:
            bins = pd.cut(values, DEPENDENCE_BINS)
        frame = pd.DataFrame({"tramo": bins, "phi": phi})
        grouped = (
            frame.groupby("tramo", observed=True, sort=True)["phi"]
            .agg(["mean", "count"])
            .reset_index()
        )
        grouped["tramo"] = grouped["tramo"].map(_format_interval)
    grouped["factor"] = np.exp(grouped["mean"])
    return grouped.rename(columns={"mean": "mean_phi", "count": "n_rows"})[
        ["tramo", "n_rows", "mean_phi", "factor"]
    ]


def _dependence_table(feature_values: np.ndarray, phi: np.ndarray) -> str:
    """Tabla de dependencia de una feature: tramo, nº de filas, media de φ y factor `exp`."""
    bins = _dependence_bins(feature_values, phi)
    rows = [
        [
            row.tramo,
            format_number(row.n_rows, 0),
            format_number(row.mean_phi, 3),
            format_number(row.factor, 3),
        ]
        for row in bins.itertuples()
    ]
    return markdown_table(["Tramo", "Nº de filas", "Media φ", "Factor exp"], rows)


def _item_id_section(
    contrib: pd.DataFrame, artifacts, forecast: pd.DataFrame, item_share: float
) -> str:
    """Sección 7: hechos con cifras sobre `item_id` (sin conclusiones redactadas)."""
    item_phi = (
        phi_frame(contrib).assign(id=contrib["id"].to_numpy()).groupby("id")["item_id"].mean()
    )
    facts = (
        artifacts.future_rows.groupby("id", sort=False)
        .agg(item_id=("item_id", "first"), mean_28=("mean_28", "first"))
        .join(item_phi.rename("item_shap"), on="id")
        .join(forecast.groupby("id")["mean"].mean().rename("media_prevista"), on="id")
    )
    n_positive = int((facts["item_shap"] > 0).sum())
    n_negative = int((facts["item_shap"] < 0).sum())

    top = facts.nlargest(5, "item_shap")
    bottom = facts.nsmallest(5, "item_shap")

    def products_table(frame: pd.DataFrame) -> str:
        rows = [
            [
                row.item_id,
                format_number(row.item_shap, 3),
                format_number(row.mean_28, 3),
                format_number(row.media_prevista, 3),
            ]
            for row in frame.itertuples()
        ]
        return markdown_table(["Producto", "Media φ de item_id", "mean_28", "Media prevista"], rows)

    parts = [
        f"Cuota de `item_id` en la media de |φ|: **{format_share(item_share, 1)}**.",
        "",
        f"Productos con φ medio de `item_id` > 0: **{format_number(n_positive, 0)}**; "
        f"con φ medio < 0: **{format_number(n_negative, 0)}**.",
        "",
        "Los 5 productos con mayor φ medio de `item_id`:",
        "",
        products_table(top),
        "",
        "Los 5 productos con menor φ medio de `item_id`:",
        "",
        products_table(bottom),
    ]
    return "\n".join(parts)


def _summary_table(summary: pd.DataFrame) -> str:
    """Las primeras filas del `summary` de una serie, en formato Markdown."""
    rows = [
        [
            row.feature,
            row.value,
            format_number(row.mean_shap, 3),
            format_number(row.factor, 3),
            format_number(row.mean_abs_shap, 3),
        ]
        for row in summary.itertuples()
    ]
    return markdown_table(["Feature", "Valor (h = 1)", "Media φ", "Factor exp", "Media |φ|"], rows)


def _examples_section(artifacts, examples: dict[str, str]) -> str:
    """Sección 8: las 8 primeras filas del `summary` de los ejemplos elegidos."""
    parts: list[str] = []
    for category in EXAMPLE_CATEGORIES:
        parts += [f"### {category}", ""]
        if category not in examples:
            parts += ["Sin series de esta categoría en los datos.", ""]
            continue
        series_id = examples[category]
        summary = explain_from_artifacts(artifacts, series_id).summary.head(8)
        parts += [
            f"Serie con mayor Σ `mean` de {category}: `{series_id}`.",
            "",
            "Las 8 primeras features de su `summary` (por media de |φ|):",
            "",
            _summary_table(summary),
            "",
        ]
    return "\n".join(parts)


def build_report(
    artifacts,
    contrib: pd.DataFrame,
    forecast: pd.DataFrame,
    examples: dict[str, str],
    generated_on: date,
) -> str:
    """Compone el informe completo en Markdown a partir de los φ ya calculados."""
    metadata = artifacts.metadata
    mean_abs = _mean_abs(contrib)
    importance, total = _global_importance_table(contrib, artifacts.mean_booster)
    families, _ = _families_table(mean_abs)

    top_numeric = (
        mean_abs[[f for f in FEATURE_COLUMNS if f not in CATEGORICAL_COLUMNS]]
        .sort_values(ascending=False, kind="stable")
        .head(DEPENDENCE_N_FEATURES)
    )
    dependence_parts = []
    for feature, _ in top_numeric.items():
        values = artifacts.future_rows[feature].to_numpy()
        phi = phi_frame(contrib)[feature].to_numpy()
        dependence_parts += [
            f"### {feature}",
            "",
            f"![Dependencia de {feature}](shap/dependencia_{feature}.png)",
            "",
            _dependence_table(values, phi),
            "",
        ]

    category_parts = []
    for category in ("FOODS", "HOUSEHOLD", "HOBBIES"):
        category_parts += [
            f"### {category}",
            "",
            _category_top_features(contrib, artifacts.future_rows["cat_id"], category),
            "",
        ]

    item_share = float(mean_abs["item_id"] / total)

    parts = [
        "# Explicación SHAP del modelo de media",
        "",
        "Explicación SHAP (TreeSHAP) del modelo de media final `lightgbm_direct` sobre las "
        "85.372 filas del futuro (d_1942-d_1969). Se genera a partir de los artefactos de "
        "`artifacts/forecast/` (boosters, features del futuro y `metadata.json`), sin la base "
        "DuckDB, sin reentrenar y sin MLflow. No se edita a mano.",
        "",
        f"- Fecha de generación: {generated_on.isoformat()}",
        f"- Para regenerarlo: `{REPORT_COMMAND}`. Si faltan los artefactos, ejecuta antes "
        f"`{TRAINING_COMMAND}`.",
        f"- `model_version`: {metadata['model_version']}",
        f"- Origen de `metadata.json`: {metadata['origin']} (d_1941)",
        "",
        "## Cómo leerlo",
        "",
        "- Los φ están en **escala log** (el modelo de media es Tweedie): `base_value + Σφ = "
        "log(media)` y `exp(raw_score)` es la media prevista. El `base_value` es la media del "
        "modelo sin features (en log).",
        "- El **factor** `exp(φ)` traduce cada φ a la escala de la previsión: p. ej. 0,85 "
        "significa «baja la previsión un 15 %».",
        "- SHAP explica el **modelo**, no causalidad: una feature puede tener φ alto por estar "
        "correlacionada con la causa real. Las features correlacionadas (`mean_7`/`mean_28`/"
        "`mean_56`) se reparten el mérito entre ellas.",
        "- Los φ explican el **modelo de media**, no los cuantiles ni el pedido de la 5.4.",
        "",
        "## Comprobaciones",
        "",
        _comprobaciones_table(artifacts, contrib, forecast),
        "",
        "## Importancia global",
        "",
        "Las 26 features por media de |φ|, su % del total y la posición según la ganancia "
        '(`booster.feature_importance("gain")`) para contrastar las dos.',
        "",
        importance,
        "",
        "## Por familia de features",
        "",
        "Cuota de la media de |φ| de cada familia. Cada feature pertenece a exactamente una.",
        "",
        families,
        "",
        "## Por categoría",
        "",
        "Top 5 features por media de |φ| en cada categoría.",
        "",
        *category_parts,
        "## Dependencia de las 3 features numéricas principales",
        "",
        "Media de φ por quintiles de la feature (o por valor si tiene ≤ 10 valores distintos).",
        "",
        *dependence_parts,
        "## `item_id` (¿memorización?)",
        "",
        _item_id_section(contrib, artifacts, forecast, item_share),
        "",
        "## Dos ejemplos por producto",
        "",
        _examples_section(artifacts, examples),
    ]
    return "\n".join(parts).rstrip() + "\n"


# --- Gráficos ----------------------------------------------------------------------------------


def _plot_data(artifacts, idx: np.ndarray) -> pd.DataFrame:
    """Feature values (con categóricas como `category`) para construir `shap.Explanation`."""
    data = artifacts.future_rows[FEATURE_COLUMNS].iloc[idx].reset_index(drop=True)
    for column in CATEGORICAL_COLUMNS:
        data[column] = data[column].astype("category")
    return data


def _save_figure(fig, path: Path) -> None:
    """Guarda la figura a 150 ppp sin metadatos de fecha/versión (bytes reproducibles)."""
    import matplotlib.pyplot as plt

    fig.savefig(
        path,
        dpi=150,
        bbox_inches="tight",
        metadata={"Software": None, "Date": None, "Creation Time": None},
    )
    plt.close(fig)


def _save_beeswarm(artifacts, contrib: pd.DataFrame, plots_dir: Path) -> Path:
    """`resumen.png`: beeswarm de las 15 principales sobre una muestra fija de 5.000 filas."""
    import matplotlib.pyplot as plt
    import shap

    idx = _sample_indices(len(contrib), BEESWARM_SAMPLE)
    explanation = shap.Explanation(
        values=phi_frame(contrib).iloc[idx].to_numpy(dtype="float64"),
        base_values=contrib["base_value"].iloc[idx].to_numpy(dtype="float64"),
        data=_plot_data(artifacts, idx),
        feature_names=FEATURE_COLUMNS,
    )
    np.random.seed(SEED)
    shap.plots.beeswarm(explanation, max_display=TOP_FEATURES, show=False)
    path = plots_dir / "resumen.png"
    _save_figure(plt.gcf(), path)
    return path


def _save_dependence(artifacts, contrib: pd.DataFrame, feature: str, plots_dir: Path) -> Path:
    """`dependencia_<feature>.png`: φ frente al valor de la feature."""
    import matplotlib.pyplot as plt
    import shap

    explanation = shap.Explanation(
        values=phi_frame(contrib).to_numpy(dtype="float64"),
        base_values=contrib["base_value"].to_numpy(dtype="float64"),
        data=_plot_data(artifacts, np.arange(len(contrib))),
        feature_names=FEATURE_COLUMNS,
    )
    shap.dependence_plot(
        feature,
        explanation.values,
        explanation.data.values,
        feature_names=explanation.feature_names,
        interaction_index=None,
        show=False,
    )
    path = plots_dir / f"dependencia_{feature}.png"
    _save_figure(plt.gcf(), path)
    return path


def _save_waterfall(artifacts, series_id: str, plots_dir: Path) -> Path:
    """`ejemplo_<id>.png`: waterfall del primer día (h = 1) de la serie."""
    import matplotlib.pyplot as plt
    import shap

    explanation = explain_from_artifacts(artifacts, series_id)
    first = explanation.daily.iloc[0]
    rows = artifacts.future_rows[artifacts.future_rows["id"] == series_id]
    h1 = rows[rows["h"] == 1].iloc[0]
    data = ["" if pd.isna(h1[feature]) else h1[feature] for feature in FEATURE_COLUMNS]

    row = shap.Explanation(
        values=phi_frame(explanation.daily).iloc[0].to_numpy(dtype="float64"),
        base_values=float(first["base_value"]),
        data=np.array(data, dtype=object),
        feature_names=FEATURE_COLUMNS,
    )
    shap.plots.waterfall(row, max_display=10, show=False)
    path = plots_dir / f"ejemplo_{series_id}.png"
    _save_figure(plt.gcf(), path)
    return path


def build_plots(
    artifacts, contrib: pd.DataFrame, examples: dict[str, str], plots_dir: Path
) -> list[Path]:
    """Genera los 5 PNG y devuelve sus rutas (resumen, 3 dependencias y 1 waterfall)."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    top_numeric = (
        _mean_abs(contrib)[[f for f in FEATURE_COLUMNS if f not in CATEGORICAL_COLUMNS]]
        .sort_values(ascending=False, kind="stable")
        .head(DEPENDENCE_N_FEATURES)
        .index.tolist()
    )
    waterfall_id = next(iter(examples.values()))
    paths = [_save_beeswarm(artifacts, contrib, plots_dir)]
    paths += [_save_dependence(artifacts, contrib, feature, plots_dir) for feature in top_numeric]
    paths += [_save_waterfall(artifacts, waterfall_id, plots_dir)]
    return paths


# --- Entrada -----------------------------------------------------------------------------------


def _missing_artifacts_message(artifacts_dir: Path) -> str:
    return (
        f"No se encuentran los artefactos en {artifacts_dir}. Ejecuta antes `{TRAINING_COMMAND}`."
    )


def main(
    argv: Sequence[str] | None = None,
    *,
    artifacts_dir: Path = DEFAULT_FINAL_OUT_DIR,
    output_path: Path = DEFAULT_REPORT_PATH,
    plots_dir: Path = SHAP_DIR,
) -> int:
    """Genera el informe y los PNG; código de salida 1 si faltan los artefactos."""
    parser = argparse.ArgumentParser(description="Informe SHAP del modelo de media (5.3).")
    parser.add_argument(
        "--artifacts-dir", help="Carpeta de artefactos (por defecto artifacts/forecast)."
    )
    args = parser.parse_args(argv)
    if args.artifacts_dir is not None:
        artifacts_dir = Path(args.artifacts_dir)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    if (
        not (Path(artifacts_dir) / MEAN_MODEL_FILE).is_file()
        or not (Path(artifacts_dir) / METADATA_FILE).is_file()
    ):
        logging.error("%s", _missing_artifacts_message(Path(artifacts_dir)))
        return 1

    total_started = time.perf_counter()

    started = time.perf_counter()
    artifacts = load_artifacts(artifacts_dir)
    logging.info("Artefactos cargados en %.1f s.", time.perf_counter() - started)

    started = time.perf_counter()
    contrib = shap_contributions(
        artifacts.mean_booster, artifacts.future_rows, artifacts.categories
    )
    logging.info("φ calculadas en %.1f s.", time.perf_counter() - started)

    started = time.perf_counter()
    forecast = predict_from_artifacts(artifacts)
    logging.info("Previsión en %.1f s.", time.perf_counter() - started)

    id_cat = artifacts.future_rows[["id", "cat_id"]].drop_duplicates()
    examples = pick_example_ids(forecast, id_cat, EXAMPLE_CATEGORIES)

    started = time.perf_counter()
    build_plots(artifacts, contrib, examples, plots_dir)
    logging.info("PNG en %.1f s.", time.perf_counter() - started)

    started = time.perf_counter()
    report = build_report(artifacts, contrib, forecast, examples, date.today())
    write_markdown(output_path, report)
    logging.info("Informe escrito en %s (%.1f s).", output_path, time.perf_counter() - started)

    logging.info("Total: %.0f s.", time.perf_counter() - total_started)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
