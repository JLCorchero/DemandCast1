"""Posproceso, calibración conformal (CQR) y métricas de intervalos y pedidos por cuantil (4.3).

Decisiones aprobadas I1-I6 (2026-11-22). Cuantiles de los modelos (7 por fila):
- intervalo 80 % = (0,10; 0,90) e intervalo 95 % = (0,025; 0,975) (I2);
- cuantil de pedido de cada categoría (I4): τ_c = margen_c / (margen_c + tasa_c), el cociente
  crítico del vendedor de periódicos, calculado SIEMPRE a partir de `coste.py`.

Posproceso (revisado el 2026-11-22: floor/ceil inflaba la cobertura y dejaba CQR inerte):
1. recorte a ≥ 0 (valores < `ZERO_TOLERANCE` → 0) y reordenación (se ordenan los 7
   valores: los cuantiles no se cruzan);
2. calibración CQR por categoría sobre valores CONTINUOS. La ventana con origen O se calibra con
   las previsiones de la ventana ANTERIOR (origen O − 28; sus objetivos caen en O − 27 … O, todos
   ≤ O: sin fuga):
   - intervalo de nivel 1 − α: E = max(lo − y, y − hi), Q̂ = el ⌈(n+1)(1−α)⌉-ésimo menor E de la
     categoría; calibrado = [lo − Q̂, hi + Q̂], recorte a ≥ 0 y, si queda lo > hi, ambos
     = (lo + hi) / 2 (sin redondear). Es la cifra principal;
   - pedido de cuantil τ_c: E = y − q, Q̂ = el ⌈(n+1)τ_c⌉-ésimo menor E; pedido = max(q + Q̂, 0);
3. enteros, DESPUÉS de calibrar: intervalo "operativo" = floor/ceil del intervalo calibrado, y
   pedido redondeado con la regla (`ceil` o al más cercano, `floor(x + 0,5)`) que da menor coste
   C3 en la ventana de calibración W0, nunca en las evaluadas.

CQR supone intercambiabilidad, que en series temporales no se cumple: aquí es una corrección
empírica, y por eso la cobertura se mide fuera de la calibración (en la ventana evaluada).
La métrica pinball usa el cuantil reordenado, sin redondear ni calibrar.
"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType

import numpy as np
import pandas as pd

from demandcast.evaluation import coste
from demandcast.evaluation.backtesting import BACKTEST_WINDOWS, BacktestWindow
from demandcast.evaluation.coste import daily_cost
from demandcast.evaluation.fechas import normalize_dates

# nivel nominal -> (cuantil inferior, cuantil superior)
INTERVAL_LEVELS: dict[float, tuple[float, float]] = {0.80: (0.10, 0.90), 0.95: (0.025, 0.975)}
# Ventana solo de calibración: precede a W1 (origen de W1 − 28); NO se evalúa.
_first_origin_number = int(BACKTEST_WINDOWS[0].origin_d.removeprefix("d_"))
CALIBRATION_WINDOW = BacktestWindow(name="W0", origin_d=f"d_{_first_origin_number - 28}")
WINDOWS_WITH_CALIBRATION = (CALIBRATION_WINDOW, *BACKTEST_WINDOWS)


def order_quantiles(cost_module: ModuleType = coste) -> dict[str, float]:
    """τ_c = margen / (margen + tasa) por categoría, desde `STOCKOUT_MARGIN` y `OVERSTOCK_RATE`."""
    margins = cost_module.STOCKOUT_MARGIN
    rates = cost_module.OVERSTOCK_RATE
    if set(margins) != set(rates):
        raise ValueError("Margen y tasa de sobrestock deben cubrir las mismas categorías.")
    # Se redondea a 12 decimales para que 0,3 / (0,3 + 0,1) sea 0,75 y no 0,7499999999999999.
    return {
        category: round(margins[category] / (margins[category] + rates[category]), 12)
        for category in margins
    }


def all_quantiles(cost_module: ModuleType = coste) -> tuple[float, ...]:
    """Los 7 cuantiles a entrenar, de menor a mayor (4 de intervalo + 3 de pedido)."""
    interval = [q for pair in INTERVAL_LEVELS.values() for q in pair]
    return tuple(sorted(set(interval) | set(order_quantiles(cost_module).values())))


def quantile_column(quantile: float) -> str:
    """Nombre de la columna de un cuantil en las tablas anchas."""
    return f"q_{quantile!r}"


# --- Posproceso ------------------------------------------------------------------------------


# LightGBM devuelve a veces ≈ 1e-22 donde el cuantil es 0 (series sin ventas): con ese valor una
# venta 0 queda "fuera" del intervalo (0 < 1e-22). Por debajo de esta tolerancia, el cuantil es 0.
ZERO_TOLERANCE = 1e-6


def _clip_to_zero(values: np.ndarray) -> np.ndarray:
    """Recorta a ≥ 0 y manda a 0 los valores menores que `ZERO_TOLERANCE`."""
    clipped = np.clip(np.asarray(values, dtype=float), 0.0, None)
    return np.where(clipped < ZERO_TOLERANCE, 0.0, clipped)


def rearrange(wide: pd.DataFrame) -> pd.DataFrame:
    """Recorta a ≥ 0 (valores < `ZERO_TOLERANCE` → 0) y ordena cada fila (rearrangement monótono).

    `wide` tiene una columna por cuantil; las columnas se asignan en orden creciente de cuantil.
    """
    columns = sorted(wide.columns)
    values = np.sort(_clip_to_zero(wide[columns].to_numpy(dtype=float)), axis=1)
    return pd.DataFrame(values, index=wide.index, columns=columns)


def count_crossings(wide: pd.DataFrame) -> int:
    """Filas con algún cruce de cuantiles (tras recortar y antes de reordenar)."""
    columns = sorted(wide.columns)
    clipped = _clip_to_zero(wide[columns].to_numpy(dtype=float))
    return int((np.diff(clipped, axis=1) < 0).any(axis=1).sum())


def round_bounds(lower: np.ndarray, upper: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Límite inferior → floor y superior → ceil (un valor ya entero no cambia)."""
    return np.floor(np.asarray(lower, dtype=float)), np.ceil(np.asarray(upper, dtype=float))


# --- Calibración conformal -------------------------------------------------------------------


def conformal_rank(n: int, level: float) -> int:
    """Posición ⌈(n+1)·level⌉ (con tolerancia para el ruido de coma flotante)."""
    return math.ceil(round((n + 1) * level, 9))


def conformal_offset(scores: np.ndarray, level: float) -> float:
    """Q̂ = el ⌈(n+1)·level⌉-ésimo menor valor de `scores` (ValueError si no hay suficientes)."""
    ordered = np.sort(np.asarray(scores, dtype=float))
    n = len(ordered)
    if n == 0:
        raise ValueError("No hay puntuaciones de calibración.")
    rank = conformal_rank(n, level)
    if rank > n:
        raise ValueError(
            f"Calibración insuficiente: con n = {n} y nivel {level} hace falta el puesto {rank}."
        )
    return float(ordered[rank - 1])


def check_calibration_dates(calibration: pd.DataFrame, origin: pd.Timestamp) -> None:
    """Fuga: ninguna fecha de calibración puede pasar del origen de la ventana evaluada."""
    last = pd.to_datetime(calibration["date"]).max()
    if last > pd.Timestamp(origin):
        raise ValueError(
            f"Fuga temporal en la calibración: hay fechas hasta {last.date()}, "
            f"posteriores al origen {pd.Timestamp(origin).date()}."
        )


def _offsets_by_category(
    scores: pd.Series, categories: pd.Series, level_by_category: Mapping[str, float]
) -> dict[str, float]:
    """Q̂ por categoría con el nivel de cada una."""
    offsets = {}
    for category, group in scores.groupby(categories, sort=True):
        offsets[str(category)] = conformal_offset(group.to_numpy(), level_by_category[category])
    return offsets


def _require_categories(target: pd.DataFrame, offsets: Mapping[str, float]) -> None:
    unknown = sorted(set(target["cat_id"].unique()) - set(offsets))
    if unknown:
        raise ValueError(f"Categorías sin calibración: {unknown}.")


def interval_offsets(
    calibration: pd.DataFrame, level: float, origin: pd.Timestamp
) -> dict[str, float]:
    """Q̂ del intervalo por categoría: errores E = max(lo − y, y − hi) y conformal de nivel.

    `calibration`: [cat_id, date, lo, hi, sales]. Comprueba la no-fuga contra `origin`.
    """
    check_calibration_dates(calibration, origin)
    scores = np.maximum(
        calibration["lo"] - calibration["sales"], calibration["sales"] - calibration["hi"]
    )
    return _offsets_by_category(
        scores, calibration["cat_id"], dict.fromkeys(calibration["cat_id"].unique(), level)
    )


def apply_interval_offsets(
    target: pd.DataFrame, offsets: Mapping[str, float]
) -> tuple[pd.DataFrame, int]:
    """Aplica los Q̂ guardados a `target`: [lo − Q̂, hi + Q̂] recortado a ≥ 0 y corregido.

    `target`: [cat_id, lo, hi]. Si tras recortar queda lo > hi, ambos pasan a (lo + hi) / 2
    (sin redondear). Devuelve (target con lo/hi calibrados, nº de intervalos corregidos).
    """
    _require_categories(target, offsets)
    shift = target["cat_id"].map(offsets)
    lower = np.clip(target["lo"] - shift, 0.0, None)
    upper = np.clip(target["hi"] + shift, 0.0, None)
    inverted = lower > upper
    middle = (lower + upper) / 2
    result = target.copy()
    result["lo"] = np.where(inverted, middle, lower)
    result["hi"] = np.where(inverted, middle, upper)
    return result, int(inverted.sum())


def calibrate_interval(
    calibration: pd.DataFrame, target: pd.DataFrame, level: float, origin: pd.Timestamp
) -> tuple[pd.DataFrame, dict[str, float], int]:
    """CQR de un intervalo, por categoría.

    `calibration`: [cat_id, date, lo, hi, sales] (previsiones continuas de la ventana anterior
    y sus reales). `target`: [cat_id, lo, hi]. Devuelve (target con lo/hi
    calibrados, Q̂ por categoría, nº de intervalos con lo > hi que hubo que corregir).
    """
    offsets = interval_offsets(calibration, level, origin)
    calibrated, inverted = apply_interval_offsets(target, offsets)
    return calibrated, offsets, inverted


def order_offsets(
    calibration: pd.DataFrame,
    tau_by_category: Mapping[str, float],
    origin: pd.Timestamp,
) -> dict[str, float]:
    """Q̂ del pedido por categoría: errores E = y − q y conformal de nivel τ_c.

    `calibration`: [cat_id, date, order, sales]. Comprueba la no-fuga contra `origin`.
    """
    check_calibration_dates(calibration, origin)
    scores = calibration["sales"] - calibration["order"]
    return _offsets_by_category(scores, calibration["cat_id"], tau_by_category)


def apply_order_offsets(target: pd.DataFrame, offsets: Mapping[str, float]) -> pd.Series:
    """Aplica los Q̂ guardados al pedido de `target`: max(order + Q̂, 0), por categoría.

    `target`: [cat_id, order]. Devuelve el pedido calibrado continuo, alineado con `target`.
    """
    _require_categories(target, offsets)
    return np.clip(target["order"] + target["cat_id"].map(offsets), 0.0, None)


def calibrate_order(
    calibration: pd.DataFrame,
    target: pd.DataFrame,
    tau_by_category: Mapping[str, float],
    origin: pd.Timestamp,
) -> tuple[pd.Series, dict[str, float]]:
    """CQR del pedido de cuantil τ_c, por categoría.

    `calibration`: [cat_id, date, order, sales]; `target`: [cat_id, order]. Devuelve el pedido
    calibrado max(q + Q̂, 0) (alineado con `target`) y Q̂ por categoría.
    """
    offsets = order_offsets(calibration, tau_by_category, origin)
    return apply_order_offsets(target, offsets), offsets


# --- Redondeo del pedido: regla elegida en la ventana de calibración -------------------------

ROUNDING_RULES = ("ceil", "nearest")


def round_order(values: np.ndarray, rule: str) -> np.ndarray:
    """Redondea el pedido: `ceil` o al más cercano con `floor(x + 0,5)` (2,5 → 3, no al par)."""
    values = np.asarray(values, dtype=float)
    if rule == "ceil":
        return np.ceil(values)
    if rule == "nearest":
        return np.floor(values + 0.5)
    raise ValueError(f"Regla de redondeo desconocida: {rule!r} (válidas: {ROUNDING_RULES}).")


def choose_rounding_rule(
    rows: pd.DataFrame, cost_module: ModuleType = coste
) -> tuple[str, pd.DataFrame]:
    """Regla de menor coste C3 sobre las filas de calibración (W0), nunca sobre las evaluadas.

    `rows`: [id, date, cat_id, sales, sell_price, order_q] con el pedido CONTINUO sin calibrar.
    Devuelve (regla, tabla [rule, cost]); a igualdad de coste gana `ceil` (la primera de la lista).
    """
    records = []
    for rule in ROUNDING_RULES:
        priced = daily_cost(
            rows.assign(forecast=round_order(rows["order_q"], rule)),
            cost_module.STOCKOUT_MARGIN,
            cost_module.OVERSTOCK_RATE,
        )
        records.append({"rule": rule, "cost": float(priced["cost"].sum())})
    table = pd.DataFrame(records)
    return str(table.loc[table["cost"].idxmin(), "rule"]), table


# --- Métricas --------------------------------------------------------------------------------


def coverage(sales: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    """Proporción de reales con lo ≤ y ≤ hi (los extremos cuentan como dentro)."""
    sales = np.asarray(sales, dtype=float)
    return float(np.mean((np.asarray(lower) <= sales) & (sales <= np.asarray(upper))))


def mean_width(lower: np.ndarray, upper: np.ndarray) -> float:
    """Ancho medio hi − lo."""
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def pinball_loss(sales: np.ndarray, forecast: np.ndarray, tau: float) -> np.ndarray:
    """L_τ(y, q) = max(τ(y − q), (τ − 1)(y − q)) elemento a elemento."""
    error = np.asarray(sales, dtype=float) - np.asarray(forecast, dtype=float)
    return np.maximum(tau * error, (tau - 1.0) * error)


# --- Canal completo: cuantiles brutos -> filas evaluadas ------------------------------------


@dataclass
class Evaluation:
    """Resultado de `build_evaluation` para un modelo."""

    rows: pd.DataFrame  # filas evaluadas (W1..W4) con cuantiles, intervalos y pedidos
    offsets: pd.DataFrame  # [backtest_window, kind, param, cat_id, q_hat, n_cal]
    corrections: pd.DataFrame  # [backtest_window, level, n_inverted]
    crossings: pd.DataFrame  # [backtest_window, n_crossings, n_rows] antes de reordenar
    rounding_rule: str  # regla del pedido, elegida con W0
    rounding_costs: pd.DataFrame  # [rule, cost] de W0


def _lo_hi_columns(level: float, stage: str) -> tuple[str, str]:
    """Columnas del intervalo: `raw` (continuo), `cal` (continuo con CQR) u `op` (entero)."""
    suffix = f"{round(level * 100)}"
    return f"lo_{stage}_{suffix}", f"hi_{stage}_{suffix}"


def _wide_for_window(raw: pd.DataFrame, quantiles: tuple[float, ...]) -> tuple[pd.DataFrame, int]:
    """Tabla ancha de una ventana, con los cuantiles reordenados y los cruces antes de ordenar."""
    wide = raw.pivot(index=["id", "date"], columns="quantile", values="value")
    missing = [q for q in quantiles if q not in wide.columns]
    if missing or wide[list(quantiles)].isna().any().any():
        raise ValueError(f"Faltan cuantiles en las previsiones (esperados {list(quantiles)}).")
    wide = wide[list(quantiles)]
    crossings = count_crossings(wide)
    ordered = rearrange(wide)
    ordered.columns = [quantile_column(q) for q in ordered.columns]
    return ordered.reset_index(), crossings


def _process_window(
    wide: pd.DataFrame, actuals: pd.DataFrame, tau_by_category: Mapping[str, float]
) -> pd.DataFrame:
    """Une la ventana con sus reales (D6 estricto) y saca intervalos y pedido continuos."""
    merged = actuals.merge(wide, on=["id", "date"], how="left", indicator=True, validate="1:1")
    lacking = int((merged["_merge"] == "left_only").sum())
    if lacking:
        raise ValueError(f"{lacking} reales sin previsión de cuantiles (D6).")
    merged = merged.drop(columns="_merge")
    for level, (low, high) in INTERVAL_LEVELS.items():
        lo_name, hi_name = _lo_hi_columns(level, "raw")
        merged[lo_name] = merged[quantile_column(low)].to_numpy()
        merged[hi_name] = merged[quantile_column(high)].to_numpy()
    order = np.empty(len(merged))
    for category, tau in tau_by_category.items():
        mask = (merged["cat_id"] == category).to_numpy()
        order[mask] = merged.loc[mask, quantile_column(tau)].to_numpy()
    unknown = ~merged["cat_id"].isin(list(tau_by_category))
    if unknown.any():
        raise ValueError(
            f"Categorías sin cuantil de pedido: {sorted(merged.loc[unknown, 'cat_id'].unique())}."
        )
    merged["order_q"] = order  # pedido continuo sin calibrar
    return merged


def build_evaluation(
    raw: pd.DataFrame,
    actuals: pd.DataFrame,
    origins: Mapping[str, pd.Timestamp],
    cost_module: ModuleType = coste,
    tau_by_category: Mapping[str, float] | None = None,
    rounding_rule: str | None = None,
) -> Evaluation:
    """De cuantiles brutos a filas evaluadas con intervalos y pedidos, sin y con CQR.

    `raw`: [backtest_window, id, date, quantile, value] de UN modelo con todas las ventanas de
    `origins` (la primera solo calibra). `actuals`: [backtest_window, id, date, sales, cat_id, ...]
    con los reales de cada ventana (D6: todo real debe tener los 7 cuantiles). Cada ventana, salvo
    la primera, se calibra con las previsiones de la anterior.

    Por defecto el cuantil de pedido de cada categoría es τ_c (`order_quantiles`) y la regla de
    redondeo se elige con W0. Dos parámetros opcionales fuerzan ambas cosas (barrido de políticas
    de la 6.2d); sin ellos el resultado es idéntico al de siempre:
    - `tau_by_category`: nivel de pedido por categoría; cada nivel debe ser uno de los cuantiles
      entrenados (`all_quantiles`), si no `ValueError`.
    - `rounding_rule`: regla de `ROUNDING_RULES` ya decidida (no se vuelve a elegir con W0); en
      ese caso `rounding_costs` queda vacío (columnas `rule`, `cost`) porque no se compara nada.
    """
    quantiles = all_quantiles(cost_module)
    if tau_by_category is None:
        tau_by_category = order_quantiles(cost_module)
    else:
        tau_by_category = dict(tau_by_category)
        untrained = sorted({tau for tau in tau_by_category.values() if tau not in quantiles})
        if untrained:
            raise ValueError(
                f"Cuantiles de pedido no entrenados: {untrained} (entrenados: {list(quantiles)})."
            )
    if rounding_rule is not None and rounding_rule not in ROUNDING_RULES:
        raise ValueError(
            f"Regla de redondeo desconocida: {rounding_rule!r} (válidas: {ROUNDING_RULES})."
        )
    windows = list(origins)
    if len(windows) < 2:
        raise ValueError("Hacen falta al menos dos ventanas: una de calibración y una evaluada.")
    raw = normalize_dates(raw)
    actuals = normalize_dates(actuals)

    processed: dict[str, pd.DataFrame] = {}
    crossings = []
    for name in windows:
        window_actuals = actuals[actuals["backtest_window"] == name].drop(columns="backtest_window")
        window_raw = raw[raw["backtest_window"] == name]
        wide, n_crossings = _wide_for_window(window_raw, quantiles)
        crossings.append({"backtest_window": name, "n_crossings": n_crossings, "n_rows": len(wide)})
        processed[name] = _process_window(wide, window_actuals, tau_by_category)

    # La regla de redondeo del pedido se elige SOLO con la ventana de calibración (W0).
    if rounding_rule is None:
        rounding_rule, rounding_costs = choose_rounding_rule(processed[windows[0]], cost_module)
    else:
        rounding_costs = pd.DataFrame({"rule": [], "cost": []})

    evaluated, offset_rows, correction_rows = [], [], []
    for previous, name in zip(windows[:-1], windows[1:], strict=True):
        calibration, frame = processed[previous], processed[name].copy()
        origin = pd.Timestamp(origins[name])
        for level in INTERVAL_LEVELS:
            raw_lo, raw_hi = _lo_hi_columns(level, "raw")
            cal_lo, cal_hi = _lo_hi_columns(level, "cal")
            op_lo, op_hi = _lo_hi_columns(level, "op")
            calibrated, offsets, n_inverted = calibrate_interval(
                calibration.rename(columns={raw_lo: "lo", raw_hi: "hi"})[
                    ["cat_id", "date", "lo", "hi", "sales"]
                ],
                frame.rename(columns={raw_lo: "lo", raw_hi: "hi"})[["cat_id", "lo", "hi"]],
                level,
                origin,
            )
            frame[cal_lo], frame[cal_hi] = calibrated["lo"].to_numpy(), calibrated["hi"].to_numpy()
            # Intervalo entero "operativo": floor/ceil del intervalo ya calibrado.
            frame[op_lo], frame[op_hi] = round_bounds(
                frame[cal_lo].to_numpy(), frame[cal_hi].to_numpy()
            )
            correction_rows.append(
                {"backtest_window": name, "level": level, "n_inverted": n_inverted}
            )
            offset_rows += [
                {
                    "backtest_window": name,
                    "kind": "interval",
                    "param": level,
                    "cat_id": category,
                    "q_hat": q_hat,
                    "n_cal": int((calibration["cat_id"] == category).sum()),
                }
                for category, q_hat in offsets.items()
            ]
        order, offsets = calibrate_order(
            calibration.rename(columns={"order_q": "order"})[["cat_id", "date", "order", "sales"]],
            frame.rename(columns={"order_q": "order"})[["cat_id", "order"]],
            tau_by_category,
            origin,
        )
        frame["order_cal_cont"] = order.to_numpy()
        # El redondeo va DESPUÉS de q + Q̂ (la calibración usa pedidos continuos).
        frame["order_raw"] = round_order(frame["order_q"], rounding_rule)
        frame["order_cal"] = round_order(frame["order_cal_cont"], rounding_rule)
        offset_rows += [
            {
                "backtest_window": name,
                "kind": "order",
                "param": tau_by_category[category],
                "cat_id": category,
                "q_hat": q_hat,
                "n_cal": int((calibration["cat_id"] == category).sum()),
            }
            for category, q_hat in offsets.items()
        ]
        evaluated.append(frame.assign(backtest_window=name))
    return Evaluation(
        rows=pd.concat(evaluated, ignore_index=True),
        offsets=pd.DataFrame(offset_rows),
        corrections=pd.DataFrame(correction_rows),
        crossings=pd.DataFrame(crossings),
        rounding_rule=rounding_rule,
        rounding_costs=rounding_costs,
    )


# --- Agregados sobre las filas evaluadas -----------------------------------------------------


def interval_metrics(rows: pd.DataFrame, level: float, by: list[str]) -> pd.DataFrame:
    """Cobertura y ancho medio (continuo sin y con CQR, y entero operativo) por los campos `by`."""
    raw_lo, raw_hi = _lo_hi_columns(level, "raw")
    cal_lo, cal_hi = _lo_hi_columns(level, "cal")
    op_lo, op_hi = _lo_hi_columns(level, "op")
    records = []
    for key, group in rows.groupby(by, sort=True):
        key = key if isinstance(key, tuple) else (key,)
        records.append(
            {
                **dict(zip(by, key, strict=True)),
                "n_obs": len(group),
                "coverage_raw": coverage(group["sales"], group[raw_lo], group[raw_hi]),
                "width_raw": mean_width(group[raw_lo], group[raw_hi]),
                "coverage_cal": coverage(group["sales"], group[cal_lo], group[cal_hi]),
                "width_cal": mean_width(group[cal_lo], group[cal_hi]),
                "coverage_op": coverage(group["sales"], group[op_lo], group[op_hi]),
                "width_op": mean_width(group[op_lo], group[op_hi]),
            }
        )
    return pd.DataFrame(records)


def pinball_by_quantile(rows: pd.DataFrame, quantiles: tuple[float, ...]) -> pd.DataFrame:
    """Pinball medio por ventana y cuantil sobre el cuantil reordenado (sin redondear)."""
    records = []
    for window, group in rows.groupby("backtest_window", sort=True):
        for quantile in quantiles:
            loss = pinball_loss(group["sales"], group[quantile_column(quantile)], quantile)
            records.append(
                {"backtest_window": window, "quantile": quantile, "pinball": float(loss.mean())}
            )
    return pd.DataFrame(records)
