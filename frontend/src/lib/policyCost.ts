import type { OrderPolicySweep } from "../types/api";

export interface PolicyCost {
  policy: string;
  level: number | null;
  /** Coste medio por ventana (D4: media de las ventanas del backtesting), en euros. */
  cost: number;
  stockout: number;
  overstock: number;
}

/**
 * Coste real del backtesting de cada política de pedido para una categoría y unos supuestos.
 *
 * C3: coste = margen × Σ(faltante × precio) + tasa × Σ(sobrante × precio). Las sumas vienen
 * precalculadas en el resumen; aquí solo cambia el peso (margen y tasa, en fracción del precio).
 * Devuelve las políticas en el orden del resumen (`mean` primero, luego cuantiles crecientes).
 */
export function policyCosts(
  sweep: OrderPolicySweep,
  category: string,
  stockoutMargin: number,
  overstockRate: number
): PolicyCost[] {
  const windows = new Set<string>();
  const order: string[] = [];
  const acc = new Map<string, PolicyCost>();
  for (const row of sweep.rows) {
    if (row.cat_id !== category) continue;
    windows.add(row.backtest_window);
    let entry = acc.get(row.policy);
    if (!entry) {
      entry = { policy: row.policy, level: row.level, cost: 0, stockout: 0, overstock: 0 };
      acc.set(row.policy, entry);
      order.push(row.policy);
    }
    entry.stockout += stockoutMargin * row.shortage_value_eur;
    entry.overstock += overstockRate * row.excess_value_eur;
  }
  const n = windows.size || 1;
  return order.map((policy) => {
    const e = acc.get(policy)!;
    const stockout = e.stockout / n;
    const overstock = e.overstock / n;
    return { ...e, stockout, overstock, cost: stockout + overstock };
  });
}

/** Política de menor coste (empates: la primera). */
export function cheapestPolicy(costs: PolicyCost[]): PolicyCost | null {
  return costs.reduce<PolicyCost | null>((best, c) => (!best || c.cost < best.cost ? c : best), null);
}

/** Nivel entrenado más cercano a τ* (null si no hay niveles). */
export function nearestLevel(tau: number, levels: number[]): number | null {
  return levels.reduce<number | null>(
    (best, l) => (best === null || Math.abs(l - tau) < Math.abs(best - tau) ? l : best),
    null
  );
}
