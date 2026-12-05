import { useMemo, useState } from "react";
import { Calculator, RotateCcw, Sliders } from "lucide-react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceDot,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { formatEs, formatEuros, formatPct, TOOLTIP_STYLE } from "../lib/format";
import { cheapestPolicy, nearestLevel, policyCosts } from "../lib/policyCost";
import { useIsDark } from "../lib/useIsDark";
import type { BacktestSummary } from "../types/api";

interface CategoryDefaults {
  marginPct: number;
  overstockPct: number;
}

interface WhatIfSimulatorViewProps {
  summary: BacktestSummary;
}

// Curva τ* = r / (r + 1): no depende de los datos.
const sensitivityData = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20].map((r) => ({
  ratio: r,
  tau: Number(((r / (r + 1)) * 100).toFixed(1)),
}));

function policyLabel(level: number | null): string {
  return level === null ? "Media del directo" : `Cuantil ${formatEs(level, 3)}`;
}

export function WhatIfSimulatorView({ summary }: WhatIfSimulatorViewProps) {
  const sweep = summary.order_policy_sweep;
  // Supuestos base del backtesting (los mismos de coste.py), en % del precio.
  const DEFAULTS = useMemo(() => {
    const result: Record<string, CategoryDefaults> = {};
    for (const [cat, a] of Object.entries(sweep.assumptions)) {
      result[cat] = {
        marginPct: Math.round(a.stockout_margin * 100),
        overstockPct: Math.round(a.overstock_rate * 100),
      };
    }
    return result;
  }, [sweep]);
  const isDark = useIsDark();
  // Ticks de Recharts: #64748b en claro (AA), #94a3b8 en oscuro (sin cambios).
  const tickFill = isDark ? "#94a3b8" : "#64748b";
  const initialCategory = Object.keys(DEFAULTS)[0];
  const [category, setCategory] = useState<string>(initialCategory);
  const [marginPct, setMarginPct] = useState<number>(DEFAULTS[initialCategory].marginPct);
  const [overstockPct, setOverstockPct] = useState<number>(DEFAULTS[initialCategory].overstockPct);

  const handleCategoryChange = (cat: string) => {
    setCategory(cat);
    setMarginPct(DEFAULTS[cat].marginPct);
    setOverstockPct(DEFAULTS[cat].overstockPct);
  };

  const resetDefaults = () => handleCategoryChange(category);

  const tau = marginPct / (marginPct + overstockPct);
  const ratio = marginPct / overstockPct;
  const baseDef = DEFAULTS[category];
  const baseTau = baseDef.marginPct / (baseDef.marginPct + baseDef.overstockPct);
  const baseRatio = baseDef.marginPct / baseDef.overstockPct;

  const costs = useMemo(
    () => policyCosts(sweep, category, marginPct / 100, overstockPct / 100),
    [sweep, category, marginPct, overstockPct]
  );
  const meanCost = costs.find((c) => c.level === null);
  const best = cheapestPolicy(costs);
  const saving = meanCost && best ? meanCost.cost - best.cost : 0;
  const savingPct = meanCost && meanCost.cost > 0 ? (saving / meanCost.cost) * 100 : 0;
  const maxCost = Math.max(...costs.map((c) => c.cost), 1);
  const nearest = nearestLevel(tau, sweep.levels);
  const lowestLevel = Math.min(...sweep.levels);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Simulador What-If · Política de Pedido (Newsvendor)
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Ajusta los supuestos económicos de rotura y sobrestock para ver cómo cambia el
            cuantil óptimo <span className="font-mono">τ_c</span> .
          </p>
        </div>

        <button
          type="button"
          onClick={resetDefaults}
          className="inline-flex items-center gap-1.5 rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-medium text-slate-700 transition hover:bg-slate-50 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
        >
          <RotateCcw aria-hidden="true" className="h-3.5 w-3.5" />
          Restaurar supuestos ({category})
        </button>
      </div>


      <p className="rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs leading-relaxed text-amber-700 dark:text-amber-300">
        <strong>Nota:</strong> coste real del backtesting W1-W4 recalculado con tus supuestos; las
        previsiones no cambian. El modelo desplegado pide con los{" "}
        <span className="font-mono">τ_c</span> de los supuestos base (
        {Object.entries(sweep.assumptions)
          .map(([cat, a]) => `${cat} ${formatEs(a.tau, 3)}`)
          .join(", ")}
        ); los sliders no recalculan pedidos, solo el coste de las políticas ya entrenadas.
      </p>

      {/* Selector de categoría y sliders */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="space-y-5 rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm lg:col-span-5 dark:border-slate-800 dark:bg-slate-900/70">
          <div className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
            <Sliders aria-hidden="true" className="h-4 w-4 text-indigo-500" />
            Parámetros de negocio
          </div>

          <div className="grid grid-cols-3 gap-2">
            {Object.keys(DEFAULTS).map((cat) => (
              <button
                key={cat}
                type="button"
                onClick={() => handleCategoryChange(cat)}
                aria-pressed={category === cat}
                className={`rounded-xl border py-2 text-xs font-semibold transition ${
                  category === cat
                    ? "border-indigo-500 bg-indigo-500/15 text-indigo-600 dark:text-indigo-300"
                    : "border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
                }`}
              >
                {cat}
              </button>
            ))}
          </div>

          <div>
            <div className="flex justify-between text-xs">
              <span id="margen-label" className="font-medium text-slate-700 dark:text-slate-300">
                Margen bruto / Coste de rotura (c_u)
              </span>
              <span className="font-mono font-bold text-rose-600 dark:text-rose-500">
                {marginPct} % del precio
              </span>
            </div>
            <input
              type="range"
              min={5}
              max={70}
              step={1}
              value={marginPct}
              aria-labelledby="margen-label"
              aria-valuetext={`${marginPct} % del precio`}
              onChange={(e) => setMarginPct(Number(e.target.value))}
              className="mt-2 w-full accent-indigo-500"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-600 dark:text-slate-400">
              <span>5 %</span>
              <span>Base {category}: {baseDef.marginPct} %</span>
              <span>70 %</span>
            </div>
          </div>

          <div>
            <div className="flex justify-between text-xs">
              <span id="sobrestock-label" className="font-medium text-slate-700 dark:text-slate-300">
                Merma + almacenaje / Sobrestock (c_o)
              </span>
              <span className="font-mono font-bold text-sky-700 dark:text-sky-500">
                {overstockPct} % del precio
              </span>
            </div>
            <input
              type="range"
              min={1}
              max={30}
              step={1}
              value={overstockPct}
              aria-labelledby="sobrestock-label"
              aria-valuetext={`${overstockPct} % del precio`}
              onChange={(e) => setOverstockPct(Number(e.target.value))}
              className="mt-2 w-full accent-indigo-500"
            />
            <div className="mt-1 flex justify-between text-[11px] text-slate-600 dark:text-slate-400">
              <span>1 %</span>
              <span>Base {category}: {baseDef.overstockPct} %</span>
              <span>30 %</span>
            </div>
          </div>

          <div className="rounded-xl bg-slate-50 p-3.5 text-xs leading-relaxed text-slate-600 dark:bg-slate-800/70 dark:text-slate-300">
            <p className="font-mono text-[11px] text-indigo-600 dark:text-indigo-400">
              τ* = c_u / (c_u + c_o) = {marginPct} / ({marginPct} + {overstockPct}) ={" "}
              {formatEs(tau, 3)}
            </p>
            <p className="mt-1.5">
              Cuando una rotura cuesta <strong>{formatEs(ratio, 1)}×</strong> más que una unidad
              sobrante, el pedido óptimo se sitúa en el percentil{" "}
              <strong>{formatPct(tau * 100, 1)}</strong> de la distribución predictiva calibrada
              con CQR.
            </p>
          </div>
        </div>

        {/* Resultados y curva de sensibilidad */}
        <div className="space-y-4 lg:col-span-7">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <KpiCard
              title="Cuantil óptimo τ*"
              value={formatEs(tau, 3)}
              badge={`Base: ${formatEs(baseTau, 3)}`}
              badgeTone="indigo"
              icon={<Calculator aria-hidden="true" className="h-4 w-4" />}
            />
            <KpiCard
              title="Ratio rotura / sobrestock"
              value={`${formatEs(ratio, 1)}×`}
              badge={ratio >= 3 ? "Asimetría alta" : "Equilibrado"}
              badgeTone={ratio >= 3 ? "amber" : "slate"}
            />
          </div>

          <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Coste real por política de pedido · {category}
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Media de las ventanas W1-W4 (€ por ventana de 28 días) con margen {marginPct} % y
              merma {overstockPct} %. Pedido calibrado con CQR y redondeo «{sweep.rounding_rule}».
            </p>
            <div className="mt-3 space-y-2">
              {costs.map((c) => {
                const isBest = best?.policy === c.policy;
                return (
                  <div key={c.policy} className="text-xs">
                    <div className="flex justify-between">
                      <span
                        className={`font-medium ${
                          isBest
                            ? "text-emerald-700 dark:text-emerald-300"
                            : "text-slate-700 dark:text-slate-300"
                        }`}
                      >
                        {policyLabel(c.level)}
                        {isBest && (
                          <span className="ml-2 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px] font-semibold">
                            Más barata
                          </span>
                        )}
                      </span>
                      <span className="font-mono text-slate-900 dark:text-white">
                        {formatEuros(c.cost)}
                      </span>
                    </div>
                    <div className="mt-1 flex h-2 overflow-hidden rounded-full bg-slate-100 dark:bg-slate-800">
                      <div
                        className="bg-rose-500"
                        style={{ width: `${(c.stockout / maxCost) * 100}%` }}
                        title={`Rotura ${formatEuros(c.stockout)}`}
                      />
                      <div
                        className="bg-sky-400"
                        style={{ width: `${(c.overstock / maxCost) * 100}%` }}
                        title={`Sobrestock ${formatEuros(c.overstock)}`}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
            <p className="mt-3 text-[11px] text-slate-500 dark:text-slate-400">
              <span className="text-rose-600 dark:text-rose-500">■</span> Rotura ·{" "}
              <span className="text-sky-600 dark:text-sky-400">■</span>{" "}
              Sobrestock
            </p>
            {best && meanCost && (
              <p className="mt-3 rounded-xl bg-slate-50 p-3 text-xs leading-relaxed text-slate-600 dark:bg-slate-800/70 dark:text-slate-300">
                Mejor política: <strong>{policyLabel(best.level)}</strong>
                {best.level === null
                  ? ": con estos supuestos ningún cuantil mejora a la media."
                  : `, ahorra ${formatEuros(saving)} por ventana (${formatPct(savingPct, 1)}) frente a la media del directo.`}{" "}
                τ* teórico = {formatEs(tau, 3)}
                {nearest !== null && <>; nivel entrenado más cercano: {formatEs(nearest, 3)}</>}.
              </p>
            )}
            {tau < lowestLevel && (
              <p className="mt-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-3 text-xs text-amber-700 dark:text-amber-300">
                No hay cuantil entrenado cerca de τ*; la comparación es aproximada.
              </p>
            )}
          </div>

          <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Curva de sensibilidad · Ratio de coste vs. Cuantil τ*
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Punto violeta: configuración actual ({formatEs(ratio, 1)}×). Línea discontinua:
              supuesto base de {category} ({formatEs(baseRatio, 1)}×).
            </p>
            <figure
              className="mt-4 h-64"
              aria-label="Gráfica de líneas: cuantil óptimo τ frente al ratio entre coste de rotura y de sobrestock, con el punto de la configuración actual y la línea del supuesto base."
            >
              <ResponsiveContainer width="100%" height="100%">
                <LineChart
                  accessibilityLayer
                  data={sensitivityData}
                  margin={{ top: 10, right: 20, left: -10, bottom: 5 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                  <XAxis
                    dataKey="ratio"
                    type="number"
                    domain={[1, 20]}
                    tick={{ fontSize: 11, fill: tickFill }}
                    tickFormatter={(v) => `${v}×`}
                  />
                  <YAxis
                    tick={{ fontSize: 11, fill: tickFill }}
                    tickFormatter={(v) => `${v}%`}
                  />
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    labelFormatter={(v) => `Ratio rotura/sobrestock: ${v}×`}
                  />
                  <ReferenceLine
                    x={Math.min(20, Number(baseRatio.toFixed(1)))}
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                  />
                  <Line
                    type="monotone"
                    dataKey="tau"
                    name="Cuantil óptimo τ (%)"
                    stroke="#6366f1"
                    strokeWidth={2.5}
                    dot={false}
                  />
                  <ReferenceDot
                    x={Math.min(20, Math.max(1, ratio))}
                    y={Number((tau * 100).toFixed(1))}
                    r={6}
                    fill="#6366f1"
                    stroke="#fff"
                    strokeWidth={2}
                  />
                </LineChart>
              </ResponsiveContainer>
            </figure>
          </div>
        </div>
      </div>
    </div>
  );
}
