import { useMemo, useState } from "react";
import { CheckCircle2, HelpCircle } from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { formatEs, formatEuros, formatPct, modelLabel, TOOLTIP_STYLE } from "../lib/format";
import { useIsDark } from "../lib/useIsDark";
import type { BacktestSummary } from "../types/api";

interface BacktestingViewProps {
  summary: BacktestSummary;
}

type WindowKey = "mean" | "W1" | "W2" | "W3" | "W4";

const LINE_COLORS = ["#6366f1", "#38bdf8", "#10b981", "#f59e0b", "#f43f5e"];

const BAR_LABELS: Record<string, string> = {
  stockout: "Rotura de stock",
  overstock: "Sobrestock",
  orderStockout: "Rotura (pedido τ_c)",
  orderOverstock: "Sobrestock (pedido τ_c)",
};

export function BacktestingView({ summary }: BacktestingViewProps) {
  const [selectedWindow, setSelectedWindow] = useState<WindowKey>("mean");
  const isDark = useIsDark();
  // Ticks de Recharts: #64748b en claro (AA), los colores actuales en oscuro.
  const tickFill = isDark ? "#94a3b8" : "#64748b";
  const labelFill = isDark ? "#cbd5e1" : "#64748b";

  const sortedModels = useMemo(
    () => [...summary.models].sort((a, b) => a.wape[selectedWindow] - b.wape[selectedWindow]),
    [summary, selectedWindow]
  );

  // Barras apiladas rotura vs sobrestock + política τ_c
  const costBreakdownData = useMemo(() => {
    const rows: Array<{
      name: string;
      stockout?: number;
      overstock?: number;
      orderStockout?: number;
      orderOverstock?: number;
      total: number;
    }> = summary.models.map((m) => ({
      name: modelLabel(m.model),
      stockout: Math.round(m.stockout_eur_mean),
      overstock: Math.round(m.overstock_eur_mean),
      total: Math.round(m.cost_eur.mean),
    }));
    rows.push({
      name: modelLabel(summary.order_policy.model),
      orderStockout: Math.round(summary.order_policy.stockout_eur_mean),
      orderOverstock: Math.round(summary.order_policy.overstock_eur_mean),
      total: Math.round(summary.order_policy.cost_eur.mean),
    });
    return rows.sort((a, b) => a.total - b.total);
  }, [summary]);

  // Evolución del WAPE por ventana W1-W4
  const windowEvolutionData = useMemo(() => {
    return summary.windows.map((w) => {
      const point: Record<string, string | number> = { window: w };
      for (const m of summary.models) {
        point[m.model] = Number(m.wape[w].toFixed(3));
      }
      return point;
    });
  }, [summary]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Backtesting Temporal & Validación Estadística
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            4 ventanas móviles de 28 días con historia expansiva (sin fugas temporales) y
            bootstrap pareado de 10.000 remuestreos.
          </p>
        </div>

        <div className="inline-flex rounded-xl border border-slate-200 bg-white p-1 text-xs dark:border-slate-800 dark:bg-slate-900">
          {(["mean", "W1", "W2", "W3", "W4"] as WindowKey[]).map((w) => (
            <button
              key={w}
              type="button"
              onClick={() => setSelectedWindow(w)}
              aria-pressed={selectedWindow === w}
              className={`rounded-lg px-3 py-1.5 font-medium transition ${
                selectedWindow === w
                  ? "bg-indigo-600 text-white shadow-sm"
                  : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
              }`}
            >
              {w === "mean" ? "Media 4W" : w}
            </button>
          ))}
        </div>
      </div>

      {/* Tabla comparativa */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
          Comparativa de modelos ({selectedWindow === "mean" ? "Media W1–W4" : selectedWindow})
        </h2>
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="border-b border-slate-200 text-xs text-slate-500 uppercase dark:border-slate-800 dark:text-slate-400">
                <th className="pb-2.5 font-medium">Modelo</th>
                <th className="pb-2.5 text-right font-medium">WAPE</th>
                <th className="pb-2.5 text-right font-medium">MAE</th>
                <th className="pb-2.5 text-right font-medium">RMSE</th>
                <th className="pb-2.5 text-right font-medium">Coste (€/ventana)</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
              {sortedModels.map((m, idx) => (
                <tr key={m.model} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                  <td className="py-3 font-medium text-slate-900 dark:text-white">
                    <span>{modelLabel(m.model)}</span>
                    {idx === 0 && (
                      <span className="ml-2 rounded-full bg-indigo-500/15 px-2 py-0.5 text-[11px] font-semibold text-indigo-600 dark:text-indigo-400">
                        Mejor WAPE
                      </span>
                    )}
                  </td>
                  <td className="py-3 text-right font-mono font-semibold text-slate-900 dark:text-white">
                    {formatEs(m.wape[selectedWindow], 3)}
                  </td>
                  <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                    {formatEs(m.mae[selectedWindow], 3)}
                  </td>
                  <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                    {formatEs(m.rmse[selectedWindow], 3)}
                  </td>
                  <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                    {formatEuros(m.cost_eur[selectedWindow])}
                  </td>
                </tr>
              ))}
              <tr className="bg-emerald-500/10 font-semibold">
                <td className="py-3 text-emerald-700 dark:text-emerald-300">
                  {modelLabel(summary.order_policy.model)}
                  <span className="ml-2 rounded-full bg-emerald-500/20 px-2 py-0.5 text-[11px]">
                    Menor coste (−{formatPct(summary.order_policy.saving_vs_direct_pct, 1)})
                  </span>
                </td>
                <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-400">—</td>
                <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-400">—</td>
                <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-400">—</td>
                <td className="py-3 text-right font-mono text-emerald-700 dark:text-emerald-300">
                  {formatEuros(summary.order_policy.cost_eur[selectedWindow])}
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>

      {/* Gráficos de Coste apilado y Evolución WAPE */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Coste medio por ventana: Rotura vs. Sobrestock (€)
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Cada barra se apila con su rotura y sobrestock reales del backtesting, también el
            pedido τ_c (tonos verdes).
          </p>
          <figure
            className="mt-4 h-72"
            aria-label="Gráfica de barras horizontales: coste medio por ventana de cada modelo y del pedido τ_c, separado en rotura y sobrestock."
          >
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={costBreakdownData}
                layout="vertical"
                margin={{ top: 5, right: 24, left: 10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                <XAxis
                  type="number"
                  tick={{ fontSize: 11, fill: tickFill }}
                  tickFormatter={(v) => `${Math.round(v / 1000)}k €`}
                />
                <YAxis
                  type="category"
                  dataKey="name"
                  width={135}
                  tick={{ fontSize: 11, fill: labelFill }}
                />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  formatter={(value: number, name: string) => [
                    formatEuros(value),
                    BAR_LABELS[name] ?? name,
                  ]}
                />
                <Legend formatter={(v) => BAR_LABELS[v] ?? v} />
                <Bar dataKey="stockout" stackId="a" fill="#f43f5e" />
                <Bar dataKey="overstock" stackId="a" fill="#38bdf8" radius={[0, 6, 6, 0]} />
                <Bar dataKey="orderStockout" stackId="a" fill="#059669" />
                <Bar dataKey="orderOverstock" stackId="a" fill="#6ee7b7" radius={[0, 6, 6, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </figure>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Estabilidad temporal · WAPE por ventana (W1–W4)
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            LightGBM directo lidera de forma consistente en las 4 ventanas móviles.
          </p>
          <figure
            className="mt-4 h-72"
            aria-label="Gráfica de líneas: WAPE de cada modelo en las cuatro ventanas móviles W1 a W4, con el LightGBM directo destacado."
          >
            <ResponsiveContainer width="100%" height="100%">
              <LineChart
                accessibilityLayer
                data={windowEvolutionData}
                margin={{ top: 10, right: 16, left: -10, bottom: 5 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                <XAxis dataKey="window" tick={{ fontSize: 12, fill: tickFill }} />
                <YAxis
                  domain={["auto", "auto"]}
                  tick={{ fontSize: 11, fill: tickFill }}
                />
                <Tooltip
                  contentStyle={TOOLTIP_STYLE}
                  formatter={(value: number, name: string) => [
                    formatEs(value, 3),
                    modelLabel(name),
                  ]}
                />
                <Legend formatter={(v) => modelLabel(v)} />
                {summary.models.map((m, idx) => (
                  <Line
                    key={m.model}
                    type="monotone"
                    dataKey={m.model}
                    stroke={LINE_COLORS[idx % LINE_COLORS.length]}
                    strokeWidth={m.model === "lightgbm_direct" ? 3 : 1.75}
                    dot={{ r: 3 }}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </figure>
        </div>
      </div>

      {/* Forest Plot visual del Bootstrap */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
        <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
          Bootstrap pareado (10.000 remuestreos · IC 95 %)
        </h2>
        <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
          Si el intervalo de confianza al 95 % no cruza el cero, la diferencia entre modelos es
          estadísticamente real.
        </p>

        <div className="mt-4 space-y-3">
          {summary.bootstrap.map((row) => {
            const isReal = row.verdict.toLowerCase().includes("real");
            const isEur = row.metric === "eur";
            const maxAbs = Math.max(Math.abs(row.ci_low), Math.abs(row.ci_high), 0.001) * 1.15;
            const toPct = (v: number) => ((v + maxAbs) / (2 * maxAbs)) * 100;
            const left = toPct(row.ci_low);
            const width = Math.max(2, toPct(row.ci_high) - left);
            const pointPos = toPct(row.point);

            return (
              <div
                key={`${row.first}-${row.second}-${row.metric}`}
                className="grid grid-cols-1 items-center gap-3 rounded-xl border border-slate-100 bg-slate-50/70 p-3.5 md:grid-cols-12 dark:border-slate-800 dark:bg-slate-800/40"
              >
                <div className="md:col-span-5">
                  <div className="text-xs font-semibold text-slate-900 dark:text-white">
                    {modelLabel(row.first)} vs. {modelLabel(row.second)}
                  </div>
                  <div className="mt-0.5 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {isEur
                      ? `Ahorro ${formatEuros(row.point)} · IC [${formatEuros(row.ci_low)}; ${formatEuros(row.ci_high)}]`
                      : `Δ WAPE ${formatEs(row.point, 3)} · IC [${formatEs(row.ci_low, 3)}; ${formatEs(row.ci_high, 3)}]`}
                  </div>
                </div>

                {/* Mini Forest Plot */}
                <div className="relative h-6 md:col-span-5">
                  <div className="absolute top-1/2 right-0 left-0 h-0.5 -translate-y-1/2 bg-slate-200 dark:bg-slate-700" />
                  <div
                    className="absolute top-0 bottom-0 w-px bg-slate-400 dark:bg-slate-500"
                    style={{ left: "50%" }}
                    title="0 (sin diferencia)"
                  />
                  <div
                    className={`absolute top-1/2 h-2 -translate-y-1/2 rounded-full ${
                      isReal ? "bg-emerald-500/40" : "bg-amber-500/40"
                    }`}
                    style={{ left: `${left}%`, width: `${width}%` }}
                  />
                  <div
                    className={`absolute top-1/2 h-3.5 w-3.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-white shadow dark:border-slate-900 ${
                      isReal ? "bg-emerald-500" : "bg-amber-500"
                    }`}
                    style={{ left: `${pointPos}%` }}
                  />
                </div>

                <div className="flex md:col-span-2 md:justify-end">
                  <span
                    className={`inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-xs font-medium ${
                      isReal
                        ? "bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                        : "bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    }`}
                  >
                    {isReal ? (
                      <CheckCircle2 aria-hidden="true" className="h-3.5 w-3.5" />
                    ) : (
                      <HelpCircle aria-hidden="true" className="h-3.5 w-3.5" />
                    )}
                    {row.verdict}
                  </span>
                </div>
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
}
