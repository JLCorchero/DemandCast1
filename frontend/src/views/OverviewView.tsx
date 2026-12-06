import { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  Layers,
  PiggyBank,
  Search,
  TrendingDown,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import {
  CATEGORY_COLORS,
  formatDaysSinceLastSale,
  formatEs,
  formatEuros,
  formatPct,
  TOOLTIP_STYLE,
} from "../lib/format";
import { useIsDark } from "../lib/useIsDark";
import type { BacktestSummary, OverviewResponse } from "../types/api";

interface OverviewViewProps {
  overview: OverviewResponse | null;
  summary: BacktestSummary;
  apiStatus: "waking" | "ready" | "error";
  onSelectProduct: (itemId: string) => void;
}

// Respaldo sin API: valores copiados de `/overview` con los artefactos de `model_version` b7d1819-dirty.
const DEFAULT_CATEGORIES = [
  {
    cat_id: "FOODS",
    n_series: 1437,
    n_warnings: 25,
    tau: 0.75,
    stockout_margin: 0.3,
    overstock_rate: 0.1,
    avg_days_since_last_sale: 2.35,
  },
  {
    cat_id: "HOUSEHOLD",
    n_series: 1047,
    n_warnings: 22,
    tau: 0.921052631579,
    stockout_margin: 0.35,
    overstock_rate: 0.03,
    avg_days_since_last_sale: 3.25,
  },
  {
    cat_id: "HOBBIES",
    n_series: 565,
    n_warnings: 15,
    tau: 0.93023255814,
    stockout_margin: 0.4,
    overstock_rate: 0.03,
    avg_days_since_last_sale: 5.68,
  },
];

export function OverviewView({
  overview,
  summary,
  apiStatus,
  onSelectProduct,
}: OverviewViewProps) {
  const [catFilter, setCatFilter] = useState<string>("ALL");
  const isDark = useIsDark();
  // Ticks de Recharts: #64748b en claro (AA), #94a3b8 en oscuro (sin cambios).
  const tickFill = isDark ? "#94a3b8" : "#64748b";
  const [search, setSearch] = useState("");

  const directModel = summary.models.find((m) => m.model === "lightgbm_direct");
  const movingAverage = summary.models.find((m) => m.model === "moving_average_28");
  const wapeGainPct =
    directModel && movingAverage
      ? (1 - directModel.wape.mean / movingAverage.wape.mean) * 100
      : null;
  const categories = overview?.categories ?? DEFAULT_CATEGORIES;

  const filteredWarnings = useMemo(() => {
    const list = overview?.warnings ?? [];
    const term = search.trim().toUpperCase();
    return list.filter((item) => {
      if (catFilter !== "ALL" && item.cat_id !== catFilter) return false;
      if (term && !item.item_id.toUpperCase().includes(term)) return false;
      return true;
    });
  }, [overview, catFilter, search]);

  return (
    <div className="space-y-6">
      {/* Cabecera de sección */}
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Resumen Ejecutivo · Tienda CA_1
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Previsión diaria a 28 días con LightGBM global, intervalos conformales (CQR) y
            política de pedido óptima en euros.
          </p>
        </div>
        {overview && (
          <div className="flex items-center gap-2 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs text-slate-600 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
            <span>Origen:</span>
            <span className="font-mono font-semibold text-indigo-600 dark:text-indigo-400">
              {overview.origin}
            </span>
            <span className="text-slate-300 dark:text-slate-700">|</span>
            <span>Horizonte: {overview.horizon} días</span>
          </div>
        )}
      </div>

      {/* KPIs principales */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <KpiCard
          title="Catálogo activo (CA_1)"
          value={formatEs(
            overview?.n_series ?? categories.reduce((acc, c) => acc + c.n_series, 0),
            0
          )}
          badge="3 categorías"
          badgeTone="indigo"
          subtitle="FOODS · HOUSEHOLD · HOBBIES (M5)"
          icon={<Layers aria-hidden="true" className="h-4 w-4" />}
        />
        <KpiCard
          title="Ahorro política τ_c + CQR"
          value={formatEuros(summary.order_policy.saving_vs_direct_eur_mean)}
          badge={`−${formatPct(summary.order_policy.saving_vs_direct_pct)}`}
          badgeTone="emerald"
          subtitle="Por ventana de 28d frente a pedir la media"
          icon={<PiggyBank aria-hidden="true" className="h-4 w-4" />}
        />
        <KpiCard
          title="WAPE LightGBM directo"
          value={formatEs(directModel?.wape.mean, 3)}
          badge={wapeGainPct === null ? "vs MA28" : `−${formatPct(wapeGainPct, 1)} vs MA28`}
          badgeTone="emerald"
          subtitle="Mejora estadísticamente real (bootstrap IC 95 %)"
          icon={<TrendingDown aria-hidden="true" className="h-4 w-4" />}
        />
        <KpiCard
          title="Alertas sin ventas (≥28d)"
          value={formatEs(
            overview?.n_warnings ?? categories.reduce((acc, c) => acc + c.n_warnings, 0),
            0
          )}
          badge="Revisar stock"
          badgeTone="amber"
          subtitle="Posible rotura prolongada o descatalogación"
          icon={<AlertTriangle aria-hidden="true" className="h-4 w-4" />}
        />
      </div>

      {/* Categorías y política de pedido */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-5">
        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm lg:col-span-2 dark:border-slate-800 dark:bg-slate-900/70">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Distribución por categoría
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Número de SKUs activos en tienda CA_1
          </p>
          <figure
            className="mt-4 h-56"
            aria-label="Gráfica de barras verticales: número de SKUs activos por categoría."
          >
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                accessibilityLayer
                data={categories}
                margin={{ top: 10, right: 10, left: -15, bottom: 0 }}
              >
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                <XAxis dataKey="cat_id" tick={{ fontSize: 12, fill: tickFill }} />
                <YAxis tick={{ fontSize: 12, fill: tickFill }} />
                <Tooltip
                  cursor={{ fill: "rgba(99,102,241,0.08)" }}
                  contentStyle={TOOLTIP_STYLE}
                  formatter={(value: number) => [formatEs(value, 0), "SKUs"]}
                />
                <Bar dataKey="n_series" radius={[8, 8, 0, 0]}>
                  {categories.map((entry) => (
                    <Cell
                      key={entry.cat_id}
                      fill={CATEGORY_COLORS[entry.cat_id] || "#6366f1"}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </figure>
        </div>

        <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm lg:col-span-3 dark:border-slate-800 dark:bg-slate-900/70">
          <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
            Política de inventario óptima (τ_c) por categoría
          </h2>
          <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
            Cuantil de pedido τ_c = margen / (margen + sobrestock). Penaliza roturas frente a
            exceso de stock.
          </p>
          <div className="mt-4 overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500 uppercase dark:border-slate-800 dark:text-slate-400">
                  <th className="pb-2.5 font-medium">Categoría</th>
                  <th className="pb-2.5 text-right font-medium">SKUs</th>
                  <th className="pb-2.5 text-right font-medium">Margen rotura</th>
                  <th className="pb-2.5 text-right font-medium">Sobrestock</th>
                  <th className="pb-2.5 text-right font-medium">Cuantil τ_c</th>
                  <th className="pb-2.5 text-right font-medium">Alertas</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {categories.map((cat) => (
                  <tr key={cat.cat_id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-3 font-medium text-slate-900 dark:text-white">
                      <span className="inline-flex items-center gap-2">
                        <span
                          className="h-2.5 w-2.5 rounded-full"
                          style={{ backgroundColor: CATEGORY_COLORS[cat.cat_id] || "#6366f1" }}
                        />
                        {cat.cat_id}
                      </span>
                    </td>
                    <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                      {formatEs(cat.n_series, 0)}
                    </td>
                    <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                      {formatPct(cat.stockout_margin * 100, 0)}
                    </td>
                    <td className="py-3 text-right font-mono text-slate-600 dark:text-slate-300">
                      {formatPct(cat.overstock_rate * 100, 0)}
                    </td>
                    <td className="py-3 text-right font-mono font-semibold text-indigo-600 dark:text-indigo-400">
                      {formatEs(cat.tau, 3)}
                    </td>
                    <td className="py-3 text-right">
                      <span className="inline-flex items-center rounded-full bg-amber-500/15 px-2 py-0.5 font-mono text-xs font-medium text-amber-800 dark:text-amber-400">
                        {cat.n_warnings}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="mt-4 rounded-xl bg-slate-50 p-3 text-xs text-slate-600 dark:bg-slate-800/60 dark:text-slate-300">
            <strong>Hallazgo clave:</strong> la rotura cuesta entre{" "}
            {formatEs(Math.min(...categories.map((c) => c.stockout_margin / c.overstock_rate)), 1)}×
            y{" "}
            {formatEs(Math.max(...categories.map((c) => c.stockout_margin / c.overstock_rate)), 1)}×
            más que el sobrestock según la categoría. Por eso pedir el cuantil{" "}
            <span className="font-mono">τ_c</span> reduce el coste total en{" "}
            <strong>
              {formatEuros(summary.order_policy.saving_vs_direct_eur_mean)}/ventana (−
              {formatPct(summary.order_policy.saving_vs_direct_pct, 1)})
            </strong>
            .
          </p>
        </div>
      </div>

      {/* Tabla de alertas prioritarias */}
      <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
              Alertas prioritarias · Series sin ventas en ≥ 28 días
            </h2>
            <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
              Detectadas por auditoría SHAP: el modelo memoriza el nivel histórico vía{" "}
              <code className="rounded bg-slate-100 px-1 dark:bg-slate-800">item_id</code> y puede
              sobre-prever si el producto lleva semanas roto o descatalogado.
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search aria-hidden="true" className="pointer-events-none absolute top-1/2 left-3 h-3.5 w-3.5 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Buscar SKU..."
                aria-label="Buscar SKU"
                className="w-44 rounded-xl border border-slate-200 bg-slate-50 py-1.5 pr-3 pl-8 text-xs text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
              />
            </div>
            <select
              value={catFilter}
              aria-label="Filtrar por categoría"
              onChange={(e) => setCatFilter(e.target.value)}
              className="rounded-xl border border-slate-200 bg-slate-50 px-3 py-1.5 text-xs text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            >
              <option value="ALL">Todas las categorías</option>
              <option value="FOODS">FOODS</option>
              <option value="HOUSEHOLD">HOUSEHOLD</option>
              <option value="HOBBIES">HOBBIES</option>
            </select>
          </div>
        </div>

        {apiStatus !== "ready" && !overview ? (
          <div className="mt-6 rounded-xl border border-dashed border-slate-300 p-8 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
            Esperando conexión con la API para cargar las alertas en vivo de los 3.049 SKUs…
          </div>
        ) : (
          <div className="mt-4 max-h-80 overflow-y-auto">
            <table className="w-full text-left text-sm">
              <thead className="sticky top-0 bg-white dark:bg-slate-900">
                <tr className="border-b border-slate-200 text-xs text-slate-500 uppercase dark:border-slate-800 dark:text-slate-400">
                  <th className="pb-2.5 font-medium">Producto (SKU)</th>
                  <th className="pb-2.5 font-medium">Categoría</th>
                  <th className="pb-2.5 text-right font-medium">Días sin venta</th>
                  <th className="pb-2.5 text-right font-medium">Acción</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 dark:divide-slate-800/80">
                {filteredWarnings.slice(0, 30).map((item) => (
                  <tr key={item.id} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="py-2.5 font-mono text-xs font-semibold text-slate-900 dark:text-white">
                      {item.item_id}
                    </td>
                    <td className="py-2.5 text-xs text-slate-600 dark:text-slate-300">
                      <span className="inline-flex items-center gap-1.5">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{ backgroundColor: CATEGORY_COLORS[item.cat_id] || "#6366f1" }}
                        />
                        {item.cat_id}
                      </span>
                    </td>
                    <td className="py-2.5 text-right font-mono text-xs font-semibold text-amber-700 dark:text-amber-400">
                      {formatDaysSinceLastSale(item.days_since_last_sale)}
                    </td>
                    <td className="py-2.5 text-right">
                      <button
                        type="button"
                        onClick={() => onSelectProduct(item.item_id)}
                        className="inline-flex items-center gap-1 rounded-lg bg-indigo-500/10 px-2.5 py-1 text-xs font-medium text-indigo-600 transition hover:bg-indigo-500/20 dark:text-indigo-400"
                      >
                        Inspeccionar
                        <ArrowRight aria-hidden="true" className="h-3 w-3" />
                      </button>
                    </td>
                  </tr>
                ))}
                {filteredWarnings.length === 0 && (
                  <tr>
                    <td colSpan={4} className="py-6 text-center text-xs text-slate-500">
                      No hay alertas que coincidan con el filtro.
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
