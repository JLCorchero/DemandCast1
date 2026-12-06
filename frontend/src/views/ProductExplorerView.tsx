import { useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Calendar,
  Loader2,
  Package,
  Search,
  Sparkles,
  Target,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { KpiCard } from "../components/KpiCard";
import { api } from "../lib/api";
import {
  featureLabel,
  formatDaysSinceLastSale,
  formatEs,
  formatPct,
  shortDate,
  TOOLTIP_STYLE,
} from "../lib/format";
import { useIsDark } from "../lib/useIsDark";
import type {
  ExplainResponse,
  ForecastSeriesItem,
  SeriesListItem,
} from "../types/api";

interface ProductExplorerViewProps {
  seriesList: SeriesListItem[];
  selectedItemId: string;
  onSelectItemId: (itemId: string) => void;
  apiReady: boolean;
}

const FEATURED_SKUS = [
  { id: "FOODS_3_090", label: "FOODS_3_090 (Top ventas)" },
  { id: "FOODS_3_524", label: "FOODS_3_524 (Alerta 52d)" },
  { id: "HOUSEHOLD_1_001", label: "HOUSEHOLD_1_001" },
  { id: "HOBBIES_1_001", label: "HOBBIES_1_001" },
];

export function ProductExplorerView({
  seriesList,
  selectedItemId,
  onSelectItemId,
  apiReady,
}: ProductExplorerViewProps) {
  const [category, setCategory] = useState<string>("ALL");
  const [onlyWarnings, setOnlyWarnings] = useState(false);
  const [search, setSearch] = useState("");
  const [showHistory, setShowHistory] = useState(true);
  const [showOrder, setShowOrder] = useState(true);
  const isDark = useIsDark();
  // Ticks de Recharts: #64748b en claro (AA), los colores actuales en oscuro.
  const tickFill = isDark ? "#94a3b8" : "#64748b";
  const labelFill = isDark ? "#cbd5e1" : "#64748b";

  const [forecastSeries, setForecastSeries] = useState<ForecastSeriesItem | null>(null);
  const [intervalLevel, setIntervalLevel] = useState<number>(0.8);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [shapMode, setShapMode] = useState<"summary" | "daily">("summary");
  const [selectedDayIndex, setSelectedDayIndex] = useState<number>(0);

  const filteredSeries = useMemo(() => {
    const term = search.trim().toUpperCase();
    return seriesList.filter((item) => {
      if (category !== "ALL" && item.cat_id !== category) return false;
      if (onlyWarnings && !item.warning) return false;
      if (term && !item.item_id.toUpperCase().includes(term)) return false;
      return true;
    });
  }, [seriesList, category, onlyWarnings, search]);

  useEffect(() => {
    if (!apiReady || !selectedItemId) return;
    let cancelled = false;
    setLoading(true);
    setError(null);

    Promise.all([api.forecast([selectedItemId]), api.explain(selectedItemId)])
      .then(([forecastRes, explainRes]) => {
        if (cancelled) return;
        setForecastSeries(forecastRes.series[0] ?? null);
        setIntervalLevel(forecastRes.interval_level);
        setExplanation(explainRes);
        setSelectedDayIndex(0);
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        setError(err instanceof Error ? err.message : "Error consultando la API.");
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [apiReady, selectedItemId]);

  const chartData = useMemo(() => {
    if (!forecastSeries) return [];
    const points: Array<{
      date: string;
      label: string;
      sales?: number;
      mean?: number;
      band?: [number, number];
      order_qty?: number;
    }> = [];

    if (showHistory && forecastSeries.history) {
      for (const h of forecastSeries.history) {
        points.push({
          date: h.date,
          label: shortDate(h.date),
          sales: h.sales,
        });
      }
    }

    for (const f of forecastSeries.forecast) {
      points.push({
        date: f.date,
        label: shortDate(f.date),
        mean: Number(f.mean.toFixed(2)),
        band: [Number(f.lo_80.toFixed(2)), Number(f.hi_80.toFixed(2))],
        order_qty: f.order_qty,
      });
    }
    return points;
  }, [forecastSeries, showHistory]);

  const originLabel = useMemo(() => {
    const hist = forecastSeries?.history;
    if (!showHistory || !hist || hist.length === 0) return null;
    return shortDate(hist[hist.length - 1].date);
  }, [forecastSeries, showHistory]);

  const shapChartData = useMemo(() => {
    if (!explanation) return [];
    if (shapMode === "summary") {
      return explanation.summary.slice(0, 10).map((row) => ({
        name: `${featureLabel(row.feature)} (×${formatEs(row.factor, 2)})`,
        feature: row.feature,
        phi: Number(row.mean_shap.toFixed(4)),
      }));
    }

    const dayRow = explanation.daily[selectedDayIndex];
    if (!dayRow) return [];
    const entries: Array<{ name: string; feature: string; phi: number }> = [];
    for (const [key, val] of Object.entries(dayRow)) {
      if (!key.startsWith("phi_")) continue;
      const feat = key.slice(4);
      const phi = Number(val);
      entries.push({
        name: `${featureLabel(feat)} (×${formatEs(Math.exp(phi), 2)})`,
        feature: feat,
        phi: Number(phi.toFixed(4)),
      });
    }
    return entries.sort((a, b) => Math.abs(b.phi) - Math.abs(a.phi)).slice(0, 10);
  }, [explanation, shapMode, selectedDayIndex]);

  const totalMean = forecastSeries
    ? forecastSeries.forecast.reduce((acc, r) => acc + r.mean, 0)
    : 0;
  const totalOrder = forecastSeries
    ? forecastSeries.forecast.reduce((acc, r) => acc + r.order_qty, 0)
    : 0;
  const safetyBufferPct = totalMean > 0 ? ((totalOrder - totalMean) / totalMean) * 100 : 0;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-slate-900 dark:text-white">
            Explorador de Producto & TreeSHAP
          </h1>
          <p className="mt-1 text-sm text-slate-500 dark:text-slate-400">
            Inspecciona la previsión a 28 días, banda conformal 80 %, pedido recomendado y
            explicabilidad día a día.
          </p>
        </div>

        {/* Accesos rápidos */}
        <div className="flex flex-wrap gap-1.5">
          {FEATURED_SKUS.map((sku) => (
            <button
              key={sku.id}
              type="button"
              onClick={() => onSelectItemId(sku.id)}
              aria-pressed={selectedItemId === sku.id}
              className={`rounded-xl border px-2.5 py-1 text-xs font-medium transition ${
                selectedItemId === sku.id
                  ? "border-indigo-500 bg-indigo-500/15 text-indigo-600 dark:text-indigo-300"
                  : "border-slate-200 bg-white text-slate-600 hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300"
              }`}
            >
              {sku.label}
            </button>
          ))}
        </div>
      </div>

      {/* Barra de filtros */}
      <div className="grid grid-cols-1 gap-3 rounded-2xl border border-slate-200/80 bg-white p-4 shadow-sm md:grid-cols-12 dark:border-slate-800 dark:bg-slate-900/70">
        <div className="md:col-span-3">
          <label
            htmlFor="explorer-categoria"
            className="mb-1 block text-xs font-medium text-slate-500 dark:text-slate-400"
          >
            Categoría
          </label>
          <select
            id="explorer-categoria"
            value={category}
            onChange={(e) => setCategory(e.target.value)}
            className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 text-sm text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            <option value="ALL">Todas ({seriesList.length || 3049})</option>
            <option value="FOODS">FOODS</option>
            <option value="HOUSEHOLD">HOUSEHOLD</option>
            <option value="HOBBIES">HOBBIES</option>
          </select>
        </div>

        <div className="md:col-span-3">
          <label
            htmlFor="explorer-busqueda"
            className="mb-1 block text-xs font-medium text-slate-500 dark:text-slate-400"
          >
            Buscar por item_id
          </label>
          <div className="relative">
            <Search aria-hidden="true" className="pointer-events-none absolute top-1/2 left-3 h-4 w-4 -translate-y-1/2 text-slate-400" />
            <input
              id="explorer-busqueda"
              type="text"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
              placeholder="Ej. FOODS_3_090"
              className="w-full rounded-xl border border-slate-200 bg-slate-50 py-2 pr-3 pl-9 text-sm text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
            />
          </div>
        </div>

        <div className="md:col-span-4">
          <label
            htmlFor="explorer-producto"
            className="mb-1 block text-xs font-medium text-slate-500 dark:text-slate-400"
          >
            Producto ({filteredSeries.length} coincidencias)
          </label>
          <select
            id="explorer-producto"
            value={selectedItemId}
            onChange={(e) => onSelectItemId(e.target.value)}
            disabled={filteredSeries.length === 0}
            className="w-full rounded-xl border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-sm text-slate-900 outline-none focus:border-indigo-500 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
          >
            {filteredSeries.slice(0, 500).map((item) => (
              <option key={item.id} value={item.item_id}>
                {item.item_id} {item.warning ? "⚠" : ""} ({item.cat_id})
              </option>
            ))}
          </select>
        </div>

        <div className="flex items-end md:col-span-2">
          <button
            type="button"
            onClick={() => setOnlyWarnings((v) => !v)}
            aria-pressed={onlyWarnings}
            className={`flex w-full items-center justify-center gap-1.5 rounded-xl border px-3 py-2 text-xs font-medium transition ${
              onlyWarnings
                ? "border-amber-500 bg-amber-500/15 text-amber-800 dark:text-amber-300"
                : "border-slate-200 bg-slate-50 text-slate-600 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300"
            }`}
          >
            <AlertTriangle aria-hidden="true" className="h-3.5 w-3.5" />
            Solo alertas
          </button>
        </div>
      </div>

      {!apiReady && (
        <div className="rounded-2xl border border-dashed border-slate-300 p-10 text-center text-sm text-slate-500 dark:border-slate-700 dark:text-slate-400">
          Esperando a que despierte la API para ejecutar la inferencia LightGBM + TreeSHAP en
          vivo…
        </div>
      )}

      {error && (
        <div className="rounded-2xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-700 dark:text-rose-200">
          {error}
        </div>
      )}

      {apiReady && loading && (
        <div className="flex items-center justify-center gap-3 rounded-2xl border border-slate-200 bg-white p-12 text-sm text-slate-500 dark:border-slate-800 dark:bg-slate-900/70">
          <Loader2 aria-hidden="true" className="h-5 w-5 animate-spin text-indigo-500" />
          Calculando previsión, cuantiles CQR y TreeSHAP para{" "}
          <span className="font-mono font-semibold">{selectedItemId}</span>…
        </div>
      )}

      {apiReady && !loading && forecastSeries && (
        <>
          {forecastSeries.warning && (
            <div className="flex items-start gap-3 rounded-2xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-800 dark:text-amber-200">
              <AlertTriangle aria-hidden="true" className="mt-0.5 h-5 w-5 shrink-0 text-amber-500" />
              <div>
                <p className="font-semibold">Alerta de serie sin ventas recientes</p>
                <p className="mt-0.5 text-xs opacity-90">{forecastSeries.warning}</p>
              </div>
            </div>
          )}

          {/* KPIs del SKU */}
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
            <KpiCard
              title="Σ Previsión media (28d)"
              value={`${formatEs(totalMean, 1)} uds`}
              subtitle={`Media diaria: ${formatEs(totalMean / 28, 2)} uds/día`}
              icon={<TrendingUp aria-hidden="true" className="h-4 w-4" />}
            />
            <KpiCard
              title="Σ Pedido recomendado (28d)"
              value={`${formatEs(totalOrder, 0)} uds`}
              badge={safetyBufferPct >= 0 ? `+${formatPct(safetyBufferPct, 0)}` : undefined}
              badgeTone="emerald"
              subtitle="Política de coste mínimo τ_c + CQR"
              icon={<Package aria-hidden="true" className="h-4 w-4" />}
            />
            <KpiCard
              title="Cuantil de pedido τ_c"
              value={formatEs(forecastSeries.tau, 3)}
              badge={forecastSeries.cat_id}
              badgeTone="indigo"
              subtitle={`Intervalo conformal: ${formatPct(intervalLevel * 100, 0)}`}
              icon={<Target aria-hidden="true" className="h-4 w-4" />}
            />
            <KpiCard
              title="Días desde última venta"
              value={formatDaysSinceLastSale(forecastSeries.days_since_last_sale)}
              badge={
                forecastSeries.days_since_last_sale === null
                  ? "Sin ventas"
                  : forecastSeries.warning
                    ? "Alerta ≥28d"
                    : "Activa"
              }
              badgeTone={
                forecastSeries.warning || forecastSeries.days_since_last_sale === null
                  ? "amber"
                  : "emerald"
              }
              subtitle="Medido en el origen de previsión"
              icon={<Calendar aria-hidden="true" className="h-4 w-4" />}
            />
          </div>

          {/* Gráfico de previsión */}
          <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-sm font-semibold text-slate-900 dark:text-white">
                  Serie temporal y previsión a 28 días ·{" "}
                  <span className="font-mono text-indigo-600 dark:text-indigo-400">
                    {forecastSeries.item_id}
                  </span>
                </h2>
                <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                  Historia reciente (56d), media LightGBM, banda conformal 80 % y pedido diario
                  redondeado.
                </p>
              </div>
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() => setShowHistory((v) => !v)}
                  aria-pressed={showHistory}
                  className={`rounded-lg border px-2.5 py-1 font-medium transition ${
                    showHistory
                      ? "border-sky-500/40 bg-sky-500/15 text-sky-700 dark:text-sky-300"
                      : "border-slate-200 text-slate-500 dark:border-slate-700"
                  }`}
                >
                  Historia 56d
                </button>
                <button
                  type="button"
                  onClick={() => setShowOrder((v) => !v)}
                  aria-pressed={showOrder}
                  className={`rounded-lg border px-2.5 py-1 font-medium transition ${
                    showOrder
                      ? "border-emerald-500/40 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300"
                      : "border-slate-200 text-slate-500 dark:border-slate-700"
                  }`}
                >
                  Pedido τ_c
                </button>
              </div>
            </div>

            <figure
              className="mt-4 h-80"
              aria-label="Gráfica de líneas y áreas: historia reciente de ventas, previsión media a 28 días, banda conformal del 80 % y pedido diario recomendado."
            >
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart
                  accessibilityLayer
                  data={chartData}
                  margin={{ top: 10, right: 16, left: -10, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 11, fill: tickFill }}
                    minTickGap={22}
                  />
                  <YAxis tick={{ fontSize: 11, fill: tickFill }} />
                  <Tooltip
                    contentStyle={TOOLTIP_STYLE}
                    formatter={(value: unknown, name: string) => {
                      if (name === "band" && Array.isArray(value)) {
                        return [
                          `${formatEs(Number(value[0]), 2)} – ${formatEs(Number(value[1]), 2)}`,
                          "Banda 80 %",
                        ];
                      }
                      const labels: Record<string, string> = {
                        sales: "Ventas reales",
                        mean: "Previsión (media)",
                        order_qty: "Pedido τ_c",
                      };
                      return [formatEs(Number(value), 2), labels[name] || name];
                    }}
                  />
                  {originLabel && (
                    <ReferenceLine
                      x={originLabel}
                      stroke="#94a3b8"
                      strokeDasharray="4 4"
                      label={{
                        value: "Origen",
                        position: "top",
                        fill: tickFill,
                        fontSize: 11,
                      }}
                    />
                  )}
                  <Area
                    type="monotone"
                    dataKey="band"
                    stroke="none"
                    fill="#6366f1"
                    fillOpacity={0.2}
                    isAnimationActive={false}
                  />
                  {showOrder && (
                    <Bar
                      dataKey="order_qty"
                      fill="#10b981"
                      fillOpacity={0.55}
                      radius={[4, 4, 0, 0]}
                      barSize={10}
                    />
                  )}
                  {showHistory && (
                    <Line
                      type="monotone"
                      dataKey="sales"
                      stroke="#38bdf8"
                      strokeWidth={2}
                      dot={false}
                    />
                  )}
                  <Line
                    type="monotone"
                    dataKey="mean"
                    stroke="#f43f5e"
                    strokeWidth={2.5}
                    dot={false}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            </figure>
          </div>

          {/* Explicabilidad SHAP */}
          {explanation && (
            <div className="rounded-2xl border border-slate-200/80 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900/70">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div>
                  <h2 className="flex items-center gap-2 text-sm font-semibold text-slate-900 dark:text-white">
                    <Sparkles aria-hidden="true" className="h-4 w-4 text-indigo-500" />
                    Explicabilidad TreeSHAP (escala log · factor ×exp(φ))
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-500 dark:text-slate-400">
                    Rojo empuja la previsión al alza (&gt;×1,00); azul la empuja a la baja
                    (&lt;×1,00). Valor base:{" "}
                    <span className="font-mono">
                      exp({formatEs(explanation.base_value, 3)}) ={" "}
                      {formatEs(Math.exp(explanation.base_value), 2)} uds/día
                    </span>
                    .
                  </p>
                </div>

                <div className="flex flex-wrap items-center gap-2">
                  <div className="inline-flex rounded-xl border border-slate-200 bg-slate-100 p-0.5 text-xs dark:border-slate-700 dark:bg-slate-800">
                    <button
                      type="button"
                      onClick={() => setShapMode("summary")}
                      aria-pressed={shapMode === "summary"}
                      className={`rounded-lg px-3 py-1 font-medium transition ${
                        shapMode === "summary"
                          ? "bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-white"
                          : "text-slate-600 dark:text-slate-400"
                      }`}
                    >
                      Resumen 28d
                    </button>
                    <button
                      type="button"
                      onClick={() => setShapMode("daily")}
                      aria-pressed={shapMode === "daily"}
                      className={`rounded-lg px-3 py-1 font-medium transition ${
                        shapMode === "daily"
                          ? "bg-white text-slate-900 shadow-sm dark:bg-slate-700 dark:text-white"
                          : "text-slate-600 dark:text-slate-400"
                      }`}
                    >
                      Día concreto (h)
                    </button>
                  </div>

                  {shapMode === "daily" && (
                    <select
                      aria-label="Día de la previsión"
                      value={selectedDayIndex}
                      onChange={(e) => setSelectedDayIndex(Number(e.target.value))}
                      className="rounded-xl border border-slate-200 bg-slate-50 px-2.5 py-1.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-800 dark:text-white"
                    >
                      {explanation.daily.map((d, idx) => (
                        <option key={d.date} value={idx}>
                          h={d.h} · {d.date} (ŷ={formatEs(Math.exp(d.raw_score), 2)})
                        </option>
                      ))}
                    </select>
                  )}
                </div>
              </div>

              <figure
                className="mt-4 h-80"
                aria-label="Gráfica de barras horizontales con las variables que más pesan en la previsión: rojo sube la previsión y azul la baja."
              >
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart
                    data={shapChartData}
                    layout="vertical"
                    margin={{ top: 5, right: 24, left: 20, bottom: 5 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.15)" />
                    <XAxis type="number" tick={{ fontSize: 11, fill: tickFill }} />
                    <YAxis
                      type="category"
                      dataKey="name"
                      width={220}
                      tick={{ fontSize: 11, fill: labelFill }}
                    />
                    <ReferenceLine x={0} stroke="#64748b" />
                    <Tooltip
                      cursor={{ fill: "rgba(99,102,241,0.08)" }}
                      contentStyle={TOOLTIP_STYLE}
                      formatter={(value: number) => [
                        `φ = ${formatEs(value, 4)} (×${formatEs(Math.exp(value), 2)})`,
                        "Contribución",
                      ]}
                    />
                    <Bar dataKey="phi" radius={[4, 4, 4, 4]}>
                      {shapChartData.map((entry) => (
                        <Cell
                          key={entry.feature}
                          fill={entry.phi >= 0 ? "#f43f5e" : "#38bdf8"}
                        />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </figure>
              <details className="mt-3 text-xs text-slate-600 dark:text-slate-300">
                <summary className="cursor-pointer font-medium">Ver valores de la gráfica</summary>
                <ul className="mt-2 space-y-1 font-mono">
                  {shapChartData.map((row) => (
                    <li key={row.feature}>
                      {row.name}: φ = {formatEs(row.phi, 4)}
                    </li>
                  ))}
                </ul>
              </details>
            </div>
          )}
        </>
      )}
    </div>
  );
}
