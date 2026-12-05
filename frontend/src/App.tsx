import { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Box,
  Calculator,
  ExternalLink,
  LayoutDashboard,
  Moon,
  Sun,
} from "lucide-react";
import { ApiStatusBanner } from "./components/ApiStatusBanner";
import { FALLBACK_SUMMARY } from "./data/fallbackSummary";
import { api, getApiBaseUrl } from "./lib/api";
import type {
  BacktestSummary,
  HealthResponse,
  OverviewResponse,
  SeriesListItem,
} from "./types/api";
import { BacktestingView } from "./views/BacktestingView";
import { OverviewView } from "./views/OverviewView";
import { ProductExplorerView } from "./views/ProductExplorerView";
import { WhatIfSimulatorView } from "./views/WhatIfSimulatorView";

type TabId = "overview" | "explorer" | "simulator" | "backtesting";

const NAV_ITEMS: Array<{ id: TabId; label: string; icon: typeof LayoutDashboard }> = [
  { id: "overview", label: "Resumen Tienda", icon: LayoutDashboard },
  { id: "explorer", label: "Producto & SHAP", icon: Box },
  { id: "simulator", label: "Simulador What-If", icon: Calculator },
  { id: "backtesting", label: "Backtesting", icon: BarChart3 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>("overview");
  const [darkMode, setDarkMode] = useState(true);

  const [apiStatus, setApiStatus] = useState<"waking" | "ready" | "error">("waking");
  const [elapsedSeconds, setElapsedSeconds] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [overview, setOverview] = useState<OverviewResponse | null>(null);
  const [seriesList, setSeriesList] = useState<SeriesListItem[]>([]);
  const [summary, setSummary] = useState<BacktestSummary>(FALLBACK_SUMMARY);
  const [selectedItemId, setSelectedItemId] = useState<string>("FOODS_3_090");

  useEffect(() => {
    document.documentElement.classList.toggle("dark", darkMode);
  }, [darkMode]);

  useEffect(() => {
    if (apiStatus !== "waking") return;
    const interval = window.setInterval(() => {
      setElapsedSeconds((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(interval);
  }, [apiStatus]);

  const connectApi = useCallback(async () => {
    setApiStatus("waking");
    setElapsedSeconds(0);
    setErrorMessage(null);
    try {
      const healthRes = await api.health();
      setHealth(healthRes);

      const [overviewRes, seriesRes, summaryRes] = await Promise.allSettled([
        api.overview(),
        api.series(),
        api.summary(),
      ]);

      if (overviewRes.status === "fulfilled") setOverview(overviewRes.value);
      if (seriesRes.status === "fulfilled") {
        setSeriesList(seriesRes.value.series);
        const available = seriesRes.value.series;
        if (available.length > 0) {
          setSelectedItemId((prev) =>
            available.some((s) => s.item_id === prev) ? prev : available[0].item_id
          );
        }
      }
      if (summaryRes.status === "fulfilled") setSummary(summaryRes.value);

      setApiStatus("ready");
    } catch (err: unknown) {
      setApiStatus("error");
      setErrorMessage(
        err instanceof Error ? err.message : "No se pudo conectar con la API de DemandCast."
      );
    }
  }, []);

  useEffect(() => {
    void connectApi();
  }, [connectApi]);

  const handleInspectProduct = (itemId: string) => {
    setSelectedItemId(itemId);
    setActiveTab("explorer");
  };

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 transition-colors dark:bg-slate-950 dark:text-slate-100">
      {/* Enlace de salto: oculto hasta que recibe el foco por teclado */}
      <a
        href="#contenido"
        className="sr-only focus:not-sr-only focus:fixed focus:top-3 focus:left-3 focus:z-50 focus:rounded-xl focus:bg-white focus:px-3 focus:py-2 focus:text-sm focus:font-semibold focus:text-indigo-700 focus:shadow-lg dark:focus:bg-slate-900 dark:focus:text-indigo-300"
      >
        Saltar al contenido
      </a>

      {/* Barra superior */}
      <header className="sticky top-0 z-30 border-b border-slate-200/80 bg-white/80 backdrop-blur-md dark:border-slate-800/80 dark:bg-slate-950/80">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-indigo-500 to-violet-600 font-mono text-sm font-bold text-white shadow-md shadow-indigo-500/20">
              DC
            </div>
            <div>
              <div className="flex items-center gap-2">
                <span className="text-sm font-bold tracking-tight">DemandCast</span>
                <span className="hidden rounded-full bg-indigo-500/15 px-2 py-0.5 font-mono text-[10px] font-semibold text-indigo-600 sm:inline-block dark:text-indigo-400">
                  M5 · CA_1
                </span>
              </div>
              <p className="text-[11px] text-slate-500 dark:text-slate-400">
                Retail Forecasting & Optimal Inventory
              </p>
            </div>
          </div>

          {/* Navegación desktop */}
          <nav className="hidden items-center gap-1 rounded-2xl border border-slate-200/80 bg-slate-100/70 p-1 md:flex dark:border-slate-800 dark:bg-slate-900">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const active = activeTab === item.id;
              return (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setActiveTab(item.id)}
                  aria-current={active ? "page" : undefined}
                  className={`inline-flex items-center gap-1.5 rounded-xl px-3.5 py-1.5 text-xs font-medium transition ${
                    active
                      ? "bg-white text-indigo-600 shadow-sm dark:bg-slate-800 dark:text-indigo-400"
                      : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-white"
                  }`}
                >
                  <Icon aria-hidden="true" className="h-3.5 w-3.5" />
                  {item.label}
                </button>
              );
            })}
          </nav>

          {/* Controles derecha */}
          <div className="flex items-center gap-2">
            <div className="hidden items-center gap-1.5 rounded-xl border border-slate-200 px-2.5 py-1 text-[11px] sm:flex dark:border-slate-800">
              <span
                className={`h-2 w-2 rounded-full ${
                  apiStatus === "ready"
                    ? "bg-emerald-500"
                    : apiStatus === "waking"
                      ? "animate-pulse bg-amber-500"
                      : "bg-rose-500"
                }`}
              />
              <span className="text-slate-500 dark:text-slate-400">
                {apiStatus === "ready"
                  ? `API v${health?.model_version?.slice(0, 7) || "ok"}`
                  : apiStatus === "waking"
                    ? "Despertando…"
                    : "Offline"}
              </span>
            </div>

            <a
              href={`${getApiBaseUrl()}/docs`}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 px-2.5 py-1.5 text-xs font-medium text-slate-600 transition hover:border-indigo-500/40 hover:text-indigo-600 dark:border-slate-800 dark:text-slate-300 dark:hover:text-indigo-400"
            >
              API Docs
              <ExternalLink aria-hidden="true" className="h-3 w-3" />
            </a>

            <button
              type="button"
              onClick={() => setDarkMode((d) => !d)}
              aria-label={darkMode ? "Cambiar a tema claro" : "Cambiar a tema oscuro"}
              className="rounded-xl border border-slate-200 p-1.5 text-slate-600 transition hover:bg-slate-100 dark:border-slate-800 dark:text-slate-300 dark:hover:bg-slate-800"
            >
              {darkMode ? <Sun aria-hidden="true" className="h-4 w-4" /> : <Moon aria-hidden="true" className="h-4 w-4" />}
            </button>
          </div>
        </div>

        {/* Navegación móvil */}
        <div className="flex gap-1 overflow-x-auto border-t border-slate-200/70 px-4 py-2 md:hidden dark:border-slate-800/70">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                aria-current={active ? "page" : undefined}
                className={`inline-flex shrink-0 items-center gap-1.5 rounded-xl px-3 py-1.5 text-xs font-medium ${
                  active
                    ? "bg-indigo-600 text-white"
                    : "bg-slate-100 text-slate-600 dark:bg-slate-900 dark:text-slate-400"
                }`}
              >
                <Icon aria-hidden="true" className="h-3.5 w-3.5" />
                {item.label}
              </button>
            );
          })}
        </div>
      </header>

      {/* Contenido principal */}
      <main
        id="contenido"
        tabIndex={-1}
        className="mx-auto max-w-7xl px-4 py-6 focus:outline-none sm:px-6"
      >
        <ApiStatusBanner
          status={apiStatus}
          elapsedSeconds={elapsedSeconds}
          errorMessage={errorMessage}
          onRetry={() => void connectApi()}
        />

        {activeTab === "overview" && (
          <OverviewView
            overview={overview}
            summary={summary}
            apiStatus={apiStatus}
            onSelectProduct={handleInspectProduct}
          />
        )}

        {activeTab === "explorer" && (
          <ProductExplorerView
            seriesList={seriesList}
            selectedItemId={selectedItemId}
            onSelectItemId={setSelectedItemId}
            apiReady={apiStatus === "ready"}
          />
        )}

        {activeTab === "simulator" && <WhatIfSimulatorView summary={summary} />}

        {activeTab === "backtesting" && <BacktestingView summary={summary} />}
      </main>

      <footer className="mt-10 border-t border-slate-200/70 py-6 text-center text-xs text-slate-500 dark:border-slate-800/70 dark:text-slate-400">
        DemandCast · DuckDB + LightGBM + CQR + TreeSHAP + FastAPI + React/Tailwind
      </footer>
    </div>
  );
}
