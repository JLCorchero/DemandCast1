import type {
  BacktestSummary,
  ExplainResponse,
  ForecastResponse,
  HealthResponse,
  OverviewResponse,
  SeriesListResponse,
} from "../types/api";

declare global {
  interface Window {
    __DEMANDCAST_CONFIG__?: {
      API_URL?: string;
    };
  }
}

// API en Hugging Face Spaces (ADR 0001); el plan B en Azure se activa con VITE_API_URL.
const DEFAULT_API_URL = "https://jlcorchero-demandcast-api.hf.space";

export function getApiBaseUrl(): string {
  const runtimeUrl = window.__DEMANDCAST_CONFIG__?.API_URL;
  const envUrl = import.meta.env.VITE_API_URL as string | undefined;
  return (runtimeUrl || envUrl || DEFAULT_API_URL).replace(/\/+$/, "");
}

async function fetchJson<T>(
  path: string,
  options: RequestInit & { timeoutMs?: number } = {}
): Promise<T> {
  const { timeoutMs = 15000, ...init } = options;
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);

  try {
    const response = await fetch(`${getApiBaseUrl()}${path}`, {
      ...init,
      signal: controller.signal,
      headers: {
        // Solo con cuerpo: en los GET fuerza una petición previa CORS por llamada.
        ...(init.body ? { "Content-Type": "application/json" } : {}),
        ...(init.headers || {}),
      },
    });

    if (!response.ok) {
      let detail = `Error HTTP ${response.status}`;
      try {
        const body = await response.json();
        if (body?.detail) detail = String(body.detail);
      } catch {
        // Ignorar si no es JSON
      }
      throw new Error(detail);
    }

    return (await response.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

// Caché en memoria de sesión para respuestas deterministas de forecast y explain
const forecastCache = new Map<string, ForecastResponse>();
const explainCache = new Map<string, ExplainResponse>();

export const api = {
  // 60 s: la primera llamada puede tener que despertar la API.
  health: () => fetchJson<HealthResponse>("/health", { timeoutMs: 60000 }),

  overview: () => fetchJson<OverviewResponse>("/overview"),

  series: () => fetchJson<SeriesListResponse>("/series"),

  summary: () => fetchJson<BacktestSummary>("/summary"),

  async forecast(ids: string[]): Promise<ForecastResponse> {
    const key = ids.join(",");
    const cached = forecastCache.get(key);
    if (cached) return cached;
    const data = await fetchJson<ForecastResponse>("/forecast", {
      method: "POST",
      body: JSON.stringify({ ids, include_history: true }),
      timeoutMs: 30000,
    });
    forecastCache.set(key, data);
    return data;
  },

  async explain(seriesId: string): Promise<ExplainResponse> {
    const cached = explainCache.get(seriesId);
    if (cached) return cached;
    const data = await fetchJson<ExplainResponse>(
      `/explain/${encodeURIComponent(seriesId)}`,
      { timeoutMs: 30000 }
    );
    explainCache.set(seriesId, data);
    return data;
  },
};
