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

export const DEFAULT_API_URL =
  "https://demandcast-api.blackocean-2254d834.spaincentral.azurecontainerapps.io";

export function getApiBaseUrl(): string {
  const runtimeUrl = window.__DEMANDCAST_CONFIG__?.API_URL;
  const envUrl = import.meta.env.VITE_API_URL as string | undefined;
  return (runtimeUrl || envUrl || DEFAULT_API_URL).replace(/\/+$/, "");
}

export class ApiError extends Error {
  status: number;
  constructor(status: number, message: string) {
    super(message);
    this.status = status;
  }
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
      throw new ApiError(response.status, detail);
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
  health: (timeoutMs = 60000) =>
    fetchJson<HealthResponse>("/health", { method: "GET", timeoutMs }),

  overview: () => fetchJson<OverviewResponse>("/overview", { method: "GET" }),

  series: () => fetchJson<SeriesListResponse>("/series", { method: "GET" }),

  summary: () => fetchJson<BacktestSummary>("/summary", { method: "GET" }),

  async forecast(ids: string[], includeHistory = true): Promise<ForecastResponse> {
    const key = `${ids.join(",")}|${includeHistory}`;
    const cached = forecastCache.get(key);
    if (cached) return cached;
    const data = await fetchJson<ForecastResponse>("/forecast", {
      method: "POST",
      body: JSON.stringify({ ids, include_history: includeHistory }),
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
      { method: "GET", timeoutMs: 30000 }
    );
    explainCache.set(seriesId, data);
    return data;
  },
};
