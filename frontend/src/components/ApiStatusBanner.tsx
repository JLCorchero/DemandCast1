import { AlertCircle, Loader2, RefreshCw } from "lucide-react";

interface ApiStatusBannerProps {
  status: "waking" | "ready" | "error";
  elapsedSeconds: number;
  errorMessage: string | null;
  onRetry: () => void;
}

export function ApiStatusBanner({
  status,
  elapsedSeconds,
  errorMessage,
  onRetry,
}: ApiStatusBannerProps) {
  if (status === "ready") return null;

  if (status === "waking") {
    return (
      <div
        role="status"
        aria-live="polite"
        className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-indigo-500/30 bg-indigo-500/10 px-4 py-3 text-sm text-indigo-800 dark:text-indigo-200">
        <div className="flex items-center gap-3">
          <Loader2 aria-hidden="true" className="h-4 w-4 animate-spin text-indigo-500" />
          <div>
            <span className="font-semibold">Despertando la API en Azure…</span>{" "}
            <span className="text-indigo-700/80 dark:text-indigo-300/80">
              Escala a cero para costar 0 €/mes (arranque en frío ~25 s · {elapsedSeconds} s).
              Mientras tanto puedes explorar <strong>Backtesting</strong> y el{" "}
              <strong>Simulador What-If</strong>.
            </span>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div
      role="alert"
      className="mb-6 flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-rose-500/30 bg-rose-500/10 px-4 py-3 text-sm text-rose-800 dark:text-rose-200">
      <div className="flex items-center gap-3">
        <AlertCircle aria-hidden="true" className="h-4 w-4 shrink-0 text-rose-500" />
        <div>
          <span className="font-semibold">API no disponible:</span>{" "}
          <span>{errorMessage || "No se pudo conectar con el servidor."}</span>
        </div>
      </div>
      <button
        type="button"
        onClick={onRetry}
        className="inline-flex items-center gap-1.5 rounded-xl bg-rose-600 px-3 py-1.5 text-xs font-medium text-white transition hover:bg-rose-500"
      >
        <RefreshCw aria-hidden="true" className="h-3.5 w-3.5" />
        Reintentar
      </button>
    </div>
  );
}
