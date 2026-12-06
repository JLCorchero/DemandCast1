const esNumberCache = new Map<number, Intl.NumberFormat>();

function getFormatter(decimals: number): Intl.NumberFormat {
  let fmt = esNumberCache.get(decimals);
  if (!fmt) {
    fmt = new Intl.NumberFormat("es-ES", {
      minimumFractionDigits: decimals,
      maximumFractionDigits: decimals,
    });
    esNumberCache.set(decimals, fmt);
  }
  return fmt;
}

export function formatEs(value: number | null | undefined, decimals = 2, suffix = ""): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "n/d";
  return getFormatter(decimals).format(value) + suffix;
}

export function formatEuros(value: number | null | undefined, decimals = 0): string {
  return formatEs(value, decimals, " €");
}

export function formatPct(value: number | null | undefined, decimals = 1): string {
  return formatEs(value, decimals, " %");
}

export function formatDaysSinceLastSale(days: number | null): string {
  return days === null ? "Nunca ha vendido" : `${days} días`;
}

export function shortDate(isoDate: string): string {
  const parts = isoDate.split("-");
  if (parts.length !== 3) return isoDate;
  return `${parts[2]}/${parts[1]}`;
}

const MODEL_LABELS: Record<string, string> = {
  lightgbm_direct: "LightGBM directo",
  lightgbm_lag28: "LightGBM lag 28",
  moving_average_28: "Media móvil (28d)",
  seasonal_naive_7: "Naive estacional (7d)",
  naive: "Naive",
  "lightgbm_quantile pedido + CQR": "Pedido τ_c + CQR",
};

export function modelLabel(key: string): string {
  return MODEL_LABELS[key] || key;
}

export const CATEGORY_COLORS: Record<string, string> = {
  FOODS: "#6366f1",
  HOUSEHOLD: "#10b981",
  HOBBIES: "#f59e0b",
};

export const TOOLTIP_STYLE = {
  backgroundColor: "#0f172a",
  borderColor: "#1e293b",
  borderRadius: "12px",
  color: "#f8fafc",
  fontSize: "12px",
};

const FEATURE_LABELS: Record<string, string> = {
  mean_28: "Media ventas 28d",
  mean_56: "Media ventas 56d",
  mean_7: "Media ventas 7d",
  last_sales: "Última venta",
  std_28: "Desviación 28d",
  zero_share_28: "% ceros (28d)",
  days_since_last_sale: "Días sin venta",
  same_wday_last: "Mismo día sem. anterior",
  same_wday_mean_4: "Media 4 últimos mismos días",
  history_days: "Antigüedad historia",
  item_id: "Producto (item_id)",
  dept_id: "Departamento",
  cat_id: "Categoría",
  h: "Horizonte (h)",
  sell_price: "Precio venta",
  price_change_pct: "Cambio precio (%)",
  price_rel_max: "Precio rel. máximo",
  days_since_launch: "Días desde lanzamiento",
  wday: "Día de la semana",
  month: "Mes",
  snap_CA: "SNAP California",
  event_name_1: "Evento",
  event_type_1: "Tipo evento",
};

export function featureLabel(name: string): string {
  return FEATURE_LABELS[name] || name;
}
