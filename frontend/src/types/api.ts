export interface HealthResponse {
  status: string;
  model_version: string;
  origin: string;
  horizon: number;
  n_series: number;
  created_at: string;
}

export interface SeriesListItem {
  id: string;
  item_id: string;
  cat_id: string;
  days_since_last_sale: number | null;
  warning: string | null;
}

export interface SeriesListResponse {
  n_series: number;
  series: SeriesListItem[];
}

export interface ForecastPoint {
  date: string;
  h: number;
  mean: number;
  lo_80: number;
  hi_80: number;
  order_qty: number;
}

export interface HistoryPoint {
  date: string;
  sales: number;
}

export interface ForecastSeriesItem {
  id: string;
  item_id: string;
  cat_id: string;
  tau: number;
  days_since_last_sale: number | null;
  warning: string | null;
  forecast: ForecastPoint[];
  history: HistoryPoint[] | null;
}

export interface ForecastResponse {
  origin: string;
  model_version: string;
  interval_level: number;
  rounding_rule: string;
  series: ForecastSeriesItem[];
}

export interface ShapSummaryItem {
  feature: string;
  value: string;
  mean_shap: number;
  factor: number;
  mean_abs_shap: number;
}

export interface ShapDailyRow {
  date: string;
  h: number;
  base_value: number;
  raw_score: number;
  [phiKey: `phi_${string}`]: number;
}

export interface ExplainResponse {
  id: string;
  base_value: number;
  mean_forecast: number;
  summary: ShapSummaryItem[];
  daily: ShapDailyRow[];
}

export interface CategoryOverview {
  cat_id: string;
  n_series: number;
  n_warnings: number;
  tau: number;
  stockout_margin: number;
  overstock_rate: number;
  avg_days_since_last_sale: number | null;
}

export interface OverviewResponse {
  origin: string;
  horizon: number;
  model_version: string;
  n_series: number;
  n_warnings: number;
  stale_sales_days: number;
  categories: CategoryOverview[];
  warnings: SeriesListItem[];
}

export interface WindowMetric {
  W1: number;
  W2: number;
  W3: number;
  W4: number;
  mean: number;
}

export interface BacktestModelSummary {
  model: string;
  wape: WindowMetric;
  mae: WindowMetric;
  rmse: WindowMetric;
  cost_eur: WindowMetric;
  stockout_eur_mean: number;
  overstock_eur_mean: number;
}

export interface BootstrapRow {
  first: string;
  second: string;
  metric: "wape" | "eur";
  point: number;
  ci_low: number;
  ci_high: number;
  verdict: string;
}

export interface PolicyAssumption {
  stockout_margin: number;
  overstock_rate: number;
  tau: number;
}

export interface PolicySweepRow {
  policy: string;
  level: number | null;
  cat_id: string;
  backtest_window: string;
  shortage_value_eur: number;
  excess_value_eur: number;
  n_rows: number;
}

export interface OrderPolicySweep {
  levels: number[];
  rounding_rule: string;
  assumptions: Record<string, PolicyAssumption>;
  rows: PolicySweepRow[];
}

export interface BacktestSummary {
  generated_on: string;
  windows: ("W1" | "W2" | "W3" | "W4")[];
  models: BacktestModelSummary[];
  order_policy: {
    model: string;
    cost_eur: WindowMetric;
    saving_vs_direct_eur_mean: number;
    saving_vs_direct_pct: number;
    stockout_eur_mean: number;
    overstock_eur_mean: number;
  };
  bootstrap: BootstrapRow[];
  order_policy_sweep: OrderPolicySweep;
}
