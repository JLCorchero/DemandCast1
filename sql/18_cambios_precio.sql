-- 18. ¿Con qué frecuencia y cuánto cambian los precios?
--
-- El precio es semanal, así que se toma una fila por serie y semana y se compara con la
-- semana anterior. Un cambio es cualquier diferencia distinta de cero. Alimenta las features
-- de "cambio de precio" de la fase 3.

WITH weekly AS (
    SELECT DISTINCT id, cat_id, wm_yr_wk, sell_price
    FROM sales_eda
),
changes AS (
    SELECT
        id,
        cat_id,
        sell_price / LAG(sell_price) OVER (PARTITION BY id ORDER BY wm_yr_wk) - 1 AS pct_change
    FROM weekly
)
SELECT
    cat_id,
    COUNT(DISTINCT id) AS n_series,
    ROUND(100 * COUNT(DISTINCT id) FILTER (WHERE pct_change <> 0) / COUNT(DISTINCT id), 2)
        AS pct_series_with_change,
    COUNT(*) FILTER (WHERE pct_change <> 0) AS n_changes,
    COUNT(*) FILTER (WHERE pct_change < 0) AS n_decreases,
    COUNT(*) FILTER (WHERE pct_change > 0) AS n_increases,
    ROUND(100 * MEDIAN(ABS(pct_change)) FILTER (WHERE pct_change <> 0), 2)
        AS median_abs_pct_change
FROM changes
GROUP BY cat_id
ORDER BY cat_id;
