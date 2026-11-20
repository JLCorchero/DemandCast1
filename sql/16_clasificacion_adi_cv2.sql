-- 16. ¿Qué tipo de demanda tiene cada producto? Clasificación ADI/CV² (Syntetos-Boylan).
--
-- ADI = días observados / días con venta (cada cuánto se vende de media).
-- CV² = (desviación / media)² de las ventas en los días con venta (cuánto varía la cantidad).
-- Umbrales clásicos: ADI 1,32 y CV² 0,49.
--   smooth: frecuente y estable · intermittent: poco frecuente y estable
--   erratic: frecuente y variable · lumpy: poco frecuente y variable
-- Importa para el modelo: los naive y las medias funcionan distinto en cada tipo.

WITH per_series AS (
    SELECT
        id,
        cat_id,
        COUNT(*) AS n_days,
        COUNT(*) FILTER (WHERE sales > 0) AS n_sale_days,
        AVG(sales) FILTER (WHERE sales > 0) AS mean_nonzero,
        STDDEV_POP(sales) FILTER (WHERE sales > 0) AS std_nonzero
    FROM sales_eda
    GROUP BY id, cat_id
),
classified AS (
    SELECT
        cat_id,
        CASE
            WHEN n_sale_days = 0 THEN 'no_sales'
            WHEN n_days / n_sale_days < 1.32 AND (std_nonzero / mean_nonzero) ^ 2 < 0.49
                THEN 'smooth'
            WHEN n_days / n_sale_days >= 1.32 AND (std_nonzero / mean_nonzero) ^ 2 < 0.49
                THEN 'intermittent'
            WHEN n_days / n_sale_days < 1.32 THEN 'erratic'
            ELSE 'lumpy'
        END AS demand_class
    FROM per_series
)
SELECT
    cat_id,
    demand_class,
    COUNT(*) AS n_series,
    ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY cat_id), 2) AS pct_series
FROM classified
GROUP BY cat_id, demand_class
ORDER BY cat_id, demand_class;
