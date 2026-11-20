-- 11. Pareto: ¿qué porcentaje de productos genera el 80 % de los ingresos?
--
-- Se ordenan los productos de más a menos ingresos y se cuenta cuántos hacen falta para
-- llegar al 80 %: un producto cuenta si los anteriores aún no suman el 80 %. Se calcula
-- para cada categoría y para la tienda entera (scope = 'TOTAL').

WITH item_revenue AS (
    SELECT cat_id, id, SUM(sales * sell_price) AS revenue
    FROM sales_eda
    GROUP BY cat_id, id
),
scoped AS (
    SELECT cat_id AS scope, id, revenue FROM item_revenue
    UNION ALL
    SELECT 'TOTAL' AS scope, id, revenue FROM item_revenue
),
ranked AS (
    SELECT
        scope,
        revenue,
        -- Cuota acumulada de los productos anteriores (sin incluir el actual).
        COALESCE(
            SUM(revenue) OVER (
                PARTITION BY scope ORDER BY revenue DESC, id
                ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ),
            0
        ) / SUM(revenue) OVER (PARTITION BY scope) AS previous_share
    FROM scoped
)
SELECT
    scope,
    COUNT(*) AS n_items,
    COUNT(*) FILTER (WHERE previous_share < 0.8) AS items_for_80pct,
    ROUND(100 * COUNT(*) FILTER (WHERE previous_share < 0.8) / COUNT(*), 2) AS pct_items_for_80pct
FROM ranked
GROUP BY scope
ORDER BY scope = 'TOTAL', scope;
