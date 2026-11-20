-- 10. ¿Cuánto vende cada categoría y departamento, en unidades y en euros?
--
-- Ingresos = unidades × precio de venta de esa semana. M5 da precios en dólares; en el
-- proyecto se tratan como euros (supuesto documentado). Lee de sales_eda (hasta el corte).

WITH by_dept AS (
    SELECT
        cat_id,
        dept_id,
        COUNT(DISTINCT id) AS n_series,
        SUM(sales) AS units,
        SUM(sales * sell_price) AS revenue
    FROM sales_eda
    GROUP BY cat_id, dept_id
)
SELECT
    cat_id,
    dept_id,
    n_series,
    units,
    ROUND(revenue, 2) AS revenue,
    ROUND(100 * units / SUM(units) OVER (), 2) AS units_share_pct,
    ROUND(100 * revenue / SUM(revenue) OVER (), 2) AS revenue_share_pct,
    ROUND(revenue / units, 2) AS avg_price
FROM by_dept
ORDER BY revenue DESC;
