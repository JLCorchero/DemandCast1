-- 12. ¿Cómo evolucionan las ventas mes a mes y respecto al mismo mes del año anterior?
--
-- n_days cuenta los días con la tienda abierta y avisa de los meses incompletos (enero de
-- 2011 empieza el día 29). La variación interanual se calcula con unidades medias por día
-- abierto, para no penalizar meses más cortos ni los que incluyen Navidad.
-- active_series muestra cuántos productos había a la venta: parte del crecimiento viene de
-- lanzamientos, no de más ventas por producto.

WITH monthly AS (
    SELECT
        cat_id,
        year,
        month,
        COUNT(DISTINCT date) FILTER (WHERE NOT store_closed) AS n_days,
        COUNT(DISTINCT id) AS active_series,
        SUM(sales) AS units,
        SUM(sales * sell_price) AS revenue
    FROM sales_eda
    GROUP BY cat_id, year, month
)
SELECT
    cat_id,
    year,
    month,
    n_days,
    active_series,
    units,
    ROUND(revenue, 2) AS revenue,
    ROUND(units / n_days, 2) AS units_per_day,
    ROUND(
        100 * ((units / n_days) / MAX(units / n_days) OVER w - 1), 2
    ) AS units_per_day_yoy_pct
FROM monthly
-- Marco RANGE de exactamente 12 meses atrás sobre year * 12 + month: si ese mes no existe,
-- el resultado es NULL en lugar de comparar con otro mes equivocado (como haría LAG).
WINDOW w AS (
    PARTITION BY cat_id ORDER BY year * 12 + month
    RANGE BETWEEN 12 PRECEDING AND 12 PRECEDING
)
ORDER BY cat_id, year, month;
