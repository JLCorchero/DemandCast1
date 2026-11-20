-- 13. ¿Qué peso tiene cada día de la semana en las ventas de cada categoría?
--
-- Se suman las unidades de la categoría por fecha y se promedian por día de la semana.
-- index = media del día / media de todos los días (1,20 = un 20 % por encima de lo normal).
-- Se excluyen los días de tienda cerrada: sus ceros no son demanda.

WITH daily AS (
    SELECT cat_id, date, ANY_VALUE(wday) AS wday, ANY_VALUE(weekday) AS weekday,
           SUM(sales) AS units
    FROM sales_eda
    WHERE NOT store_closed
    GROUP BY cat_id, date
)
SELECT
    cat_id,
    wday,
    weekday,
    COUNT(*) AS n_days,
    ROUND(AVG(units), 2) AS avg_units,
    ROUND(AVG(units) / ANY_VALUE(cat_avg), 3) AS index
FROM (SELECT *, AVG(units) OVER (PARTITION BY cat_id) AS cat_avg FROM daily)
GROUP BY cat_id, wday, weekday
ORDER BY cat_id, wday;
