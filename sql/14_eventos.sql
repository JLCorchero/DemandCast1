-- 14. ¿Cómo cambian las ventas en días con evento y cuándo cierra la tienda?
--
-- Cada fecha se clasifica como 'Tienda cerrada' (no se vende nada en toda la tienda), por el
-- tipo de su primer evento (Sporting, Cultural, National, Religious) o 'Sin evento'.
-- index = media de unidades diarias de ese tipo de día / media en días sin evento.

WITH daily AS (
    SELECT
        cat_id,
        date,
        CASE
            WHEN ANY_VALUE(store_closed) THEN 'Tienda cerrada'
            ELSE COALESCE(ANY_VALUE(event_type_1), 'Sin evento')
        END AS day_type,
        SUM(sales) AS units
    FROM sales_eda
    GROUP BY cat_id, date
),
by_type AS (
    SELECT cat_id, day_type, COUNT(*) AS n_days, AVG(units) AS avg_units
    FROM daily
    GROUP BY cat_id, day_type
)
SELECT
    cat_id,
    day_type,
    n_days,
    ROUND(avg_units, 2) AS avg_units,
    ROUND(
        avg_units / MAX(avg_units) FILTER (WHERE day_type = 'Sin evento')
            OVER (PARTITION BY cat_id),
        3
    ) AS index
FROM by_type
ORDER BY cat_id, day_type;
