-- 03. Tabla diaria limpia: ventas + calendario + precio, sin los días previos al lanzamiento.
--
-- Recorte (decisión aprobada el 2026-11-19): cada serie empieza en la primera semana en la que
-- el producto tiene precio en CA_1. Antes de esa semana el producto no estaba a la venta, así
-- que sus ceros no son demanda nula sino ausencia de producto, y contaminarían métricas y modelo.
-- Comprobado sobre los datos reales: desde esa semana no hay huecos de precio, por lo que
-- sell_price nunca queda nulo tras el recorte.

CREATE OR REPLACE TABLE sales_daily AS
WITH first_price_week AS (
    SELECT store_id, item_id, MIN(wm_yr_wk) AS first_wm_yr_wk
    FROM raw_prices
    GROUP BY store_id, item_id
)
SELECT
    s.id,
    s.item_id,
    s.dept_id,
    s.cat_id,
    s.store_id,
    c.date,
    s.d,
    c.wm_yr_wk,
    c.weekday,
    c.wday,
    c.month,
    c.year,
    c.event_name_1,
    c.event_type_1,
    c.event_name_2,
    c.event_type_2,
    c.snap_ca,
    p.sell_price,
    s.sales
FROM sales_long AS s
JOIN raw_calendar AS c
    ON s.d = c.d
JOIN first_price_week AS f
    ON s.store_id = f.store_id
    AND s.item_id = f.item_id
LEFT JOIN raw_prices AS p
    ON s.store_id = p.store_id
    AND s.item_id = p.item_id
    AND c.wm_yr_wk = p.wm_yr_wk
WHERE c.wm_yr_wk >= f.first_wm_yr_wk
ORDER BY s.id, c.date;
