-- 05. Esqueleto de los días futuros (se ejecuta justo antes de 06_features.sql): una fila por
-- serie y por día del calendario POSTERIOR al último día con ventas de sales_daily (con M5 real:
-- d_1942-d_1969, 2016-05-23 a 2016-06-19), con calendario y precio de raw_calendar / raw_prices.
--
-- Es solo el esqueleto: no calcula ninguna feature. Las fórmulas (price_change_pct,
-- price_rel_max, days_since_launch) viven UNA sola vez en 06_features.sql, que las aplica a
-- sales_daily + future_days a la vez (así la historia cuenta para el cambio de precio, el máximo
-- y la antigüedad de los días futuros) y reparte el resultado en features_daily (observado, sin
-- cambios) y future_features (futuro).
--
-- Columnas: las de sales_daily salvo `weekday` y `sales` (el futuro no tiene ventas).
-- Series: las de sales_daily (todas llegan al último día con ventas, sin huecos).
-- sell_price puede ser NULL si M5 no trae precio para esa semana; 06_features no lo rellena.

CREATE OR REPLACE TABLE future_days AS
WITH series AS (
    SELECT id, item_id, dept_id, cat_id, store_id
    FROM sales_daily
    GROUP BY id, item_id, dept_id, cat_id, store_id
)
SELECT
    s.id,
    s.item_id,
    s.dept_id,
    s.cat_id,
    s.store_id,
    c.date,
    c.d,
    c.wm_yr_wk,
    c.wday,
    c.month,
    c.year,
    c.event_name_1,
    c.event_type_1,
    c.event_name_2,
    c.event_type_2,
    c.snap_ca,
    p.sell_price
FROM series AS s
CROSS JOIN raw_calendar AS c
LEFT JOIN raw_prices AS p
    ON s.store_id = p.store_id
    AND s.item_id = p.item_id
    AND c.wm_yr_wk = p.wm_yr_wk
WHERE c.date > (SELECT MAX(date) FROM sales_daily)
ORDER BY s.id, c.date;
