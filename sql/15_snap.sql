-- 15. ¿Cuánto suben las ventas los días SNAP en cada categoría?
--
-- SNAP es la ayuda alimentaria de EE. UU.; en California se cobra unos días fijos al mes
-- (snap_ca = 1). Se compara la media de unidades diarias en días SNAP y sin SNAP, excluyendo
-- los días de tienda cerrada. Se espera efecto en FOODS y poco o ninguno en el resto.

WITH daily AS (
    SELECT cat_id, date, ANY_VALUE(snap_ca) AS snap_ca, SUM(sales) AS units
    FROM sales_eda
    WHERE NOT store_closed
    GROUP BY cat_id, date
)
SELECT
    cat_id,
    COUNT(*) FILTER (WHERE snap_ca = 1) AS snap_days,
    COUNT(*) FILTER (WHERE snap_ca = 0) AS no_snap_days,
    ROUND(AVG(units) FILTER (WHERE snap_ca = 1), 2) AS avg_units_snap,
    ROUND(AVG(units) FILTER (WHERE snap_ca = 0), 2) AS avg_units_no_snap,
    ROUND(
        100 * (AVG(units) FILTER (WHERE snap_ca = 1) / AVG(units) FILTER (WHERE snap_ca = 0) - 1),
        2
    ) AS snap_uplift_pct
FROM daily
GROUP BY cat_id
ORDER BY cat_id;
