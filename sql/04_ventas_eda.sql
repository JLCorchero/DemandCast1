-- 04. Tabla para la exploración: sales_daily hasta la fecha de corte de la EDA.
--
-- Corte (decisión aprobada el 2026-11-20): 2016-01-31 (d_1829). Los 112 días siguientes
-- (d_1830..d_1941) son las 4 ventanas de backtesting de 28 días y no se miran al explorar,
-- para que las decisiones de features no se contaminen con los datos de test.
-- La fecha llega como variable de DuckDB (getvariable('eda_cutoff')) para que los tests
-- puedan usar otra sobre el mini-dataset.
--
-- store_closed: días en los que la tienda no vende nada en ninguna serie (p. ej. Navidad).
-- Esos ceros no son demanda, así que las consultas de estacionalidad, eventos y SNAP los
-- excluyen.

CREATE OR REPLACE TABLE sales_eda AS
WITH daily_store_sales AS (
    SELECT date, SUM(sales) AS store_sales
    FROM sales_daily
    WHERE date <= getvariable('eda_cutoff')
    GROUP BY date
)
SELECT
    s.*,
    t.store_sales = 0 AS store_closed
FROM sales_daily AS s
JOIN daily_store_sales AS t
    ON s.date = t.date
ORDER BY s.id, s.date;
