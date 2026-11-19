-- 01. Carga los CSV en tablas raw_* sin transformar nada.
-- Las rutas llegan como variables (SET VARIABLE) desde src/demandcast/features/cargar_duckdb.py,
-- para poder ejecutar la misma consulta sobre los datos reales o sobre datos de test.

-- Ventas en formato ancho: una fila por serie y una columna por día (d_1..d_1941).
CREATE OR REPLACE TABLE raw_sales AS
SELECT *
FROM read_csv(getvariable('sales_path'), header = true);

-- Precios semanales por tienda y producto (wm_yr_wk = semana Walmart).
CREATE OR REPLACE TABLE raw_prices AS
SELECT
    store_id,
    item_id,
    wm_yr_wk::INTEGER AS wm_yr_wk,
    sell_price::DOUBLE AS sell_price
FROM read_csv(getvariable('prices_path'), header = true);

-- Calendario completo (d_1..d_1969). Los tipos se fijan para no depender de la inferencia.
CREATE OR REPLACE TABLE raw_calendar AS
SELECT
    date::DATE AS date,
    wm_yr_wk::INTEGER AS wm_yr_wk,
    weekday,
    wday::TINYINT AS wday,
    month::TINYINT AS month,
    year::SMALLINT AS year,
    d,
    event_name_1,
    event_type_1,
    event_name_2,
    event_type_2,
    snap_CA::TINYINT AS snap_ca
FROM read_csv(getvariable('calendar_path'), header = true, all_varchar = true);
