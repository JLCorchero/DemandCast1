-- 02. Pasa las ventas de formato ancho a largo: una fila por serie y día.
-- 3.049 series x 1.941 días = 5.918.109 filas con los datos reales.
-- El formato largo es el que necesitan los joins con calendario y precios, los lags y LightGBM.

CREATE OR REPLACE TABLE sales_long AS
SELECT
    id,
    item_id,
    dept_id,
    cat_id,
    store_id,
    d,
    sales::INTEGER AS sales
FROM (
    UNPIVOT raw_sales
    ON COLUMNS('^d_[0-9]+$')
    INTO NAME d VALUE sales
);
