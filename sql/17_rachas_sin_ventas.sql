-- 17. ¿Hay productos con rachas largas sin ventas? (gaps and islands)
--
-- Técnica: dentro de cada serie, la diferencia entre el número de fila general y el número
-- de fila entre los días de la misma clase (venta / sin venta) es constante en cada racha
-- consecutiva, así que sirve de identificador de racha.
-- Una racha final larga puede ser un producto descatalogado o sin stock: el naive
-- predeciría cero y acertaría, pero un modelo global podría predecir ventas.

WITH flagged AS (
    SELECT
        id,
        cat_id,
        date,
        sales = 0 AS is_zero,
        ROW_NUMBER() OVER (PARTITION BY id ORDER BY date)
            - ROW_NUMBER() OVER (PARTITION BY id, sales = 0 ORDER BY date) AS run_id
    FROM sales_eda
),
zero_runs AS (
    SELECT id, cat_id, run_id, COUNT(*) AS run_length, MAX(date) AS run_end
    FROM flagged
    WHERE is_zero
    GROUP BY id, cat_id, run_id
),
per_series AS (
    SELECT
        s.id,
        s.cat_id,
        COALESCE(MAX(r.run_length), 0) AS max_zero_run,
        -- Racha que llega hasta el último día observado de la serie.
        COALESCE(MAX(r.run_length) FILTER (WHERE r.run_end = s.last_date), 0)
            AS trailing_zero_run
    FROM (SELECT id, cat_id, MAX(date) AS last_date FROM sales_eda GROUP BY id, cat_id) AS s
    LEFT JOIN zero_runs AS r
        ON s.id = r.id
    GROUP BY s.id, s.cat_id
)
SELECT
    cat_id,
    COUNT(*) AS n_series,
    MEDIAN(max_zero_run) AS median_max_zero_run,
    MAX(max_zero_run) AS longest_zero_run,
    COUNT(*) FILTER (WHERE max_zero_run >= 28) AS series_run_ge_28,
    COUNT(*) FILTER (WHERE max_zero_run >= 90) AS series_run_ge_90,
    COUNT(*) FILTER (WHERE trailing_zero_run >= 28) AS series_trailing_run_ge_28,
    MAX(trailing_zero_run) AS longest_trailing_zero_run
FROM per_series
GROUP BY cat_id
ORDER BY cat_id;
