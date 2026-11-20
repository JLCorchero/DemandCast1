-- 20. Clase de demanda de cada serie (ADI/CV², Syntetos-Boylan). Auxiliar del backtesting.
--
-- Devuelve una fila por serie (id, cat_id, demand_class) con la MISMA fórmula y los
-- mismos umbrales que la consulta 16 (ADI 1,32 y CV² 0,49; 'no_sales' si la serie no
-- tiene ningún día con venta). No se reutiliza la 16 porque devuelve agregados por
-- categoría y clase, y el runner necesita el mapeo id -> clase para evaluar por clase.
-- Se calcula sobre sales_eda, que termina en el origen de W1: anterior a todas las
-- ventanas de backtesting, así que usarla como agrupación fija no tiene fuga temporal.
-- Las series lanzadas tras el corte no aparecen: las métricas las agrupan en 'sin_clase'.

WITH per_series AS (
    SELECT
        id,
        cat_id,
        COUNT(*) AS n_days,
        COUNT(*) FILTER (WHERE sales > 0) AS n_sale_days,
        AVG(sales) FILTER (WHERE sales > 0) AS mean_nonzero,
        STDDEV_POP(sales) FILTER (WHERE sales > 0) AS std_nonzero
    FROM sales_eda
    GROUP BY id, cat_id
)
SELECT
    id,
    cat_id,
    CASE
        WHEN n_sale_days = 0 THEN 'no_sales'
        WHEN n_days / n_sale_days < 1.32 AND (std_nonzero / mean_nonzero) ^ 2 < 0.49
            THEN 'smooth'
        WHEN n_days / n_sale_days >= 1.32 AND (std_nonzero / mean_nonzero) ^ 2 < 0.49
            THEN 'intermittent'
        WHEN n_days / n_sale_days < 1.32 THEN 'erratic'
        ELSE 'lumpy'
    END AS demand_class
FROM per_series
ORDER BY id;
