-- 19. ¿Cuántos productos se lanzan durante el periodo y cuánta historia tienen?
--
-- La historia de una serie son sus días observados hasta el corte de la EDA. Con menos de
-- 56 días no hay sitio para un lag de 28 días más una media móvil de 28: esas series
-- necesitarán un tratamiento especial en el backtesting. Con menos de 365 no hay
-- estacionalidad anual que aprender.

WITH per_series AS (
    SELECT id, cat_id, MIN(date) AS first_date, COUNT(*) AS history_days
    FROM sales_eda
    GROUP BY id, cat_id
)
SELECT
    cat_id,
    COUNT(*) AS n_series,
    COUNT(*) FILTER (WHERE first_date > (SELECT MIN(date) FROM sales_eda)) AS launched_later,
    MAX(first_date) AS last_launch,
    MEDIAN(history_days) AS median_history_days,
    MIN(history_days) AS min_history_days,
    COUNT(*) FILTER (WHERE history_days < 365) AS series_history_lt_365,
    COUNT(*) FILTER (WHERE history_days < 56) AS series_history_lt_56
FROM per_series
GROUP BY cat_id
ORDER BY cat_id;
