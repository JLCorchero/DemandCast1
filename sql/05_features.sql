-- 05. Tabla de features del modelo: una fila por serie y día, con el objetivo (sales) y las
-- features, calculadas sobre TODO el periodo de sales_daily. No depende del origen de ninguna
-- ventana de backtesting, porque ninguna feature de ventas mira a menos de 28 días (ver abajo).
--
-- Por qué no hay fuga temporal (decisión aprobada el 2026-11-20): el modelo predice los 28 días
-- del horizonte de una vez, así que cualquier feature de ventas de la fila t solo usa ventas de
-- t-28 o anteriores. Con el origen en el día o, el primer día predicho es o+1, y t-28 <= o para
-- todo t del horizonte: la historia necesaria ya estaba disponible en el origen.
--
-- Grupos de columnas:
--   Claves y objetivo   id, item_id, dept_id, cat_id, date, d, sales.
--   store_closed        Día sin ventas en toda la tienda (misma regla que sql/04, pero sobre todo
--                       sales_daily). Las filas se conservan; el modelo las filtra al entrenar
--                       (no son demanda cero, son tienda cerrada: Navidad).
--   Calendario          Del día objetivo; es conocido de antemano. is_event = hay evento 1 o 2.
--   Precio              Del día objetivo; la tienda lo fija con antelación (como en M5).
--                         price_change_pct: cambio en % frente a la semana Walmart anterior de la
--                           misma serie (NULL en la primera semana).
--                         price_rel_max: precio / precio máximo de la serie hasta esa fecha.
--   Antigüedad          days_since_launch: días desde la primera fila de la serie (0 el primer día).
--   Lags de ventas      lag_28, lag_35, lag_42, lag_49, lag_56: ventas de hace exactamente N días.
--   Medias y dispersión rmean_N_lag28 = media de las ventas entre t-28-(N-1) y t-28;
--                       rstd_28_lag28 = desviación típica muestral en la ventana de 28 días.
--
-- Reglas de cálculo:
--   - Las ventas de los días store_closed cuentan como NULL en lags y medias (las agregaciones
--     ignoran los NULL): un 0 de Navidad no es demanda.
--   - Las ventanas se definen por FECHA (RANGE con INTERVAL), no por número de filas: un hueco
--     nunca desplaza un lag. Si el día t-N no existe, el lag es NULL.
--   - Al inicio de la serie las ventanas son parciales: la media usa los días disponibles y es
--     NULL solo si no hay ninguno; la desviación necesita al menos 2 valores.
--   - price_change_pct compara con la semana Walmart anterior que existe en la serie (no con
--     wm_yr_wk - 1, que no vale al cambiar de año Walmart: 11152 -> 11201).

CREATE OR REPLACE TABLE features_daily AS
WITH store_days AS (
    SELECT date, SUM(sales) = 0 AS store_closed
    FROM sales_daily
    GROUP BY date
),
weekly_prices AS (
    -- El precio es constante dentro de una semana Walmart; se compara con la semana anterior.
    SELECT
        id,
        wm_yr_wk,
        MIN(sell_price) AS sell_price,
        LAG(MIN(sell_price)) OVER (PARTITION BY id ORDER BY wm_yr_wk) AS previous_week_price
    FROM sales_daily
    GROUP BY id, wm_yr_wk
),
base AS (
    SELECT
        s.id,
        s.item_id,
        s.dept_id,
        s.cat_id,
        s.date,
        s.d,
        s.sales,
        t.store_closed,
        s.wday,
        s.month,
        s.year,
        EXTRACT(day FROM s.date)::TINYINT AS day_of_month,
        WEEKOFYEAR(s.date)::TINYINT AS week_of_year,
        s.snap_ca,
        s.event_name_1,
        s.event_type_1,
        (s.event_name_1 IS NOT NULL OR s.event_name_2 IS NOT NULL) AS is_event,
        s.sell_price,
        (s.sell_price / p.previous_week_price - 1) * 100 AS price_change_pct,
        -- Ventas que cuentan para lags y medias: NULL en los días de tienda cerrada.
        CASE WHEN t.store_closed THEN NULL ELSE s.sales END AS open_sales
    FROM sales_daily AS s
    JOIN store_days AS t
        ON s.date = t.date
    JOIN weekly_prices AS p
        ON s.id = p.id
        AND s.wm_yr_wk = p.wm_yr_wk
)
SELECT
    id,
    item_id,
    dept_id,
    cat_id,
    date,
    d,
    sales,
    store_closed,
    wday,
    month,
    year,
    day_of_month,
    week_of_year,
    snap_ca,
    event_name_1,
    event_type_1,
    is_event,
    sell_price,
    price_change_pct,
    sell_price / MAX(sell_price) OVER (
        PARTITION BY id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    ) AS price_rel_max,
    DATE_DIFF('day', MIN(date) OVER (PARTITION BY id), date) AS days_since_launch,
    -- Lags: el marco abarca exactamente un día (hace N días); MAX devuelve su valor, o NULL si
    -- ese día no existe o era de tienda cerrada.
    MAX(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 28 DAYS PRECEDING AND INTERVAL 28 DAYS PRECEDING
    ) AS lag_28,
    MAX(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 35 DAYS PRECEDING AND INTERVAL 35 DAYS PRECEDING
    ) AS lag_35,
    MAX(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 42 DAYS PRECEDING AND INTERVAL 42 DAYS PRECEDING
    ) AS lag_42,
    MAX(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 49 DAYS PRECEDING AND INTERVAL 49 DAYS PRECEDING
    ) AS lag_49,
    MAX(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 56 DAYS PRECEDING AND INTERVAL 56 DAYS PRECEDING
    ) AS lag_56,
    -- Medias sobre el lag 28: ventana de N días que termina en t-28 (de t-28-(N-1) a t-28).
    AVG(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 34 DAYS PRECEDING AND INTERVAL 28 DAYS PRECEDING
    ) AS rmean_7_lag28,
    AVG(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 55 DAYS PRECEDING AND INTERVAL 28 DAYS PRECEDING
    ) AS rmean_28_lag28,
    AVG(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 83 DAYS PRECEDING AND INTERVAL 28 DAYS PRECEDING
    ) AS rmean_56_lag28,
    STDDEV_SAMP(open_sales) OVER (
        PARTITION BY id ORDER BY date
        RANGE BETWEEN INTERVAL 55 DAYS PRECEDING AND INTERVAL 28 DAYS PRECEDING
    ) AS rstd_28_lag28
FROM base
ORDER BY id, date;
