-- 21. Conjunto de datos del modelo directo: una fila por (origen, serie, h).
--
-- No entra en PIPELINE_QUERIES (20+ = auxiliares): la ejecuta
-- features_origen.build_origin_dataset, que antes registra las tablas temporales:
--   origins(origin DATE)  : orígenes a construir (la genera training_origins o el llamador).
--   origin_ids(id VARCHAR): series a incluir; con ids=None se llena con TODAS las series.
--   target_days           : vista con los días que pueden ser objetivo y sus covariables. El
--                           backtesting la llena solo con features_daily; la previsión del
--                           futuro (build_future_dataset) con features_daily hasta el origen +
--                           future_features (sales NULL). Las features de ventas salen siempre
--                           de features_daily, con fechas <= origen.
--
-- Por qué (decisión aprobada el 2026-11-20): el modelo con lags ≥ 28 no veía las 4 semanas
-- previas al origen y perdía frente a la media móvil 28. Aquí las features de ventas se
-- calculan SOLO con ventas hasta el origen, y el día del horizonte h es una feature más.
--
-- Columnas:
--   Claves y objetivo  origin, id, item_id, dept_id, cat_id, date (= origin + h), h y sales
--                      (el objetivo: ventas del día origin + h). store_closed es del día
--                      objetivo y NO es feature: solo sirve para filtrar filas de entrenamiento.
--   Ventas hasta el    last_sales (día del origen), mean_7/28/56 y std_28 (ventanas de 7/28/56
--   origen             días que ACABAN en el origen), zero_share_28 (proporción de días a 0 en
--                      los últimos 28), days_since_last_sale (días desde la última venta > 0;
--                      NULL si nunca vendió), same_wday_last (ventas del mismo día de semana
--                      que el objetivo en la última semana observada: lo que repetiría el naive
--                      estacional), same_wday_mean_4 (media de ese día de semana en las últimas
--                      4 semanas), history_days (días observados hasta el origen),
--                      days_since_launch (del día objetivo).
--   Covariables del    wday, month, day_of_month, week_of_year, snap_ca, event_name_1,
--   día objetivo       event_type_1, is_event, sell_price, price_change_pct, price_rel_max
--                      (de features_daily: la tienda las fija de antemano).
--
-- Reglas:
--   - Sin fuga por construcción: las features de ventas solo miran fechas <= origen y el
--     objetivo está en origin + h (el modelo filtra entrenar con objetivos posteriores a su
--     propio origen; training_origins lo garantiza: o + 28 <= origen).
--   - Días de tienda cerrada: sus ventas cuentan como NULL (las agregaciones los ignoran);
--     un 0 de Navidad no es demanda. same_wday_last es NULL si ese día era cerrado.
--   - Ventanas por FECHA (RANGE con INTERVAL), no por número de filas: un hueco nunca
--     desplaza una media. Ventanas parciales al inicio de la serie: media de los días
--     disponibles; NULL solo si no hay ninguno (std_28 necesita >= 2).
--   - Filas: solo (origen, serie, h) cuyo día objetivo existe en target_days. Una serie
--     sin ninguna fila hasta el origen (lanzada después) queda con features de ventas NULL.
--   - open_sales se limita a date <= MAX(origen): el estado y los anclajes por día de semana
--     nunca necesitan fechas posteriores al mayor origen.

WITH open_sales AS (
    SELECT
        id,
        date,
        store_closed,
        CASE WHEN store_closed THEN NULL ELSE sales END AS open_sales
    FROM features_daily
    WHERE date <= (SELECT MAX(origin) FROM origins)
),
state AS (
    -- Estado "en el origen": las mismas ventanas calculadas para cada (serie, fecha), como si
    -- esa fecha fuera el origen. El LEFT JOIN final se queda solo con las fechas de origins.
    SELECT
        id,
        date,
        open_sales AS last_sales,
        AVG(open_sales) OVER (
            PARTITION BY id ORDER BY date
            RANGE BETWEEN INTERVAL 6 DAYS PRECEDING AND CURRENT ROW
        ) AS mean_7,
        AVG(open_sales) OVER (
            PARTITION BY id ORDER BY date
            RANGE BETWEEN INTERVAL 27 DAYS PRECEDING AND CURRENT ROW
        ) AS mean_28,
        AVG(open_sales) OVER (
            PARTITION BY id ORDER BY date
            RANGE BETWEEN INTERVAL 55 DAYS PRECEDING AND CURRENT ROW
        ) AS mean_56,
        STDDEV_SAMP(open_sales) OVER (
            PARTITION BY id ORDER BY date
            RANGE BETWEEN INTERVAL 27 DAYS PRECEDING AND CURRENT ROW
        ) AS std_28,
        AVG(CASE WHEN store_closed THEN NULL
                 WHEN open_sales = 0 THEN 1.0 ELSE 0.0 END) OVER (
            PARTITION BY id ORDER BY date
            RANGE BETWEEN INTERVAL 27 DAYS PRECEDING AND CURRENT ROW
        ) AS zero_share_28,
        MAX(CASE WHEN open_sales > 0 THEN date END) OVER (
            PARTITION BY id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS last_sale_date,
        COUNT(*) OVER (
            PARTITION BY id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
        ) AS history_days
    FROM open_sales
),
anchors AS (
    -- h = 1..28 y el día "ancla" del naive estacional: el mismo día de semana que el objetivo
    -- en la última semana observada. anchor = origin + h - 7*ceil(h/7), que con la división
    -- entera (h + 6) // 7 queda siempre en [origin-6, origin].
    SELECT
        o.origin,
        hs.h::TINYINT AS h,
        o.origin + (hs.h - 7 * ((hs.h + 6) // 7)) * INTERVAL 1 DAY AS anchor_date
    FROM origins AS o
    CROSS JOIN (SELECT UNNEST(range(1, 29)) AS h) AS hs(h)
),
targets AS (
    SELECT
        a.origin,
        a.h,
        a.anchor_date,
        f.id,
        f.item_id,
        f.dept_id,
        f.cat_id,
        f.date,
        f.sales,
        f.store_closed,
        f.days_since_launch,
        f.wday,
        f.month,
        f.day_of_month,
        f.week_of_year,
        f.snap_ca,
        f.event_name_1,
        f.event_type_1,
        f.is_event,
        f.sell_price,
        f.price_change_pct,
        f.price_rel_max
    FROM anchors AS a
    JOIN target_days AS f
        ON f.date = a.origin + a.h * INTERVAL 1 DAY
    JOIN origin_ids AS oi
        ON oi.id = f.id
)
SELECT
    t.origin,
    t.id,
    t.item_id,
    t.dept_id,
    t.cat_id,
    t.date,
    t.h,
    t.sales,
    t.store_closed,
    st.last_sales,
    st.mean_7,
    st.mean_28,
    st.mean_56,
    st.std_28,
    st.zero_share_28,
    DATE_DIFF('day', st.last_sale_date, st.date) AS days_since_last_sale,
    st.history_days,
    t.days_since_launch,
    wd0.open_sales AS same_wday_last,
    -- Media del día de semana en las 4 últimas semanas: las 4 apariciones del ancla hacia
    -- atrás, ignorando las que no existen o eran de tienda cerrada (NULL).
    (COALESCE(wd0.open_sales, 0) + COALESCE(wd1.open_sales, 0)
     + COALESCE(wd2.open_sales, 0) + COALESCE(wd3.open_sales, 0))
    / NULLIF(
        (wd0.open_sales IS NOT NULL)::INTEGER
        + (wd1.open_sales IS NOT NULL)::INTEGER
        + (wd2.open_sales IS NOT NULL)::INTEGER
        + (wd3.open_sales IS NOT NULL)::INTEGER,
        0
    ) AS same_wday_mean_4,
    t.wday,
    t.month,
    t.day_of_month,
    t.week_of_year,
    t.snap_ca,
    t.event_name_1,
    t.event_type_1,
    t.is_event,
    t.sell_price,
    t.price_change_pct,
    t.price_rel_max
FROM targets AS t
LEFT JOIN state AS st
    ON st.id = t.id
    AND st.date = t.origin
LEFT JOIN open_sales AS wd0
    ON wd0.id = t.id
    AND wd0.date = t.anchor_date
LEFT JOIN open_sales AS wd1
    ON wd1.id = t.id
    AND wd1.date = t.anchor_date - INTERVAL 7 DAY
LEFT JOIN open_sales AS wd2
    ON wd2.id = t.id
    AND wd2.date = t.anchor_date - INTERVAL 14 DAY
LEFT JOIN open_sales AS wd3
    ON wd3.id = t.id
    AND wd3.date = t.anchor_date - INTERVAL 21 DAY
ORDER BY t.origin, t.id, t.h;
