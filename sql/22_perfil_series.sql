-- 22. Perfil histórico fijo de cada serie para analizar el naive estacional.
--
-- Se calcula únicamente con sales_eda, que termina en el origen de W1. Antes de ejecutar esta
-- consulta hay que registrar:
--   series_catalog(id, cat_id, dept_id): catálogo evaluado, también contiene la serie lanzada
--   tras el corte de EDA; sus columnas de perfil quedan NULL.
--   series_classes(id, demand_class): resultado de sql/20_clase_por_serie.sql, para reutilizar
--   exactamente sus umbrales ADI/CV² sin duplicarlos aquí.
--
-- Las ventas de los días con store_closed no representan demanda y se excluyen de todos los
-- cálculos. Las métricas de ventana miran los últimos 364 días de cada serie: 28 recientes y
-- los 336 inmediatamente anteriores.
--
-- weekly_strength es ε² (épsilon cuadrado), no η²: η² = SSB / SST sale positivo aunque no haya
-- patrón semanal (su esperanza sin efecto es (k − 1) / (n − 1) ≈ 6/363 con 364 días). ε² le
-- resta ese sesgo: (SSB − (k − 1) · SSW / (n − k)) / SST, con k = días de la semana presentes.
-- Vale 1 con un patrón semanal puro, ≈ 0 sin patrón, y puede ser ligeramente negativo.

WITH history AS (
    SELECT id, sales, wday, date
    FROM sales_eda
    WHERE NOT coalesce(store_closed, FALSE)
),
series_dates AS (
    SELECT
        id,
        MAX(date) AS last_date,
        COUNT(*) AS history_days
    FROM history
    GROUP BY id
),
recent AS (
    SELECT h.id, h.sales, h.wday, h.date, d.last_date
    FROM history AS h
    JOIN series_dates AS d USING (id)
    WHERE h.date > d.last_date - INTERVAL 364 DAYS
      AND h.date <= d.last_date
),
recent_totals AS (
    SELECT
        id,
        COUNT(*) AS n_days,
        AVG(sales) AS mean_sales,
        AVG(CAST(sales = 0 AS INTEGER)) AS zero_share,
        AVG(sales) FILTER (WHERE date > last_date - INTERVAL 28 DAYS) AS recent_mean,
        AVG(sales) FILTER (WHERE date <= last_date - INTERVAL 28 DAYS) AS previous_mean
    FROM recent
    GROUP BY id
),
recent_variance AS (
    SELECT r.id, SUM((r.sales - t.mean_sales) ^ 2) AS total_variance
    FROM recent AS r
    JOIN recent_totals AS t USING (id)
    GROUP BY r.id
),
weekday_means AS (
    SELECT id, wday, COUNT(*) AS n_days, AVG(sales) AS mean_sales
    FROM recent
    GROUP BY id, wday
),
weekly_explained AS (
    SELECT
        w.id,
        COUNT(*) AS n_weekdays,
        SUM(w.n_days * (w.mean_sales - t.mean_sales) ^ 2) AS explained_variance
    FROM weekday_means AS w
    JOIN recent_totals AS t USING (id)
    GROUP BY w.id
),
profile AS (
    SELECT
        t.id,
        t.mean_sales,
        t.zero_share,
        CASE
            WHEN t.n_days < 56 OR v.total_variance = 0 THEN NULL
            ELSE (
                w.explained_variance
                - (w.n_weekdays - 1)
                * (v.total_variance - w.explained_variance) / (t.n_days - w.n_weekdays)
            ) / v.total_variance
        END AS weekly_strength,
        CASE
            WHEN t.previous_mean = 0 THEN NULL
            ELSE t.recent_mean / t.previous_mean
        END AS trend_ratio,
        d.history_days
    FROM recent_totals AS t
    JOIN series_dates AS d USING (id)
    JOIN recent_variance AS v USING (id)
    JOIN weekly_explained AS w USING (id)
)
SELECT
    c.id,
    c.cat_id,
    c.dept_id,
    cl.demand_class,
    p.mean_sales,
    p.zero_share,
    p.weekly_strength,
    p.trend_ratio,
    p.history_days
FROM series_catalog AS c
LEFT JOIN profile AS p USING (id)
LEFT JOIN series_classes AS cl USING (id)
ORDER BY c.id;
