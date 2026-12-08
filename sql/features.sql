-- Витрина признаков клиентов: DuckDB строит её прямо поверх файлов Parquet.
-- Подстановки {{RAW_DIR}} и {{SNAPSHOT}} выполняет src/data/features.py.
-- Корректность по времени: используются только события строго до даты снимка.
WITH tx AS (
    SELECT
        customer_id,
        CAST(order_date AS DATE)                                   AS order_date,
        amount,
        discount_amt,
        amount - discount_amt                                      AS net_amount,
        category,
        date_diff('day', CAST(order_date AS DATE), DATE '{{SNAPSHOT}}') AS days_ago
    FROM read_parquet('{{RAW_DIR}}/transactions.parquet')
    WHERE CAST(order_date AS DATE) < DATE '{{SNAPSHOT}}'
),

-- RFM ---------------------------------------------------------------------------
rfm AS (
    SELECT
        customer_id,
        MIN(days_ago)                 AS recency_days,
        COUNT(*)                      AS frequency,
        SUM(net_amount)               AS monetary,
        AVG(net_amount)               AS avg_order_value,
        COALESCE(STDDEV_SAMP(net_amount), 0) AS order_value_std,
        MAX(days_ago)                 AS first_order_days_ago,
        COUNT(DISTINCT category)      AS n_categories
    FROM tx
    GROUP BY customer_id
),

-- Окна скорости покупок (7 / 30 / 90 дней и предыдущие 90 дней) ----------------------
windows AS (
    SELECT
        customer_id,
        COUNT(*) FILTER (WHERE days_ago <= 7)                     AS orders_7d,
        COUNT(*) FILTER (WHERE days_ago <= 30)                    AS orders_30d,
        COUNT(*) FILTER (WHERE days_ago <= 90)                    AS orders_90d,
        COUNT(*) FILTER (WHERE days_ago BETWEEN 91 AND 180)       AS orders_prev_90d,
        COALESCE(SUM(net_amount) FILTER (WHERE days_ago <= 30), 0)               AS spend_30d,
        COALESCE(SUM(net_amount) FILTER (WHERE days_ago <= 90), 0)               AS spend_90d,
        COALESCE(SUM(net_amount) FILTER (WHERE days_ago BETWEEN 91 AND 180), 0)  AS spend_prev_90d
    FROM tx
    GROUP BY customer_id
),

-- Чувствительность к скидкам ------------------------------------------------------------
disc AS (
    SELECT
        customer_id,
        AVG(CASE WHEN discount_amt > 0 THEN 1.0 ELSE 0.0 END)         AS discount_order_share,
        SUM(discount_amt) / NULLIF(SUM(amount), 0)                    AS discount_spend_share,
        COALESCE(AVG(discount_amt / amount) FILTER (WHERE discount_amt > 0), 0) AS avg_discount_depth,
        COALESCE(AVG(amount) FILTER (WHERE discount_amt > 0)
                 / NULLIF(AVG(amount) FILTER (WHERE discount_amt = 0), 0), 1.0) AS discount_aov_ratio
    FROM tx
    GROUP BY customer_id
),

-- Исторический отклик на промо (сглажен априорным Beta(0.8, 3.2)) ----------------
promo AS (
    SELECT
        customer_id,
        COUNT(*)                                         AS campaigns_received,
        SUM(responded)                                   AS campaigns_responded,
        (SUM(responded) + 0.8) / (COUNT(*) + 4.0)        AS promo_response_rate
    FROM read_parquet('{{RAW_DIR}}/campaign_history.parquet')
    WHERE CAST(sent_date AS DATE) < DATE '{{SNAPSHOT}}'
    GROUP BY customer_id
),

-- Последний отзыв / обращение в поддержку ---------------------------------------------------
latest_review AS (
    SELECT customer_id, review_text,
           date_diff('day', CAST(review_date AS DATE), DATE '{{SNAPSHOT}}') AS review_days_ago
    FROM (
        SELECT *, ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY review_date DESC) AS rn
        FROM read_parquet('{{RAW_DIR}}/reviews.parquet')
        WHERE CAST(review_date AS DATE) < DATE '{{SNAPSHOT}}'
    )
    WHERE rn = 1
)

SELECT
    c.customer_id,
    c.first_name,
    c.region,
    c.acquisition_channel AS channel,
    c.age,
    date_diff('day', CAST(c.signup_date AS DATE), DATE '{{SNAPSHOT}}') AS tenure_days,
    r.recency_days, r.frequency, r.monetary, r.avg_order_value, r.order_value_std,
    r.first_order_days_ago, r.n_categories,
    w.orders_7d, w.orders_30d, w.orders_90d, w.orders_prev_90d,
    w.spend_30d, w.spend_90d, w.spend_prev_90d,
    -- отношения скорости и тренды
    COALESCE((w.orders_7d / 7.0)  / NULLIF(w.orders_30d / 30.0, 0), 0) AS velocity_7_30,
    COALESCE((w.orders_30d / 30.0) / NULLIF(w.orders_90d / 90.0, 0), 0) AS velocity_30_90,
    (w.orders_90d - w.orders_prev_90d) / (w.orders_prev_90d + 1.0)      AS order_trend_90,
    (w.spend_90d - w.spend_prev_90d)   / (w.spend_prev_90d + 1.0)       AS spend_trend_90,
    (r.first_order_days_ago - r.recency_days) / NULLIF(r.frequency - 1, 0) AS avg_gap_days,
    r.recency_days / NULLIF((r.first_order_days_ago - r.recency_days) / NULLIF(r.frequency - 1, 0), 0)
        AS recency_gap_ratio,
    -- чувствительность к скидкам
    d.discount_order_share, COALESCE(d.discount_spend_share, 0) AS discount_spend_share,
    d.avg_discount_depth, d.discount_aov_ratio,
    -- исторический отклик на промо
    COALESCE(p.campaigns_received, 0)  AS campaigns_received,
    COALESCE(p.campaigns_responded, 0) AS campaigns_responded,
    COALESCE(p.promo_response_rate, 0.2) AS promo_response_rate,
    -- текст
    lr.review_text,
    lr.review_days_ago,
    CASE WHEN lr.review_text IS NULL THEN 0 ELSE 1 END AS has_review
FROM read_parquet('{{RAW_DIR}}/customers.parquet') c
JOIN rfm r USING (customer_id)
JOIN windows w USING (customer_id)
JOIN disc d USING (customer_id)
LEFT JOIN promo p USING (customer_id)
LEFT JOIN latest_review lr USING (customer_id)
ORDER BY c.customer_id
