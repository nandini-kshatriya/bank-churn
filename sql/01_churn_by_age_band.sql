-- How does churn change with age?
SELECT
    CASE
        WHEN Age < 30 THEN '18-29'
        WHEN Age < 45 THEN '30-44'
        WHEN Age < 60 THEN '45-59'
        ELSE '60+'
    END AS age_band,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100, 1) AS churn_rate_pct
FROM churn
GROUP BY age_band
ORDER BY age_band;
