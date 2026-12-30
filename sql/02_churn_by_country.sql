-- Which country has the highest churn?
SELECT
    Geography AS country,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100, 1) AS churn_rate_pct
FROM churn
GROUP BY country
ORDER BY churn_rate_pct DESC;
