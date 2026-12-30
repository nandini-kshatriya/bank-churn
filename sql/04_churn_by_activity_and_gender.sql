-- How do activity and gender combine?
SELECT
    CASE WHEN IsActiveMember = 1 THEN 'Active' ELSE 'Inactive' END AS activity,
    Gender AS gender,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100, 1) AS churn_rate_pct
FROM churn
GROUP BY activity, gender
ORDER BY churn_rate_pct DESC;
