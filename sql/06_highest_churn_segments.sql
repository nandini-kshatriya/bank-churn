-- Which segments of at least 100 customers have the highest churn,
-- and what share of all churners do they hold?
WITH segments AS (
    SELECT
        Geography AS country,
        CASE WHEN Age < 45 THEN 'Under 45' ELSE '45 and over' END AS age_group,
        CASE WHEN IsActiveMember = 1 THEN 'Active' ELSE 'Inactive' END AS activity,
        COUNT(*) AS customers,
        SUM(Exited) AS churners
    FROM churn
    GROUP BY country, age_group, activity
)
SELECT
    country,
    age_group,
    activity,
    customers,
    ROUND(churners * 100.0 / customers, 1) AS churn_rate_pct,
    ROUND(churners * 100.0 / SUM(churners) OVER (), 1) AS share_of_churners_pct
FROM segments
WHERE customers >= 100
ORDER BY churn_rate_pct DESC
LIMIT 5;
