-- Are zero balances spread evenly, and do those customers churn differently?
SELECT
    Geography AS country,
    CASE WHEN Balance = 0 THEN 'Zero' ELSE 'Above zero' END AS balance_group,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100, 1) AS churn_rate_pct
FROM churn
GROUP BY country, balance_group
ORDER BY country, balance_group;
