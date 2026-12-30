-- Does holding more products go with lower churn?
SELECT
    NumOfProducts AS products,
    COUNT(*) AS customers,
    ROUND(AVG(Exited) * 100, 1) AS churn_rate_pct
FROM churn
GROUP BY products
ORDER BY products;
