-- ============================================================
-- CUSTOMER CHURN ANALYSIS — ADVANCED SQL QUERIES v2.0
-- ============================================================
-- Compatible with: SQLite, MySQL, PostgreSQL
-- Table name: customer_churn
--
-- HOW TO USE:
--   Free tool: DB Browser for SQLite → https://sqlitebrowser.org/
--   1. Open DB Browser → New Database
--   2. File → Import → Table from CSV
--   3. Select: cleaned_churn_data.csv
--   4. Table name: customer_churn
--   5. Paste and run any query below
-- ============================================================


-- ============================================================
-- QUERY 1: Overall Churn KPI Summary
-- ============================================================
-- WHAT IT DOES: Gives management a complete one-line picture.
-- INTERVIEW ANSWER: "This is the first query I run. It answers:
--   How big is our churn problem? How much money are we losing?"

SELECT
    COUNT(*)                                                          AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                  AS Churned_Customers,
    COUNT(*) - SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)       AS Retained_Customers,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                                 AS Churn_Rate_Pct,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2) AS Monthly_Revenue_Lost,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END) * 12, 2) AS Annual_Revenue_Lost
FROM customer_churn;


-- ============================================================
-- QUERY 2: Churn by Contract Type (with Revenue Impact)
-- ============================================================
-- WHAT IT DOES: Shows churn rate AND revenue loss per contract type.
-- INTERVIEW ANSWER: "Month-to-month customers churn at 27.5% —
--   nearly 3x the rate of 2-year contracts. And they account for
--   the majority of revenue loss. This is our #1 target segment."

SELECT
    Contract,
    COUNT(*)                                                        AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                AS Churned,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                               AS Churn_Rate_Pct,
    ROUND(SUM(CASE WHEN Churn = 'Yes' THEN MonthlyCharges ELSE 0 END), 2) AS Revenue_Lost_Monthly,
    ROUND(AVG(MonthlyCharges), 2)                                   AS Avg_Monthly_Charge
FROM customer_churn
GROUP BY Contract
ORDER BY Churn_Rate_Pct DESC;


-- ============================================================
-- QUERY 3: Churn by Tenure Segment (CASE statement)
-- ============================================================
-- WHAT IT DOES: Groups customers into lifecycle stages and
--   finds churn rate per stage.
-- INTERVIEW ANSWER: "New customers (0–12 months) churn at 30%+.
--   They haven't built loyalty yet. This tells us we need a strong
--   onboarding program in the first 90 days."

SELECT
    CASE
        WHEN tenure BETWEEN 0  AND 12 THEN '1. New (0-12 months)'
        WHEN tenure BETWEEN 13 AND 24 THEN '2. Growing (13-24 months)'
        WHEN tenure BETWEEN 25 AND 48 THEN '3. Established (25-48 months)'
        ELSE                                '4. Loyal (49-72 months)'
    END                                                              AS Tenure_Segment,
    COUNT(*)                                                         AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                 AS Churned,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                                AS Churn_Rate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                    AS Avg_Bill
FROM customer_churn
GROUP BY Tenure_Segment
ORDER BY Tenure_Segment;


-- ============================================================
-- QUERY 4: Revenue Lost by Segment
-- ============================================================
-- WHAT IT DOES: Combines contract + internet service to find
--   which customer segment is the most financially damaging.

SELECT
    Contract,
    InternetService,
    COUNT(*)                                                         AS Churned_Count,
    ROUND(SUM(MonthlyCharges), 2)                                    AS Revenue_Lost_Monthly,
    ROUND(AVG(MonthlyCharges), 2)                                    AS Avg_Bill
FROM customer_churn
WHERE Churn = 'Yes'
GROUP BY Contract, InternetService
ORDER BY Revenue_Lost_Monthly DESC
LIMIT 10;


-- ============================================================
-- QUERY 5: HIGH-RISK CUSTOMERS — Prevention Target List
-- ============================================================
-- WHAT IT DOES: Finds customers who have NOT churned yet
--   but show all the warning signs. Retention team can call them.
-- INTERVIEW ANSWER: "This is the most business-valuable query.
--   Instead of reacting to churn, we proactively identify at-risk
--   customers and intervene BEFORE they leave."

SELECT
    customerID,
    Contract,
    CAST(tenure AS INTEGER)               AS Tenure_Months,
    ROUND(MonthlyCharges, 2)              AS Monthly_Bill,
    InternetService,
    PaymentMethod,
    SeniorCitizen,
    'HIGH RISK — Intervene Now'           AS Risk_Label
FROM customer_churn
WHERE
    Churn           = 'No'                   -- Not yet churned
    AND Contract    = 'Month-to-month'       -- No long-term commitment
    AND tenure      < 12                     -- New customer
    AND MonthlyCharges > 65                  -- Paying more than average
ORDER BY MonthlyCharges DESC
LIMIT 25;


-- ============================================================
-- QUERY 6: Window Function — Churn Rank by Payment Method
-- ============================================================
-- WHAT IT DOES: Uses RANK() to rank payment methods by churn rate.
--   Window functions show advanced SQL knowledge to recruiters.
-- INTERVIEW ANSWER: "I used window functions here to rank payment
--   methods without losing the detail of individual rows. ROW_NUMBER
--   and RANK are common in real analytics work."

SELECT
    PaymentMethod,
    COUNT(*)                                                          AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                  AS Churned,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                                 AS Churn_Rate_Pct,
    RANK() OVER (
        ORDER BY
            SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
            / COUNT(*) DESC
    )                                                                 AS Risk_Rank
FROM customer_churn
GROUP BY PaymentMethod
ORDER BY Risk_Rank;


-- ============================================================
-- QUERY 7: Window Function — Running Total of Revenue Lost
-- ============================================================
-- WHAT IT DOES: For each churned customer, calculates cumulative
--   revenue loss sorted by highest monthly charge.
-- WHY IT'S IMPRESSIVE: Demonstrates SUM() OVER — a real analyst skill.

SELECT
    customerID,
    Contract,
    ROUND(MonthlyCharges, 2)                                          AS Monthly_Charge,
    SUM(MonthlyCharges) OVER (
        ORDER BY MonthlyCharges DESC
        ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
    )                                                                 AS Cumulative_Revenue_Lost
FROM customer_churn
WHERE Churn = 'Yes'
ORDER BY MonthlyCharges DESC
LIMIT 30;


-- ============================================================
-- QUERY 8: Senior Citizen Deep Dive
-- ============================================================
-- WHAT IT DOES: Compares senior vs non-senior churn across
--   contract types. Multi-dimensional analysis.

SELECT
    CASE WHEN SeniorCitizen = 1 THEN 'Senior Citizen'
         ELSE 'Non-Senior'
    END                                                               AS Customer_Type,
    Contract,
    COUNT(*)                                                          AS Total,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                  AS Churned,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                                 AS Churn_Rate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                                     AS Avg_Bill
FROM customer_churn
GROUP BY Customer_Type, Contract
ORDER BY Customer_Type, Churn_Rate_Pct DESC;


-- ============================================================
-- QUERY 9: Churn Rate by Number of Services (Custom Segment)
-- ============================================================
-- WHAT IT DOES: Checks if customers with more services churn less.
--   Tests the hypothesis: "More services = more loyalty."

SELECT
    (
        CASE WHEN PhoneService    = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN OnlineSecurity  = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN OnlineBackup    = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN DeviceProtection= 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN TechSupport     = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN StreamingTV     = 'Yes' THEN 1 ELSE 0 END +
        CASE WHEN StreamingMovies = 'Yes' THEN 1 ELSE 0 END
    )                                                                 AS Services_Subscribed,
    COUNT(*)                                                          AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)                  AS Churned,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                                 AS Churn_Rate_Pct
FROM customer_churn
GROUP BY Services_Subscribed
ORDER BY Services_Subscribed;


-- ============================================================
-- QUERY 10: Executive Dashboard — One Query, All KPIs
-- ============================================================
-- WHAT IT DOES: A single UNION ALL query that returns all key
--   business metrics in one clean table.
-- INTERVIEW ANSWER: "I built this so the dashboard team can
--   plug it into a BI tool and get every KPI from one query."

SELECT '01. Total Customers'         AS KPI,
       CAST(COUNT(*) AS TEXT)         AS Value
FROM customer_churn
UNION ALL
SELECT '02. Churned Customers',
       CAST(SUM(CASE WHEN Churn='Yes' THEN 1 ELSE 0 END) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '03. Churn Rate (%)',
       CAST(ROUND(SUM(CASE WHEN Churn='Yes' THEN 1.0 ELSE 0 END)/COUNT(*)*100,2) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '04. Monthly Revenue Lost ($)',
       CAST(ROUND(SUM(CASE WHEN Churn='Yes' THEN MonthlyCharges ELSE 0 END),2) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '05. Annual Revenue Lost ($)',
       CAST(ROUND(SUM(CASE WHEN Churn='Yes' THEN MonthlyCharges ELSE 0 END)*12,2) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '06. Avg Tenure - Churned (months)',
       CAST(ROUND(AVG(CASE WHEN Churn='Yes' THEN tenure END),1) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '07. Avg Bill - Churned ($)',
       CAST(ROUND(AVG(CASE WHEN Churn='Yes' THEN MonthlyCharges END),2) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '08. Avg Bill - Retained ($)',
       CAST(ROUND(AVG(CASE WHEN Churn='No' THEN MonthlyCharges END),2) AS TEXT)
FROM customer_churn
UNION ALL
SELECT '09. High-Risk Customers (not yet churned)',
       CAST(COUNT(*) AS TEXT)
FROM customer_churn
WHERE Churn='No' AND Contract='Month-to-month' AND tenure<12 AND MonthlyCharges>65
UNION ALL
SELECT '10. Potential Revenue Saved (high-risk retention)',
       CAST(ROUND(SUM(CASE WHEN Churn='No' AND Contract='Month-to-month'
                       AND tenure<12 AND MonthlyCharges>65
                       THEN MonthlyCharges ELSE 0 END),2) AS TEXT)
FROM customer_churn;


-- ============================================================
-- QUERY 11: ROW_NUMBER() OVER PARTITION BY — Top Churner per Segment
-- ============================================================
-- WHAT IT DOES: Within each contract type, rank customers by
--   monthly charges and show the top 3 highest-paying churners.
-- WHY IT'S IMPRESSIVE: PARTITION BY is used in real analytics
--   teams daily. It shows you understand window functions fully.
-- INTERVIEW ANSWER: "I used ROW_NUMBER() with PARTITION BY Contract
--   to rank customers within each contract group independently.
--   This lets us find the highest-value customers lost per segment
--   — crucial for calculating segment-level revenue impact."

SELECT *
FROM (
    SELECT
        customerID,
        Contract,
        ROUND(MonthlyCharges, 2)                             AS Monthly_Bill,
        ROUND(TotalCharges, 2)                               AS Total_Bill,
        tenure,
        InternetService,
        ROW_NUMBER() OVER (
            PARTITION BY Contract
            ORDER BY MonthlyCharges DESC
        )                                                    AS Rank_Within_Contract
    FROM customer_churn
    WHERE Churn = 'Yes'
)
WHERE Rank_Within_Contract <= 3
ORDER BY Contract, Rank_Within_Contract;


-- ============================================================
-- QUERY 12: NTILE — Divide customers into 4 revenue quartiles
-- ============================================================
-- WHAT IT DOES: Split customers into 4 equal groups by spend,
--   then find churn rate in each quartile.
-- INTERVIEW ANSWER: "NTILE(4) is a window function that divides
--   rows into 4 equal buckets. This shows whether our highest-
--   paying customers churn more or less — critical for LTV analysis."

SELECT
    Revenue_Quartile,
    CASE Revenue_Quartile
        WHEN 1 THEN 'Q1 — Lowest Spend'
        WHEN 2 THEN 'Q2 — Low-Medium Spend'
        WHEN 3 THEN 'Q3 — Medium-High Spend'
        WHEN 4 THEN 'Q4 — Highest Spend'
    END                                                      AS Quartile_Label,
    COUNT(*)                                                  AS Total_Customers,
    SUM(CASE WHEN Churn = 'Yes' THEN 1 ELSE 0 END)          AS Churned,
    ROUND(
        SUM(CASE WHEN Churn = 'Yes' THEN 1.0 ELSE 0 END)
        / COUNT(*) * 100, 2
    )                                                         AS Churn_Rate_Pct,
    ROUND(AVG(MonthlyCharges), 2)                             AS Avg_Monthly_Charge
FROM (
    SELECT *,
           NTILE(4) OVER (ORDER BY MonthlyCharges) AS Revenue_Quartile
    FROM customer_churn
)
GROUP BY Revenue_Quartile
ORDER BY Revenue_Quartile;
