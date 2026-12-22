CREATE OR REPLACE TABLE classified AS
SELECT t.*, c.category, c.source,
       -- totals under the tender limit are mostly unit prices, so they are not counted as value
       CASE WHEN t.total_awarded >= 90000 THEN t.total_awarded END AS value_sgd
FROM tenders t JOIN read_csv('reports/all_tenders.csv', header = true) c USING (tender_no);

COPY (
  SELECT fiscal_year, agency, category, source, COUNT(*) AS tenders,
         COUNT(value_sgd) AS tenders_with_value, COALESCE(SUM(value_sgd), 0) AS value_sgd
  FROM classified GROUP BY ALL ORDER BY ALL
) TO 'app_data/summary.parquet' (FORMAT parquet);

-- Tenders per category
SELECT category, COUNT(*) AS tenders, ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct,
       COUNT(*) FILTER (source = 'review') AS to_check, ROUND(SUM(value_sgd) / 1e9, 1) AS estimated_billion
FROM classified GROUP BY 1 ORDER BY tenders DESC;

-- Largest agencies and what they tender for most
SELECT agency, COUNT(*) AS tenders, MODE(category) AS most_common_category,
       ROUND(100 * COUNT(*) FILTER (category = m) / COUNT(*), 1) AS pct_in_it
FROM (SELECT *, MODE(category) OVER (PARTITION BY agency) AS m FROM classified)
GROUP BY 1 ORDER BY tenders DESC, agency LIMIT 15;

-- Tenders per category and financial year
SELECT category, COUNT(*) FILTER (fiscal_year = 2021) AS fy2021, COUNT(*) FILTER (fiscal_year = 2022) AS fy2022,
       COUNT(*) FILTER (fiscal_year = 2023) AS fy2023, COUNT(*) FILTER (fiscal_year = 2024) AS fy2024,
       COUNT(*) FILTER (fiscal_year = 2025) AS fy2025
FROM classified GROUP BY 1 ORDER BY 1;
