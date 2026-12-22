-- 1. Size
SELECT COUNT(*) AS award_rows, COUNT(DISTINCT tender_no) AS tenders, COUNT(DISTINCT agency) AS agencies FROM awards;

-- 2. Values that failed to convert
SELECT COUNT(*) FILTER (award_date IS NULL) AS bad_dates, COUNT(*) FILTER (awarded_amt IS NULL) AS bad_amounts FROM awards;

-- 3. Date range
SELECT MIN(award_date) AS first_award, MAX(award_date) AS last_award FROM awards;

-- 4. Empty cells per column
SELECT COUNT(*) FILTER (TRIM(COALESCE(tender_no, '')) = '') AS tender_no,
       COUNT(*) FILTER (TRIM(COALESCE(tender_description, '')) = '') AS tender_description,
       COUNT(*) FILTER (TRIM(COALESCE(agency, '')) = '') AS agency,
       COUNT(*) FILTER (TRIM(COALESCE(supplier_name, '')) = '') AS supplier_name
FROM awards;

-- 5. Award status
SELECT tender_detail_status, COUNT(*) AS award_rows, COUNT(DISTINCT tender_no) AS tenders,
       COUNT(*) FILTER (supplier_name = 'Unknown') AS unknown_supplier,
       MEDIAN(awarded_amt)::BIGINT AS median_amount
FROM awards GROUP BY 1 ORDER BY award_rows DESC;

-- 6. Tenders with more than one award row
SELECT COUNT(*) FILTER (n_award_rows > 1) AS multi_row_tenders, MAX(n_award_rows) AS most_rows FROM tenders;

-- 7. Exact duplicate rows
SELECT COUNT(*) - (SELECT COUNT(*) FROM (SELECT DISTINCT * FROM awards)) AS duplicate_rows FROM awards;

-- 8. Total awarded per tender, tenders with a supplier only
SELECT CASE WHEN total_awarded = 0 THEN '1. zero' WHEN total_awarded < 1000 THEN '2. under 1,000'
            WHEN total_awarded < 90000 THEN '3. 1,000 to 90,000' WHEN total_awarded < 1000000 THEN '4. 90,000 to 1 million'
            ELSE '5. 1 million or more' END AS total_sgd,
       COUNT(*) AS tenders, ROUND(100 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS pct_tenders,
       ROUND(100 * SUM(total_awarded) / SUM(SUM(total_awarded)) OVER (), 2) AS pct_value
FROM tenders WHERE status <> 'Awarded to No Suppliers' GROUP BY 1 ORDER BY 1;

-- 8b. The same, by award status: share of tenders under S$90,000
SELECT status, COUNT(*) AS tenders, ROUND(100 * AVG((total_awarded < 90000)::INT), 1) AS pct_under_90k
FROM tenders WHERE status <> 'Awarded to No Suppliers' GROUP BY 1 ORDER BY 2 DESC;

-- 8c. How much of the value sits in the largest tenders
SELECT ROUND(SUM(total_awarded) / 1e9, 1) AS total_billion,
       ROUND(100 * SUM(total_awarded) FILTER (r <= 20) / SUM(total_awarded), 1) AS pct_top_20,
       ROUND(100 * SUM(total_awarded) FILTER (r <= 100) / SUM(total_awarded), 1) AS pct_top_100
FROM (SELECT total_awarded, ROW_NUMBER() OVER (ORDER BY total_awarded DESC, tender_no) AS r FROM tenders);

-- 9. Distinct supplier names as published
SELECT COUNT(DISTINCT supplier_name) AS supplier_names FROM awards WHERE supplier_name <> 'Unknown';

-- 10. Description length in words
SELECT MIN(w) AS shortest, MEDIAN(w)::INT AS median, MAX(w) AS longest, COUNT(*) FILTER (w < 5) AS under_5_words
FROM (SELECT LEN(STRING_SPLIT_REGEX(TRIM(tender_description), '\s+')) AS w FROM tenders);

-- 10b. Descriptions shared by several tenders (ignoring case)
SELECT COUNT(*) AS shared_descriptions, SUM(n) AS tenders_involved, MAX(n) AS most_tenders
FROM (SELECT COUNT(*) AS n FROM tenders GROUP BY UPPER(TRIM(tender_description)) HAVING COUNT(*) > 1);

-- 11. Tenders per financial year
SELECT fiscal_year, COUNT(*) AS tenders, ROUND(SUM(total_awarded) / 1e9, 1) AS billion FROM tenders GROUP BY 1 ORDER BY 1;

-- 11b. Tenders per calendar month, five years together
SELECT MONTH(award_date) AS month, COUNT(*) AS tenders, ROUND(SUM(total_awarded) / 1e9, 1) AS billion FROM tenders GROUP BY 1 ORDER BY 1;

-- 12. Tenders with conflicting dates or descriptions
SELECT COUNT(*) FILTER (d > 1) AS several_dates, COUNT(*) FILTER (t > 1) AS several_descriptions
FROM (SELECT COUNT(DISTINCT award_date_raw) AS d, COUNT(DISTINCT tender_description) AS t FROM awards GROUP BY tender_no);

-- 13. Tender descriptions that mention a quotation
SELECT COUNT(*) AS tenders FROM tenders WHERE UPPER(tender_description) LIKE '%QUOTATION%';
