-- one row per award line, exactly as published
CREATE OR REPLACE TABLE awards AS
SELECT
  tender_no,
  tender_description,
  agency,
  award_date AS award_date_raw,
  -- dates are day/month/year, a plain cast would fail or swap them
  TRY_STRPTIME(award_date, '%d/%m/%Y')::DATE AS award_date,
  -- the government financial year starts on 1 April
  YEAR(TRY_STRPTIME(award_date, '%d/%m/%Y') - INTERVAL 3 MONTH) AS fiscal_year,
  tender_detail_status,
  supplier_name,
  TRY_CAST(awarded_amt AS DOUBLE) AS awarded_amt
FROM read_csv('data/raw/gebiz.csv', header = true, all_varchar = true);

-- one row per tender, the unit that gets a category
CREATE OR REPLACE TABLE tenders AS
SELECT
  tender_no,
  MIN(tender_description) AS tender_description,
  MIN(agency) AS agency,
  MIN(award_date) AS award_date,
  MIN(fiscal_year) AS fiscal_year,
  MIN(tender_detail_status) AS status,
  COUNT(*) AS n_award_rows,
  SUM(awarded_amt) AS total_awarded
FROM awards
GROUP BY tender_no;
