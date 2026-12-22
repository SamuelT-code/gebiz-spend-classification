# Data quality

Source: Government Procurement via GeBIZ, data.gov.sg, downloaded 22 December 2026. The tables behind every number are in [data_quality_tables.md](data_quality_tables.md), which `make quality` rebuilds.

| # | Check | Result | What I do with it |
| --- | --- | --- | --- |
| 1 | Size | 18,464 award rows, 12,052 tenders, 113 agencies | The unit is the tender, not the award row |
| 2 | Type conversion | Dates are written day/month/year (`6/9/2021`). All dates and amounts convert | Parse with an explicit format. A default cast fails or swaps day and month |
| 3 | Date range | 1 April 2021 to 31 March 2026 | Five full financial years, nothing to drop |
| 4 | Empty cells | None | Missing suppliers are hidden as the name "Unknown", see check 5 |
| 5 | Award status | 639 tenders were awarded to no supplier | Keep them for classification, leave them out of spending |
| 6 | Several award rows | 1,669 tenders, up to 135 rows each | Sum the rows, because each row is one supplier's award |
| 7 | Exact duplicates | None | Nothing to drop |
| 8 | Award amounts | 1,788 of 11,413 awarded tenders (15.7%) total under S$90,000, and 641 under S$1,000 | Do not read every amount as spending, see below |
| 9 | Supplier names | 6,151 names, 6,138 after cleaning rules | Names are already consistent, see [supplier_names.md](supplier_names.md) |
| 10 | Descriptions | Median 15 words, 187 tenders under 5 words, 674 tenders share their description with another | Short ones are usually clear ("Rental of Mobile Toilets"). In the 400 drawn tenders, no test description repeats a training one |
| 11 | Spread over time | 2,332 to 2,480 tenders per financial year. March has 1,132 tenders, the average month 1,004 | No year-end rush worth modelling, by count or by value |
| 12 | Conflicting rows | No tender has two dates or two descriptions | One row per tender is safe |
| 13 | "Quotation" in the text | 5 tenders | Ignored |

## Award amounts are not always contract values

Agencies normally use tenders for purchases above S$90,000 and quotations below that ([Ministry of Finance supplier guide](https://www.mof.gov.sg/docs/default-source/default-document-library/schemes/businesses/supplier_guide_detailed.pdf)), so a total far below the limit needs an explanation. The descriptions point to one. A tender called "Supply of 20MM Aggregate To The HDB (Batch 89)" has an award of S$23.58, and a framework agreement for media buying has S$39. These look like unit prices or rates.

The dataset has no column that says which amounts are rates. They are more common when a tender is awarded by items (31.3% under S$90,000) than when it is awarded to suppliers as a whole (13.6%). Rates above S$90,000 in total cannot be spotted this way, so any spending figure from this data is an estimate.

Value is also concentrated. The 100 largest tenders hold 39.8% of the S$123.8 billion total.
