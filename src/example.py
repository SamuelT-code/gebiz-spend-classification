"""A small file to try the app with: tenders from before the cutoff that no model was trained on."""
import pandas as pd

from dataset import SHEET, cutoff

if __name__ == "__main__":
    d = pd.read_csv("data/raw/gebiz.csv", dtype=str).drop_duplicates("tender_no").sort_values("tender_no")
    old = pd.to_datetime(d.award_date, format="%d/%m/%Y") < cutoff()
    d = d[old & ~d.tender_no.isin(pd.read_csv(SHEET, dtype=str).tender_no)]
    d.sample(40, random_state=42)[["tender_no", "agency", "tender_description"]].to_csv("app_data/example.csv", index=False)
