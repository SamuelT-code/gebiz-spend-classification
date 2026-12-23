"""A small file to try the app with: newer tenders without a label, which no model was trained on."""
import pandas as pd

from dataset import later_tenders

if __name__ == "__main__":
    d = later_tenders()
    d = d[~d.tender_no.isin(pd.read_csv("data/labels/audit.csv").tender_no)]
    d.sample(40, random_state=42)[["tender_no", "agency", "tender_description"]].to_csv("app_data/example.csv", index=False)
