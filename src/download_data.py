"""Fetch the GeBIZ awards CSV from data.gov.sg, or check the copy in the repo.

    python src/download_data.py check   # offline, writes nothing
    python src/download_data.py fetch   # asks the API for the latest version
"""
import hashlib
import io
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from text_prep import EMAIL

DATASET_ID = "d_acde1106003906a75c3fa052592f2fcb"
API = f"https://api-open.data.gov.sg/v1/public/api/datasets/{DATASET_ID}"
PAGE = f"https://data.gov.sg/datasets/{DATASET_ID}/view"
COLUMNS = ["tender_no", "tender_description", "agency", "award_date",
           "tender_detail_status", "supplier_name", "awarded_amt"]
CSV, SOURCE = Path("data/raw/gebiz.csv"), Path("data/SOURCE.json")
# without an API key the limit is 2 requests per 10 seconds
POLL_SECONDS, MAX_POLLS = 6, 10
# office numbers, and an address that was cut off before its domain
CONTACT = re.compile(rb"(?i)(?<=tel: )\d{8}|(?<=contact: )\d{8}|[a-z]+_\w+@\w+")


def http_get(url):
    r = requests.get(url, timeout=60)
    return r.status_code, r.content


def download(get=http_get, sleep=time.sleep):
    def ask(url):
        status, body = get(url)
        if status >= 400:
            raise SystemExit(f"data.gov.sg answered {status}. Wait a minute and retry, or use "
                             f"'Download CSV' on {PAGE} and save it as {CSV}.")
        return body

    ask(f"{API}/initiate-download")
    for _ in range(MAX_POLLS):
        sleep(POLL_SECONDS)
        link = json.loads(ask(f"{API}/poll-download"))["data"].get("url")
        if link:
            return ask(link)
    raise SystemExit(f"The download was never ready. Use 'Download CSV' on {PAGE} and save it as {CSV}.")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def save(data, csv, source, now):
    # some descriptions say how to reach a member of staff, which has no place in a public copy
    data = CONTACT.sub(b"***", re.sub(EMAIL.pattern.encode(), b"***", data))
    df = pd.read_csv(io.BytesIO(data), dtype=str)
    if list(df.columns) != COLUMNS:
        raise SystemExit(f"Unexpected columns: {list(df.columns)}")
    if csv.exists() and sha256(csv.read_bytes()) != sha256(data):
        other = source.parent / f"gebiz_{now[:10]}.csv"
        other.write_bytes(data)
        raise SystemExit(f"There is a new version, saved as {other}. The pinned file was not touched.")
    if csv.exists() and source.exists():
        print("Already the latest version.")
        return
    csv.parent.mkdir(parents=True, exist_ok=True)
    csv.write_bytes(data)
    source.write_text(json.dumps({
        "dataset_name": "Government Procurement via GeBIZ", "dataset_id": DATASET_ID, "source_page": PAGE,
        "accessed_at": now, "sha256": sha256(data), "n_rows": len(df), "columns": COLUMNS}, indent=2) + "\n")
    print(f"Saved {len(df)} rows to {csv}.")


def check(csv, source):
    want = json.loads(source.read_text())
    if sha256(csv.read_bytes()) != want["sha256"]:
        raise SystemExit(f"{csv} does not match the sha256 in {source}.")
    print(f"{csv}: {want['n_rows']} rows, sha256 matches.")


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check(CSV, SOURCE)
    else:
        save(download(), CSV, SOURCE, now=datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds"))
