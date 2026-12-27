import json

import pytest

import download_data as dl

HEADER = ",".join(dl.COLUMNS)
CSV = (HEADER + '\nT1,"two\nlines",A,1/4/2021,Awarded to Suppliers,X,10\n').encode()


class FakeApi:
    """Answers initiate once, then polls that stay pending `pending` times."""

    def __init__(self, pending=0, body=CSV, status=200):
        self.pending, self.body, self.status, self.calls = pending, body, status, []

    def __call__(self, url):
        self.calls.append(url.rsplit("/", 1)[-1])
        if url.endswith("initiate-download"):
            return self.status, b'{"code": 0, "data": {}}'
        if url.endswith("poll-download"):
            self.pending -= 1
            data = {} if self.pending >= 0 else {"url": "https://files/x.csv"}
            return 200, json.dumps({"code": 0, "data": data}).encode()
        return 200, self.body


def paths(tmp_path):
    return tmp_path / "raw" / "gebiz.csv", tmp_path / "SOURCE.json"


def test_polls_until_the_link_appears():
    api, naps = FakeApi(pending=2), []
    assert dl.download(get=api, sleep=naps.append) == CSV
    assert api.calls == ["initiate-download"] + ["poll-download"] * 3 + ["x.csv"]
    assert naps == [dl.POLL_SECONDS] * 3


def test_gives_up_with_manual_instructions():
    with pytest.raises(SystemExit, match="Download CSV"):
        dl.download(get=FakeApi(pending=99), sleep=lambda s: None)
    with pytest.raises(SystemExit, match="429"):
        dl.download(get=FakeApi(status=429), sleep=lambda s: None)


def test_first_fetch_saves_file_and_source(tmp_path):
    csv, src = paths(tmp_path)
    dl.save(CSV, csv, src, now="2026-12-22T11:00:00+08:00")
    meta = json.loads(src.read_text())
    assert csv.read_bytes() == CSV
    assert meta["n_rows"] == 1  # the quoted line break is not a second row
    assert meta["columns"] == dl.COLUMNS
    assert meta["accessed_at"] == "2026-12-22T11:00:00+08:00"


def test_wrong_header_is_rejected(tmp_path):
    csv, src = paths(tmp_path)
    with pytest.raises(SystemExit, match="columns"):
        dl.save(b"a,b\n1,2\n", csv, src, now="x")
    assert not csv.exists()


def test_new_version_never_overwrites_the_pinned_file(tmp_path):
    csv, src = paths(tmp_path)
    dl.save(CSV, csv, src, now="2026-12-22T11:00:00+08:00")
    newer = CSV + b"T2,b,A,2/4/2021,Awarded to Suppliers,X,10\n"
    with pytest.raises(SystemExit, match="new version"):
        dl.save(newer, csv, src, now="2027-04-26T11:00:00+08:00")
    assert csv.read_bytes() == CSV
    assert (tmp_path / "gebiz_2027-04-26.csv").read_bytes() == newer


def test_check_writes_nothing_and_catches_changes(tmp_path):
    csv, src = paths(tmp_path)
    dl.save(CSV, csv, src, now="x")
    before = src.read_bytes(), src.stat().st_mtime_ns
    dl.check(csv, src)
    assert (src.read_bytes(), src.stat().st_mtime_ns) == before
    csv.write_bytes(CSV + b" ")
    with pytest.raises(SystemExit, match="sha256"):
        dl.check(csv, src)


def test_email_addresses_never_reach_the_repo(tmp_path):
    csv, src = paths(tmp_path)
    raw = CSV.replace(b"two\nlines", b"Ask jane_tan@example.edu.sg, or see Heartbeat@Bedok")
    dl.save(raw, csv, src, now="x")
    assert b"Ask ***, or see Heartbeat@Bedok" in csv.read_bytes()
    dl.check(csv, src)
    dl.save(raw, csv, src, now="y")  # the same download again is not a new version


def test_phone_numbers_and_cut_off_addresses_never_reach_the_repo(tmp_path):
    csv, src = paths(tmp_path)
    raw = CSV.replace(b"two\nlines", b"Jane tel: 61234567 or Tel: 61234568, contact: 61234569, jane_tan@example, tender 61234560")
    dl.save(raw, csv, src, now="x")
    assert b"Jane tel: *** or Tel: ***, contact: ***, ***, tender 61234560" in csv.read_bytes()
