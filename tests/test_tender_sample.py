import pandas as pd
import pytest

from freeze_split import choose_cutoff
from label_sample import draw_sample
from text_prep import clean


def test_clean_drops_codes_and_punctuation():
    assert clean("ITT (FY24/EES/003) Supply of 20MM Aggregate - Batch 89") == "itt ees supply of aggregate batch"


def test_clean_drops_email_addresses_but_keeps_places_written_with_an_at_sign():
    assert clean("Register with email: jane_tan@example.edu.sg by Friday") == "register with email by friday"
    assert clean("Cleaning at Heartbeat@Bedok") == "cleaning at heartbeat bedok"


def tenders(per_year=30):
    rows = [(f"T{fy}{i}", f"Supply of item kind {'x' * (i + 1)}", "A", pd.Timestamp(fy, 4, 1) + pd.Timedelta(days=i), fy)
            for fy in range(2021, 2026) for i in range(per_year)]
    return pd.DataFrame(rows, columns=["tender_no", "tender_description", "agency", "award_date", "fiscal_year"])


def test_sample_is_balanced_unique_and_unlabelled():
    s = draw_sample(tenders(), n=50, seed=42, min_words=3)
    assert s.tender_no.is_unique and len(s) == 50
    assert s.category.isna().all()
    assert list(s.columns) == ["tender_no", "award_date", "agency", "tender_description", "category", "note"]
    assert s.merge(tenders(), on="tender_no").fiscal_year.value_counts().eq(10).all()
    pd.testing.assert_frame_equal(s, draw_sample(tenders(), n=50, seed=42, min_words=3))


def test_short_descriptions_are_left_out():
    t = tenders()
    t.loc[0:19, "tender_description"] = "Supply 123"
    s = draw_sample(t, n=50, seed=42, min_words=2)
    assert not s.tender_description.eq("Supply 123").any()


def test_cutoff_never_splits_a_date():
    dates = pd.Series(pd.to_datetime(["2025-01-01"] * 6 + ["2025-02-01"] * 3 + ["2025-03-01"]))
    cut = choose_cutoff(dates, share=0.25)
    assert cut == pd.Timestamp("2025-02-01")
    assert (dates >= cut).sum() == 4


def test_cutoff_needs_two_dates():
    with pytest.raises(ValueError):
        choose_cutoff(pd.Series(pd.to_datetime(["2025-01-01"] * 4)), share=0.25)
