import pandas as pd

from choose import pick_main, pick_setting

F = ["2022", "2023", "2024"]


def scores(**rows):
    return pd.DataFrame(rows, index=F).T


def test_best_setting_wins_and_a_tie_goes_to_the_first():
    s = scores(tfidf_plain=[0.5, 0.5, 0.5], tfidf_english=[0.5, 0.5, 0.5], tfidf_tender=[0.4, 0.5, 0.5])
    assert pick_setting(s, "tfidf") == "tfidf_plain"
    s.loc["tfidf_tender"] = 0.6
    assert pick_setting(s, "tfidf") == "tfidf_tender"


def test_a_heavier_model_needs_a_clear_win():
    tie = scores(tfidf=[0.50, 0.50, 0.50], emb=[0.51, 0.51, 0.51], setfit=[0.70, 0.45, 0.45])
    assert pick_main(tie, ["tfidf", "emb", "setfit"]) == "tfidf"
    win = scores(tfidf=[0.50, 0.50, 0.50], emb=[0.55, 0.55, 0.49], setfit=[0.56, 0.56, 0.50])
    assert pick_main(win, ["tfidf", "emb", "setfit"]) == "emb"
