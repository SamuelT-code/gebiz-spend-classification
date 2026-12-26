import re

import pandas as pd
import pytest

from pictures import WIDTH, bars, city, river


def tenders(automatic, check, checked=0):
    n = automatic + check + checked
    return pd.DataFrame({"decision": ["automatic"] * automatic + ["check"] * check + ["checked"] * checked, "confidence": [1 - i / (n + 1) for i in range(n)],
                         "name": [f"Tender <{i}>" for i in range(n)]})


@pytest.mark.parametrize("counts", [(16, 24), (0, 40), (40, 0), (1, 0), (900, 1100)])
def test_the_arms_are_as_wide_as_their_share(counts):
    r = river(tenders(*counts), "name")
    share = counts[0] / sum(counts)
    assert r["arms"][1]["width"] == pytest.approx(WIDTH * share) and r["arms"][2]["width"] == pytest.approx(WIDTH * (1 - share))
    assert "nan" not in str(r)


def test_every_tender_is_a_boat_on_the_right_arm():
    r = river(tenders(16, 20, 4), "name")
    assert r["each"] == 1 and len({b["id"] for b in r["boats"]}) == 40
    assert [b["y"] < 210 for b in r["boats"]].count(True) == 16
    assert sum(b["done"] for b in r["boats"]) == 4
    assert r["tags"][2]["big"] == 20 and "4 checked" in r["tags"][2]["small"]


def test_a_long_list_shares_its_boats():
    r = river(tenders(900, 1100), "name")
    assert r["each"] == 34 and 55 <= len(r["boats"]) <= 60
    assert [b["y"] < 210 for b in r["boats"]].count(True) == pytest.approx(27, abs=1)


def test_the_shapes_keep_their_number_of_points_so_they_can_move():
    a, b = (river(tenders(*c), "name") for c in ((16, 24), (30, 10)))
    for x, y in zip(a["arms"], b["arms"]):
        assert x["water"].count(" ") == y["water"].count(" ")
    assert [t["id"] for t in a["trees"]] == [t["id"] for t in b["trees"]]


def test_buildings_are_as_tall_as_their_number():
    g = pd.DataFrame({"category": ["construction", "misc", "transport"], "name": ["Construction", "Miscellaneous", "Transportation"],
                      "amount": [200.0, 100.0, 0.0], "sure": [150.0, 100.0, 0.0], "text": ["200", "100", "0"]})
    html = city(g, "tenders")
    tall = [float(h) for h in re.findall(r'class="wall"[^>]* height="([\d.]+)"', html)]
    solid = [float(h) for h in re.findall(r'class="solid"[^>]* height="([\d.]+)"', html)]
    assert tall[0] == pytest.approx(2 * tall[1]) and len(tall) == 2
    assert solid[0] == pytest.approx(0.75 * tall[0]) and solid[1] == pytest.approx(tall[1])


def test_names_cannot_break_the_page():
    g = pd.DataFrame({"category": ["misc"], "name": ["<b>x</b>"], "amount": [1.0], "sure": [1.0], "text": ["1"]})
    assert "<b>x" not in city(g, "tenders")


def test_bars_show_the_total_and_the_certain_part():
    g = pd.DataFrame({"name": ["A & B", "C"], "amount": [200.0, 50.0], "sure": [150.0, 0.0], "text": ["200", "50"]})
    html = bars(g)
    assert "A &amp; B" in html and html.count("<li>") == 2
    assert re.findall(r"width:([\d.]+)%", html) == ["75.0", "100.0", "0.0", "25.0"]


def test_a_category_without_tenders_has_no_building():
    g = pd.DataFrame({"category": ["misc", "transport"], "name": ["Miscellaneous", "Transportation"], "amount": [3.0, 0.0], "sure": [3.0, 0.0], "text": ["3", "0"]})
    assert city(g, "tenders").count('class="house"') == 1 and "Transportation" in city(g, "tenders")
