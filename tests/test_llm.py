import pandas as pd

from llm import parse, prompt

CATS = pd.DataFrame({"category": ["it_telecom", "misc"], "gebiz_heading": ["IT & Telecommunication", "Miscellaneous"],
                     "gebiz_subcategories": ["Servers; Notebooks", "Others"]})


def test_prompt_lists_every_category_and_the_tender():
    p = prompt("Supply of Notebooks", CATS)
    assert all(c in p for c in ["it_telecom", "Servers; Notebooks", "misc", "Supply of Notebooks"])


def test_parse_takes_the_first_known_name_and_flags_the_rest():
    names = ["it_telecom", "misc"]
    assert parse("it_telecom", names) == "it_telecom"
    assert parse("Category: **misc** (not it_telecom)", names) == "misc"
    assert parse("I am not sure", names) == "invalid"
