import pandas as pd
import pytest

from llm import next_tokens, prompt

CATS = pd.DataFrame({"category": ["it_telecom", "misc"], "gebiz_heading": ["IT & Telecommunication", "Miscellaneous"],
                     "gebiz_subcategories": ["Servers; Notebooks", "Others"]})


def test_prompt_lists_every_category_and_the_tender():
    p = prompt("Supply of Notebooks", CATS)
    assert all(c in p for c in ["it_telecom", "Servers; Notebooks", "misc", "Supply of Notebooks"])


def test_an_answer_can_only_spell_a_category():
    options, end = [[1, 2, 3], [1, 4], [5]], 9
    assert next_tokens(options, [], end) == [1, 5]
    assert next_tokens(options, [1], end) == [2, 4]
    assert next_tokens(options, [1, 2], end) == [3]
    assert next_tokens(options, [1, 4], end) == [end]
    # generate keeps asking for finished rows while others in the batch go on
    assert next_tokens(options, [1, 4, end], end) == [end]


def test_a_short_name_inside_a_longer_one_can_still_end():
    assert next_tokens([[1], [1, 2]], [1], 9) == [2, 9]


def test_unknown_tokens_are_a_bug_not_an_answer():
    with pytest.raises(ValueError):
        next_tokens([[1, 2]], [7], 9)
