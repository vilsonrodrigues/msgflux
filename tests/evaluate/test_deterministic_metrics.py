from types import SimpleNamespace

import pytest

from msgflux import Example
from msgflux.evaluate.metrics import (
    EM,
    F1,
    HotPotF1,
    answer_exact_match,
    answer_passage_match,
    em_score,
    f1_score,
    hotpot_f1_score,
    normalize_text,
    precision_score,
)
from msgflux.models.response import ModelResponse


def test_normalize_text_lowercases_removes_punctuation_articles_and_spaces():
    assert normalize_text("The,  Eiffel  Tower!") == "eiffel tower"
    assert normalize_text("A man and an apple") == "man and apple"


def test_em_matches_dspy_examples():
    assert EM("The Eiffel Tower", ["Eiffel Tower", "Louvre"]) is True
    assert EM("paris", ["Paris"]) is True
    assert EM("paris", ["Paris, France"]) is False


def test_em_requires_a_list_of_answers():
    with pytest.raises(ValueError, match="`answers_list` must be a list"):
        EM("paris", "Paris")


def test_f1_matches_dspy_examples_and_counts_duplicate_tokens():
    assert round(F1("Eiffel Tower is in Paris", ["Paris"]), 2) == 0.33
    assert f1_score("red red blue", "red") == pytest.approx(0.5)
    assert f1_score("", "") == 0.0
    assert f1_score("cat", "dog") == 0.0


def test_hotpot_f1_handles_special_answers():
    assert HotPotF1("yes", ["no"]) == 0.0
    assert HotPotF1("yes", ["yes"]) == 1.0
    assert hotpot_f1_score("no", "noanswer") == 0.0
    assert hotpot_f1_score("Paris", "paris") == 1.0


def test_precision_and_em_score_helpers():
    assert precision_score("eiffel tower in paris", "eiffel tower") == pytest.approx(
        0.5
    )
    assert em_score("Paris", "paris") is True
    assert em_score("Paris", "Lyon") is False


def test_answer_exact_match_accepts_msgflux_example_and_raw_prediction():
    example = Example("What is 1+1?", "2")

    assert answer_exact_match(example, "2") is True
    assert answer_exact_match(example, "3") is False


def test_answer_exact_match_accepts_answer_lists_and_mappings():
    assert answer_exact_match(Example("What is 1+1?", ["2", "two"]), "two") is True
    assert answer_exact_match(Example("What is 1+1?", {"answer": "2"}), "2") is True
    assert answer_exact_match(example_dict("2"), {"answer": "2"}) is True


def test_answer_exact_match_accepts_dspy_like_objects_and_model_response():
    example = SimpleNamespace(answer="2")
    pred = SimpleNamespace(answer="2")

    assert answer_exact_match(example, pred) is True

    response = ModelResponse()
    response.add("2")
    assert answer_exact_match(Example("What is 1+1?", "2"), response) is True


def test_answer_exact_match_supports_trace_and_f1_threshold():
    example = SimpleNamespace(answer="Eiffel Tower")
    pred = SimpleNamespace(answer="Eiffel Tower is in Paris")

    assert answer_exact_match(example, pred, trace=object()) is False
    assert answer_exact_match(example, pred, trace=None, frac=0.5) is True


def test_answer_exact_match_validates_answer_type():
    with pytest.raises(ValueError, match="Invalid answer type"):
        answer_exact_match(Example("q", 42), "42")


def test_answer_passage_match_accepts_dspy_like_objects():
    example = SimpleNamespace(answer="Eiffel Tower")
    pred = SimpleNamespace(context=["The Eiffel Tower is in Paris.", "Other"])

    assert answer_passage_match(example, pred) is True


def test_answer_passage_match_accepts_msgflux_example_and_mapping_prediction():
    example = Example("Where is Paris?", "Paris")
    pred = {"context": ["Lyon is in France.", "Paris is in France."]}

    assert answer_passage_match(example, pred) is True
    assert answer_passage_match(example, {"context": ["Only Lyon here."]}) is False


def test_answer_passage_match_accepts_answer_list_and_string_context():
    example = Example("Where is Paris?", ["Paris", "City of Light"])

    assert answer_passage_match(example, "The Eiffel Tower is in Paris.") is True


def test_answer_passage_match_validates_answer_type():
    with pytest.raises(ValueError, match="Invalid answer type"):
        answer_passage_match(Example("q", 42), {"context": ["42"]})


def example_dict(answer):
    return {"labels": answer}
