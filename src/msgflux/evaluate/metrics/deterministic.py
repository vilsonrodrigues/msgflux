"""Deterministic answer metrics with a DSPy-compatible interface."""

from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, Optional


def normalize_text(s: str) -> str:
    """Normalize text for string and token comparisons.

    Applies Unicode NFD normalization, lowercasing, punctuation removal,
    English article removal (``a``, ``an``, ``the``), and whitespace collapse.
    """
    s = unicodedata.normalize("NFD", s)

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_score(prediction: str, ground_truth: str) -> bool:
    """Return whether prediction and ground truth match after normalization."""
    return normalize_text(prediction) == normalize_text(ground_truth)


def f1_score(prediction: str, ground_truth: str) -> float:
    """Compute token-level F1 between prediction and reference.

    Strings are normalized and split on whitespace. If there is no token
    overlap, the score is ``0``.
    """
    prediction_tokens = normalize_text(prediction).split()
    ground_truth_tokens = normalize_text(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def hotpot_f1_score(prediction: str, ground_truth: str) -> float:
    """Compute HotPotQA-style token F1 with special ``yes``/``no`` labels.

    If either normalized side is in ``{"yes", "no", "noanswer"}`` and they
    differ, the score is ``0``. Otherwise standard token-level F1 is used.
    """
    normalized_prediction = normalize_text(prediction)
    normalized_ground_truth = normalize_text(ground_truth)

    special = {"yes", "no", "noanswer"}
    if (
        normalized_prediction in special
        and normalized_prediction != normalized_ground_truth
    ):
        return 0.0
    if (
        normalized_ground_truth in special
        and normalized_prediction != normalized_ground_truth
    ):
        return 0.0

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    precision = num_same / len(prediction_tokens)
    recall = num_same / len(ground_truth_tokens)
    return (2 * precision * recall) / (precision + recall)


def precision_score(prediction: str, ground_truth: str) -> float:
    """Compute token-level precision of prediction against reference."""
    prediction_tokens = normalize_text(prediction).split()
    ground_truth_tokens = normalize_text(ground_truth).split()

    common = Counter(prediction_tokens) & Counter(ground_truth_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0

    return num_same / len(prediction_tokens)


def EM(prediction: str, answers_list: list[str]) -> bool:  # noqa: N802
    """Return True if any normalized reference exactly matches the prediction."""
    if not isinstance(answers_list, list):
        raise ValueError(f"`answers_list` must be a list, got {type(answers_list)}")

    return max(em_score(prediction, ans) for ans in answers_list)


def F1(prediction: str, answers_list: list[str]) -> float:  # noqa: N802
    """Return the maximum token-level F1 across reference answers."""
    if not isinstance(answers_list, list):
        raise ValueError(f"`answers_list` must be a list, got {type(answers_list)}")

    return max(f1_score(prediction, ans) for ans in answers_list)


def HotPotF1(prediction: str, answers_list: list[str]) -> float:  # noqa: N802
    """Return the maximum HotPotQA-style F1 across reference answers."""
    if not isinstance(answers_list, list):
        raise ValueError(f"`answers_list` must be a list, got {type(answers_list)}")

    return max(hotpot_f1_score(prediction, ans) for ans in answers_list)


def _dpr_tokens(text: str) -> list[str]:
    """Tokenize text like DPR ``SimpleTokenizer`` followed by lowercasing."""
    normalized = unicodedata.normalize("NFD", text)
    tokens: list[str] = []
    start: Optional[int] = None

    for index, char in enumerate(normalized):
        category = unicodedata.category(char)
        if category[0] in {"L", "N", "M"}:
            if start is None:
                start = index
            continue
        if start is not None:
            tokens.append(normalized[start:index].lower())
            start = None
        if category[0] not in {"Z", "C"}:
            tokens.append(char.lower())

    if start is not None:
        tokens.append(normalized[start:].lower())
    return tokens


def _has_answer(tokenized_answers: Sequence[Sequence[str]], text: str) -> bool:
    text_tokens = _dpr_tokens(text)
    for single_answer in tokenized_answers:
        answer_length = len(single_answer)
        for index in range(len(text_tokens) - answer_length + 1):
            if list(single_answer) == text_tokens[index : index + answer_length]:
                return True
    return False


def _extract_example_answer(example: Any) -> Any:
    if hasattr(example, "answer"):
        return example.answer
    if isinstance(example, Mapping):
        if "answer" in example:
            return example["answer"]
        if "labels" in example:
            labels = example["labels"]
        else:
            raise ValueError(
                f"Invalid answer type: {type(example).__name__} has no answer"
            )
    elif hasattr(example, "labels"):
        labels = example.labels
    else:
        raise ValueError(
            f"Invalid answer type: {type(example).__name__} has no answer or labels"
        )

    if isinstance(labels, Mapping) and "answer" in labels:
        return labels["answer"]
    return labels


def _extract_prediction_value(pred: Any, field: str, *, allow_direct: bool) -> Any:
    if isinstance(pred, Mapping) and field in pred:
        return pred[field]
    if hasattr(pred, field):
        return getattr(pred, field)
    consume = getattr(pred, "consume", None)
    if callable(consume):
        consumed = consume()
        if consumed is not pred and consumed is not None:
            return _extract_prediction_value(consumed, field, allow_direct=allow_direct)
    if allow_direct and isinstance(pred, (str, list, tuple)):
        return pred
    if allow_direct and not isinstance(pred, Mapping):
        return str(pred)
    raise ValueError(f"Prediction has no {field!r} value: {type(pred).__name__}")


def _answer_match(prediction: str, answers: list[str], frac: float = 1.0) -> bool:
    if frac >= 1.0:
        return EM(prediction, answers)
    return F1(prediction, answers) >= frac


def _passage_match(passages: Sequence[str], answers: list[str]) -> bool:
    tokenized_answers = [_dpr_tokens(normalize_text(answer)) for answer in answers]

    def passage_has_answers(passage: str) -> bool:
        return _has_answer(tokenized_answers, normalize_text(passage))

    return any(passage_has_answers(passage) for passage in passages)


def answer_exact_match(
    example: Any,
    pred: Any,
    trace: Any = None,
    frac: float = 1.0,
) -> bool:
    """Evaluate exact match or F1-thresholded match for example/prediction.

    Accepts either msgflux ``Example(inputs, labels)`` objects, mappings, or
    DSPy-like objects exposing ``example.answer`` and ``pred.answer``.
    """
    del trace
    answer = _extract_example_answer(example)
    prediction = _extract_prediction_value(pred, "answer", allow_direct=True)

    if isinstance(answer, str):
        return _answer_match(prediction, [answer], frac=frac)
    if isinstance(answer, list):
        return _answer_match(prediction, answer, frac=frac)
    raise ValueError(f"Invalid answer type: {type(answer)}")


def answer_passage_match(
    example: Any,
    pred: Any,
    trace: Any = None,
) -> bool:
    """Return True if any passage in ``pred.context`` contains the answer(s)."""
    del trace
    answer = _extract_example_answer(example)
    context = _extract_prediction_value(pred, "context", allow_direct=True)
    if isinstance(context, str):
        passages = [context]
    elif isinstance(context, Sequence) and not isinstance(context, (bytes, bytearray)):
        passages = list(context)
    else:
        passages = [str(context)]

    if isinstance(answer, str):
        return _passage_match(passages, [answer])
    if isinstance(answer, list):
        return _passage_match(passages, answer)
    raise ValueError(f"Invalid answer type: {type(answer)}")


__all__ = [
    "EM",
    "F1",
    "HotPotF1",
    "answer_exact_match",
    "answer_passage_match",
    "em_score",
    "f1_score",
    "hotpot_f1_score",
    "normalize_text",
    "precision_score",
]
