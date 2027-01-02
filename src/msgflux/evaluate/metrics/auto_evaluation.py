"""LLM-based automatic evaluation metrics adapted from DSPy."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any

from msgflux.dsl.signature import InputField, OutputField, Signature
from msgflux.nn import Agent, Module

from .results import MetricResult


class SemanticRecallPrecision(Signature):
    """Compare a system's response to the ground truth to compute its recall and
    precision. If asked to reason, enumerate key ideas in each response, and
    whether they are present in the other response.
    """

    question: str = InputField()
    ground_truth: str = InputField()
    system_response: str = InputField()
    recall: float = OutputField(
        desc="fraction (out of 1.0) of ground truth covered by the system response"
    )
    precision: float = OutputField(
        desc="fraction (out of 1.0) of system response covered by the ground truth"
    )


class DecompositionalSemanticRecallPrecision(Signature):
    """Compare a system's response to the ground truth to compute recall and
    precision of key ideas. You will first enumerate key ideas in each response,
    discuss their overlap, and then report recall and precision.
    """

    question: str = InputField()
    ground_truth: str = InputField()
    system_response: str = InputField()
    ground_truth_key_ideas: str = OutputField(
        desc="enumeration of key ideas in the ground truth"
    )
    system_response_key_ideas: str = OutputField(
        desc="enumeration of key ideas in the system response"
    )
    discussion: str = OutputField(
        desc="discussion of the overlap between ground truth and system response"
    )
    recall: float = OutputField(
        desc="fraction (out of 1.0) of ground truth covered by the system response"
    )
    precision: float = OutputField(
        desc="fraction (out of 1.0) of system response covered by the ground truth"
    )


def f1_from_precision_recall(precision: float, recall: float) -> float:
    """Compute F1 from precision and recall, clamping both to ``[0, 1]``."""
    precision = max(0.0, min(1.0, precision))
    recall = max(0.0, min(1.0, recall))
    return (
        0.0
        if precision + recall == 0
        else 2 * (precision * recall) / (precision + recall)
    )


f1_score = f1_from_precision_recall


class AnswerCompleteness(Signature):
    """Estimate the completeness of a system's responses, against the ground
    truth. You will first enumerate key ideas in each response, discuss their
    overlap, and then report completeness.
    """

    question: str = InputField()
    ground_truth: str = InputField()
    system_response: str = InputField()
    ground_truth_key_ideas: str = OutputField(
        desc="enumeration of key ideas in the ground truth"
    )
    system_response_key_ideas: str = OutputField(
        desc="enumeration of key ideas in the system response"
    )
    discussion: str = OutputField(
        desc="discussion of the overlap between ground truth and system response"
    )
    completeness: float = OutputField(
        desc="fraction (out of 1.0) of ground truth covered by the system response"
    )


class AnswerGroundedness(Signature):
    """Estimate the groundedness of a system's responses, against real retrieved
    documents written by people. You will first enumerate whatever non-trivial or
    check-worthy claims are made in the system response, and then discuss the
    extent to which some or all of them can be deduced from the retrieved context
    and basic commonsense.
    """

    question: str = InputField()
    retrieved_context: str = InputField()
    system_response: str = InputField()
    system_response_claims: str = OutputField(
        desc="enumeration of non-trivial or check-worthy claims in the system response"
    )
    discussion: str = OutputField(
        desc="discussion of how supported the claims are by the retrieved context"
    )
    groundedness: float = OutputField(
        desc=(
            "fraction (out of 1.0) of system response supported by the retrieved "
            "context"
        )
    )


_MISSING = object()


def _lookup(obj: Any, names: Sequence[str], default: Any = _MISSING) -> Any:
    if isinstance(obj, Mapping):
        for name in names:
            if name in obj:
                return obj[name]
    else:
        for name in names:
            value = getattr(obj, name, _MISSING)
            if value is not _MISSING and not callable(value):
                return value
    return default


def _consume_if_response(value: Any) -> Any:
    if isinstance(value, (str, bytes, Mapping, Sequence)):
        return value
    consume = getattr(value, "consume", None)
    if callable(consume):
        consumed = consume()
        if consumed is not value:
            return consumed
    return value


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        for key in ("response", "answer", "text", "question", "input"):
            if key in value:
                return _to_text(value[key])
        return json.dumps(value, ensure_ascii=True, sort_keys=True)
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        return "\n\n".join(_to_text(item) for item in value)
    return str(value)


def _example_question(example: Any) -> str:
    question = _lookup(example, ("question",))
    if question is not _MISSING:
        return _to_text(question)
    inputs = _lookup(example, ("inputs",))
    if inputs is not _MISSING:
        return _to_text(inputs)
    return ""


def _example_ground_truth(example: Any) -> str:
    value = _lookup(example, ("response", "ground_truth", "answer", "labels"))
    if value is _MISSING:
        raise ValueError("Example has no ground-truth response or labels")
    return _to_text(value)


def _prediction_response(pred: Any) -> str:
    pred = _consume_if_response(pred)
    value = _lookup(pred, ("response", "answer", "output", "text"))
    if value is not _MISSING:
        return _to_text(value)
    return _to_text(pred)


def _prediction_context(pred: Any) -> str:
    pred = _consume_if_response(pred)
    value = _lookup(pred, ("context", "retrieved_context"))
    if value is _MISSING:
        raise ValueError("Prediction has no context value")
    return _to_text(value)


def _result_field(result: Any, name: str) -> float:
    value = _lookup(result, (name,))
    if value is _MISSING:
        raise ValueError(f"Metric judge result has no {name!r} field")
    return float(value)


def _with_trace(score: float, threshold: float, trace: Any) -> float | bool:
    return score if trace is None else score >= threshold


class SemanticF1(Module):
    """Compute semantic F1 between a prediction and ground truth via LM judgments.

    Args:
        model:
            Chat completion model, model gateway, agent generator, or model string.
        threshold:
            Minimum F1 score to accept during optimization. Defaults to ``0.66``.
        decompositional:
            If ``True``, uses ``DecompositionalSemanticRecallPrecision``. Defaults
            to ``False``.
    """

    def __init__(
        self,
        model: Any,
        *,
        threshold: float = 0.66,
        decompositional: bool = False,
    ) -> None:
        super().__init__()
        self.threshold = threshold
        self.decompositional = decompositional
        signature = (
            DecompositionalSemanticRecallPrecision
            if decompositional
            else SemanticRecallPrecision
        )
        self.module = Agent(
            name="semantic_f1",
            model=model,
            signature=signature,
        )

    def _build_result(self, scores: Any, trace: Any) -> MetricResult:
        precision = _result_field(scores, "precision")
        recall = _result_field(scores, "recall")
        score = _with_trace(
            f1_from_precision_recall(precision, recall),
            self.threshold,
            trace,
        )
        return MetricResult(
            score,
            {"precision": precision, "recall": recall},
        )

    def forward(self, example: Any, pred: Any, trace: Any = None) -> MetricResult:
        scores = self.module(
            question=_example_question(example),
            ground_truth=_example_ground_truth(example),
            system_response=_prediction_response(pred),
        )
        return self._build_result(scores, trace)

    async def aforward(
        self, example: Any, pred: Any, trace: Any = None
    ) -> MetricResult:
        scores = await self.module.acall(
            question=_example_question(example),
            ground_truth=_example_ground_truth(example),
            system_response=_prediction_response(pred),
        )
        return self._build_result(scores, trace)


class CompleteAndGrounded(Module):
    """Combine answer completeness and groundedness into a single score.

    Args:
        model:
            Chat completion model, model gateway, agent generator, or model string.
        threshold:
            Minimum score to accept during optimization. Defaults to ``0.66``.
    """

    def __init__(self, model: Any, *, threshold: float = 0.66) -> None:
        super().__init__()
        self.threshold = threshold
        self.completeness_module = Agent(
            name="answer_completeness",
            model=model,
            signature=AnswerCompleteness,
        )
        self.groundedness_module = Agent(
            name="answer_groundedness",
            model=model,
            signature=AnswerGroundedness,
        )

    def _build_result(
        self,
        completeness_result: Any,
        groundedness_result: Any,
        trace: Any,
    ) -> MetricResult:
        completeness = _result_field(completeness_result, "completeness")
        groundedness = _result_field(groundedness_result, "groundedness")
        score = _with_trace(
            f1_from_precision_recall(groundedness, completeness),
            self.threshold,
            trace,
        )
        return MetricResult(
            score,
            {"completeness": completeness, "groundedness": groundedness},
        )

    def forward(self, example: Any, pred: Any, trace: Any = None) -> MetricResult:
        question = _example_question(example)
        ground_truth = _example_ground_truth(example)
        system_response = _prediction_response(pred)
        completeness_result = self.completeness_module(
            question=question,
            ground_truth=ground_truth,
            system_response=system_response,
        )
        groundedness_result = self.groundedness_module(
            question=question,
            retrieved_context=_prediction_context(pred),
            system_response=system_response,
        )
        return self._build_result(completeness_result, groundedness_result, trace)

    async def aforward(
        self, example: Any, pred: Any, trace: Any = None
    ) -> MetricResult:
        question = _example_question(example)
        ground_truth = _example_ground_truth(example)
        system_response = _prediction_response(pred)
        completeness_result = await self.completeness_module.acall(
            question=question,
            ground_truth=ground_truth,
            system_response=system_response,
        )
        groundedness_result = await self.groundedness_module.acall(
            question=question,
            retrieved_context=_prediction_context(pred),
            system_response=system_response,
        )
        return self._build_result(completeness_result, groundedness_result, trace)


__all__ = [
    "AnswerCompleteness",
    "AnswerGroundedness",
    "CompleteAndGrounded",
    "DecompositionalSemanticRecallPrecision",
    "SemanticF1",
    "SemanticRecallPrecision",
    "f1_from_precision_recall",
]
