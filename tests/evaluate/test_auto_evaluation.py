from types import SimpleNamespace

import pytest

from msgflux import Example
from msgflux.core.dotdict import dotdict
from msgflux.evaluate.metrics import CompleteAndGrounded, MetricResult, SemanticF1
from msgflux.models.base import BaseModel
from msgflux.models.response import ModelResponse
from msgflux.models.types import ChatCompletionModel
from msgflux.nn import Agent


class StructuredMockModel(BaseModel, ChatCompletionModel):
    def __init__(self, responses, provider="mock", model_id="judge-model"):
        self.model_id = model_id
        self.provider = provider
        self.responses = list(responses)
        self.calls = []

    def _initialize(self):
        pass

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise RuntimeError("No more responses available")
        response = ModelResponse()
        response.set_response_type("structured")
        response.add(dotdict(self.responses.pop(0)))
        return response

    async def acall(self, **kwargs):
        return self(**kwargs)

    def serialize(self):
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "model_type": self.model_type,
        }


def test_semantic_f1_returns_metric_result_and_component_feedback():
    model = StructuredMockModel([{"precision": 0.8, "recall": 0.6}])
    metric = SemanticF1(model=model)
    example = Example("What is 1+1?", "2")

    result = metric(example, "2")

    assert isinstance(metric.module, Agent)
    assert isinstance(result, MetricResult)
    assert result.score == pytest.approx(2 * 0.8 * 0.6 / (0.8 + 0.6))
    assert result.feedback == {"precision": 0.8, "recall": 0.6}
    assert "What is 1+1?" in model.calls[0]["messages"][0]["content"]
    assert "2" in model.calls[0]["messages"][0]["content"]


def test_semantic_f1_accepts_dspy_like_objects():
    model = StructuredMockModel([{"precision": 1.0, "recall": 1.0}])
    metric = SemanticF1(model=model)
    example = SimpleNamespace(question="What is 1+1?", response="2")
    pred = SimpleNamespace(response="2")

    result = metric(example, pred)

    assert result.score == 1.0


def test_semantic_f1_trace_binarizes_with_threshold():
    model = StructuredMockModel(
        [
            {"precision": 0.8, "recall": 0.6},
            {"precision": 0.9, "recall": 0.9},
        ]
    )
    metric = SemanticF1(model=model, threshold=0.7)
    example = Example("What is 1+1?", "2")

    rejected = metric(example, "2", trace=object())
    accepted = metric(example, "2", trace=object())

    assert rejected.score is False
    assert accepted.score is True


def test_semantic_f1_decompositional_uses_decompositional_signature():
    model = StructuredMockModel(
        [
            {
                "ground_truth_key_ideas": "2",
                "system_response_key_ideas": "two",
                "discussion": "same idea",
                "precision": 0.8,
                "recall": 0.6,
            }
        ]
    )
    metric = SemanticF1(model=model, decompositional=True)

    result = metric(Example("What is 1+1?", "2"), "two")

    assert result.score == pytest.approx(2 * 0.8 * 0.6 / (0.8 + 0.6))
    assert "ground_truth_key_ideas" in model.calls[0]["system_prompt"]
    assert "discussion" in model.calls[0]["system_prompt"]


def test_complete_and_grounded_combines_completeness_and_groundedness():
    model = StructuredMockModel(
        [
            {"completeness": 0.9},
            {"groundedness": 0.8},
        ]
    )
    metric = CompleteAndGrounded(model=model)
    example = SimpleNamespace(question="What is 1+1?", response="2")
    pred = SimpleNamespace(response="2", context="The sum is 2.")

    result = metric(example, pred)

    assert isinstance(result, MetricResult)
    assert result.score == pytest.approx(2 * 0.9 * 0.8 / (0.9 + 0.8))
    assert result.feedback == {"completeness": 0.9, "groundedness": 0.8}
    assert len(model.calls) == 2
    assert "completeness" in model.calls[0]["system_prompt"].lower()
    assert "groundedness" in model.calls[1]["system_prompt"].lower()
    assert "The sum is 2." in model.calls[1]["messages"][0]["content"]


def test_complete_and_grounded_accepts_mapping_prediction_and_trace():
    model = StructuredMockModel(
        [
            {"completeness": 0.9},
            {"groundedness": 0.9},
        ]
    )
    metric = CompleteAndGrounded(model=model, threshold=0.7)

    result = metric(
        Example("What is 1+1?", "2"),
        {"response": "2", "context": "The sum is 2."},
        trace=True,
    )

    assert result.score is True


def test_semantic_metrics_extract_context_error_when_missing():
    model = StructuredMockModel([{"completeness": 1.0}])
    metric = CompleteAndGrounded(model=model)

    with pytest.raises(ValueError, match="no context"):
        metric(
            SimpleNamespace(question="q", response="a"),
            SimpleNamespace(response="a"),
        )
