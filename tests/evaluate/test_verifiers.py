import asyncio
import math
import threading
import time
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from msgflux.core.dotdict import dotdict
from msgflux.core.examples import Example
from msgflux.evaluate.metrics import (
    ANSWER_RERANKING_CRITERIA,
    GROUNDED_ANSWER_VERIFICATION_CRITERIA,
    LLMAsVerifier,
    LLMAsVerifierMetric,
    PATCH_SELECTION_CRITERIA,
    ScoreScale,
    SWE_BENCH_VERIFIED_CRITERIA,
    SYNTHETIC_DATA_FILTERING_CRITERIA,
    TERMINAL_BENCH_CRITERIA,
    TOOL_TRACE_VERIFICATION_CRITERIA,
    TRAJECTORY_ANALYSIS_CRITERIA,
    VerificationCriterion,
    VerificationPromptInput,
    default_prompt_builder,
    format_swe_bench_trajectory,
    format_terminal_trajectory,
    llm_as_verifier_metric,
)
from msgflux.models.base import BaseModel
from msgflux.models.gateway import ModelGateway
from msgflux.models.response import ModelResponse
from msgflux.models.types import ChatCompletionModel


CRITERION = VerificationCriterion(
    id="correctness",
    name="Correctness",
    description="Assess whether the candidate is correct.",
)

SECOND_CRITERION = VerificationCriterion(
    id="completeness",
    name="Completeness",
    description="Assess whether the candidate fully answers the task.",
)


def _make_response(
    text,
    *,
    token,
    alternatives=None,
    usage=None,
):
    response = ModelResponse()
    response.add(text)
    metadata = {}
    if token is not None:
        metadata["logprobs"] = {
            "content": [
                {"token": "Analysis", "logprob": -0.2, "top_logprobs": []},
                {"token": "<score>", "logprob": -0.1, "top_logprobs": []},
                {
                    "token": token,
                    "logprob": -0.05,
                    "top_logprobs": alternatives or [],
                },
            ]
        }
    if usage is not None:
        metadata["usage"] = usage
    response.set_metadata(dotdict(metadata))
    response.set_response_type("text_generation")
    return response


def _make_pairwise_response(
    text,
    *,
    token_a,
    token_b,
):
    response = ModelResponse()
    response.add(text)
    response.set_metadata(
        dotdict(
            {
                "logprobs": {
                    "content": [
                        {"token": "Analysis", "logprob": -0.2, "top_logprobs": []},
                        {"token": "<score_A>", "logprob": -0.1, "top_logprobs": []},
                        {
                            "token": token_a,
                            "logprob": -0.05,
                            "top_logprobs": [{"token": token_a, "logprob": -0.05}],
                        },
                        {"token": "<score_B>", "logprob": -0.1, "top_logprobs": []},
                        {
                            "token": token_b,
                            "logprob": -0.05,
                            "top_logprobs": [{"token": token_b, "logprob": -0.05}],
                        },
                    ]
                }
            }
        )
    )
    response.set_response_type("text_generation")
    return response


def _make_weird_tagged_response():
    response = ModelResponse()
    response.add("Looks correct\n<score>A</score>")
    response.set_metadata(
        dotdict(
            {
                "logprobs": {
                    "content": [
                        {"token": "<", "logprob": -0.01, "top_logprobs": []},
                        {
                            "token": "20",
                            "logprob": -0.57,
                            "top_logprobs": [{"token": "20", "logprob": -0.57}],
                        },
                        {
                            "token": "A",
                            "logprob": -0.0001,
                            "top_logprobs": [
                                {"token": "A", "logprob": -0.0001},
                                {"token": "B", "logprob": -2.0},
                            ],
                        },
                        {"token": "</", "logprob": -0.01, "top_logprobs": []},
                        {
                            "token": "20",
                            "logprob": -0.57,
                            "top_logprobs": [{"token": "20", "logprob": -0.57}],
                        },
                        {
                            "token": "A",
                            "logprob": -0.0001,
                            "top_logprobs": [
                                {"token": "A", "logprob": -0.0001},
                                {"token": "B", "logprob": -2.0},
                            ],
                        },
                        {"token": ">", "logprob": 0.0, "top_logprobs": []},
                    ]
                }
            }
        )
    )
    response.set_response_type("text_generation")
    return response


def _make_malformed_score_response():
    response = ModelResponse()
    response.add("Looks correct\n<20A</score>")
    response.set_metadata(
        dotdict(
            {
                "logprobs": {
                    "content": [
                        {"token": "Analysis", "logprob": -0.2, "top_logprobs": []},
                        {"token": "<", "logprob": -0.1, "top_logprobs": []},
                        {"token": "20", "logprob": -0.5, "top_logprobs": []},
                        {
                            "token": "A",
                            "logprob": -0.01,
                            "top_logprobs": [
                                {"token": "A", "logprob": -0.01},
                                {"token": "B", "logprob": -2.0},
                            ],
                        },
                        {"token": "</score>", "logprob": -0.1, "top_logprobs": []},
                    ]
                }
            }
        )
    )
    response.set_response_type("text_generation")
    return response


def _make_content_response(text, content):
    response = ModelResponse()
    response.add(text)
    response.set_metadata(dotdict({"logprobs": {"content": content}}))
    response.set_response_type("text_generation")
    return response


class MockChatModel(BaseModel, ChatCompletionModel):
    def __init__(self, responses, model_id="mock-model", provider="mock"):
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
        return self.responses.pop(0)

    async def acall(self, **kwargs):
        self.calls.append(kwargs)
        if not self.responses:
            raise RuntimeError("No more responses available")
        return self.responses.pop(0)

    def serialize(self):
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "model_type": self.model_type,
        }


class DynamicPairwiseModel(BaseModel, ChatCompletionModel):
    def __init__(self):
        self.model_id = "dynamic-model"
        self.provider = "mock"
        self.calls = []

    def _initialize(self):
        pass

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        prompt = kwargs["messages"]
        token_a = "T"
        token_b = "T"
        if "**Trajectory A:**\nbest" in prompt:
            token_a = "A"
        elif "**Trajectory B:**\nbest" in prompt:
            token_b = "A"
        elif "**Trajectory A:**\nokay" in prompt:
            token_a = "H"
        elif "**Trajectory B:**\nokay" in prompt:
            token_b = "H"
        return _make_pairwise_response(
            f"Analysis\n<score_A>{token_a}</score_A>\n<score_B>{token_b}</score_B>",
            token_a=token_a,
            token_b=token_b,
        )

    async def acall(self, **kwargs):
        return self.__call__(**kwargs)

    def serialize(self):
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "model_type": self.model_type,
        }


class ConcurrentTrackingModel(BaseModel, ChatCompletionModel):
    def __init__(self, responses, delay=0.05):
        self.model_id = "concurrent-model"
        self.provider = "mock"
        self.responses = list(responses)
        self.delay = delay
        self.calls = []
        self.active_calls = 0
        self.max_active_calls = 0
        self._lock = threading.Lock()

    def _initialize(self):
        pass

    def _enter_call(self, kwargs):
        self.calls.append(kwargs)
        with self._lock:
            self.active_calls += 1
            self.max_active_calls = max(self.max_active_calls, self.active_calls)

    def _exit_call(self):
        with self._lock:
            self.active_calls -= 1

    def _pop_response(self):
        if not self.responses:
            raise RuntimeError("No more responses available")
        return self.responses.pop(0)

    def __call__(self, **kwargs):
        self._enter_call(kwargs)
        try:
            time.sleep(self.delay)
            return self._pop_response()
        finally:
            self._exit_call()

    async def acall(self, **kwargs):
        self._enter_call(kwargs)
        try:
            await asyncio.sleep(self.delay)
            return self._pop_response()
        finally:
            self._exit_call()

    def serialize(self):
        return {
            "model_id": self.model_id,
            "provider": self.provider,
            "model_type": self.model_type,
        }


class TestLLMAsVerifier:
    def test_default_prompt_builder_matches_reference_scale_and_tags(self):
        prompt = default_prompt_builder(
            VerificationPromptInput(
                task="What is 2 + 2?",
                criterion=CRITERION,
                candidates={"answer": "The answer is 4."},
                score_scale=ScoreScale.letter(),
            )
        )

        assert "**Rating Scale:**" in prompt
        assert "clearly and completely succeeded with verified output" in prompt
        assert "**Evaluation Guideline — Correctness:**" in prompt
        assert "<score> LETTER_A_TO_T </score>" in prompt
        assert "Begin your analysis now." in prompt

    def test_pairwise_prompt_matches_reference_layout(self):
        prompt = default_prompt_builder(
            VerificationPromptInput(
                task="Which answer is correct?",
                criterion=CRITERION,
                candidates={"a": "4", "b": "5"},
                score_scale=ScoreScale.letter(),
            )
        )

        assert "You will see a task description and two agent trajectories" in prompt
        assert "**Trajectory A:**\n4" in prompt
        assert "**Trajectory B:**\n5" in prompt
        assert "<score_A> LETTER_A_TO_T </score_A>" in prompt
        assert "<score_B> LETTER_A_TO_T </score_B>" in prompt
        assert prompt.index("**Evaluation Guideline") > prompt.index("**Task:**")

    @pytest.mark.parametrize(
        ("raw_token", "expected"),
        [
            ("A", "A"),
            ("a", "A"),
            (">A", "A"),
            ("A>", "A"),
            ("20T", "T"),
            ("<score>B</score>", "B"),
        ],
    )
    def test_score_scale_extracts_attached_and_tagged_tokens(self, raw_token, expected):
        assert ScoreScale.letter().extract_token(raw_token) == expected

    def test_single_candidate_matches_reference_expectation_formula(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[
                        {"token": "A", "logprob": -0.05},
                        {"token": "B", "logprob": -2.0},
                    ],
                )
            ]
        )
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        prob_a = math.exp(-0.05)
        prob_b = math.exp(-2.0)
        expected_value = (20 * prob_a + 19 * prob_b) / (prob_a + prob_b)
        expected_score = (expected_value - 1) / 19
        assert result.score == pytest.approx(expected_score)

    def test_single_candidate_uses_last_score_tag_in_logprobs(self):
        model = MockChatModel(
            [
                _make_content_response(
                    "Example <score>T</score>\nFinal\n<score>A</score>",
                    [
                        {"token": "Example ", "logprob": -0.1, "top_logprobs": []},
                        {"token": "<score>", "logprob": -0.1, "top_logprobs": []},
                        {
                            "token": "T",
                            "logprob": -0.01,
                            "top_logprobs": [
                                {"token": "T", "logprob": -0.01},
                                {"token": "A", "logprob": -5.0},
                            ],
                        },
                        {
                            "token": "</score>\nFinal\n",
                            "logprob": -0.1,
                            "top_logprobs": [],
                        },
                        {"token": "<score>", "logprob": -0.1, "top_logprobs": []},
                        {
                            "token": "A",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": "A", "logprob": -0.05},
                                {"token": "B", "logprob": -2.0},
                            ],
                        },
                        {"token": "</score>", "logprob": -0.1, "top_logprobs": []},
                    ],
                )
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            strict_logprobs=True,
        )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        evidence = result.criteria_results[0].attempts[0].evidence["answer"]
        assert evidence.method == "logprobs"
        assert evidence.raw_token == "A"
        assert result.score > 0.9

    def test_single_candidate_uses_last_score_tag_in_text_fallback(self):
        model = MockChatModel(
            [
                _make_response(
                    "Example <score>T</score>\nFinal\n<score>A</score>",
                    token=None,
                )
            ]
        )
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        evidence = result.criteria_results[0].attempts[0].evidence["answer"]
        assert evidence.method == "text"
        assert evidence.raw_token == "A"
        assert result.score == 1.0

    def test_single_candidate_extracts_fused_tag_score_token(self):
        model = MockChatModel(
            [
                _make_content_response(
                    "Analysis\n<score>A</score>",
                    [
                        {"token": "Analysis", "logprob": -0.1, "top_logprobs": []},
                        {"token": "\n<score", "logprob": -0.1, "top_logprobs": []},
                        {
                            "token": ">A",
                            "logprob": -0.05,
                            "top_logprobs": [
                                {"token": ">A", "logprob": -0.05},
                                {"token": ">T", "logprob": -2.0},
                            ],
                        },
                        {"token": "</score>", "logprob": -0.1, "top_logprobs": []},
                    ],
                )
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            strict_logprobs=True,
        )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        evidence = result.criteria_results[0].attempts[0].evidence["answer"]
        assert evidence.method == "logprobs"
        assert evidence.raw_token == ">A"
        assert set(evidence.token_probabilities) == {"A", "T"}
        assert 0.5 < result.score < 1.0

    def test_missing_score_tag_falls_back_to_neutral_score(self):
        model = MockChatModel([_make_response("No score here", token=None)])
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        evidence = result.criteria_results[0].attempts[0].evidence["answer"]
        assert evidence.method == "default"
        assert result.score == 0.5
        assert result.verdict == "uncertain"

    def test_trajectory_analysis_preset_sets_default_note(self):
        verifier = LLMAsVerifier.trajectory_analysis(
            model=MockChatModel([]),
        )

        assert verifier.ground_truth_note is not None
        assert [criterion.id for criterion in verifier.criteria] == [
            criterion.id for criterion in TRAJECTORY_ANALYSIS_CRITERIA
        ]

    def test_preset_respects_explicit_overrides(self):
        verifier = LLMAsVerifier.patch_selection(
            model=MockChatModel([]),
            ground_truth_note="Use only the patch diff as evidence.",
        )

        assert verifier.ground_truth_note == "Use only the patch diff as evidence."

    @pytest.mark.parametrize(
        ("factory_name", "expected_criteria"),
        [
            ("answer_reranking", ANSWER_RERANKING_CRITERIA),
            (
                "grounded_answer_verification",
                GROUNDED_ANSWER_VERIFICATION_CRITERIA,
            ),
            ("patch_selection", PATCH_SELECTION_CRITERIA),
            ("terminal_bench", TERMINAL_BENCH_CRITERIA),
            ("swe_bench_verified", SWE_BENCH_VERIFIED_CRITERIA),
            ("tool_trace_verification", TOOL_TRACE_VERIFICATION_CRITERIA),
            ("synthetic_data_filtering", SYNTHETIC_DATA_FILTERING_CRITERIA),
        ],
    )
    def test_presets_expose_expected_criteria(self, factory_name, expected_criteria):
        verifier = getattr(LLMAsVerifier, factory_name)(model=MockChatModel([]))

        assert [criterion.id for criterion in verifier.criteria] == [
            criterion.id for criterion in expected_criteria
        ]

    def test_single_candidate_uses_logprobs(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[
                        {"token": "A", "logprob": -0.05},
                        {"token": "B", "logprob": -2.0},
                    ],
                    usage={"total_tokens": 12},
                )
            ]
        )
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert result.score > 0.9
        assert result.metadata["mode"] == "single"
        attempt = result.criteria_results[0].attempts[0]
        assert attempt.evidence["answer"].method == "logprobs"
        assert attempt.metadata["usage"]["total_tokens"] == 12
        assert model.calls[0]["logprobs"] is True
        assert model.calls[0]["top_logprobs"] == 20

    def test_score_scale_granularity_updates_default_top_logprobs(self):
        verifier = LLMAsVerifier(
            model=MockChatModel([]),
            criteria=[CRITERION],
            score_scale=ScoreScale.letter(granularity=5),
        )

        assert verifier.top_logprobs == 5
        assert verifier.score_scale.ordered_tokens == ("A", "B", "C", "D", "E")

    def test_format_terminal_trajectory_renders_steps_and_metadata(self):
        candidate = format_terminal_trajectory(
            summary="Installed the binary and verified the version output.",
            metadata={
                "expected_output": "tool 1.2.0",
                "workspace": "/workspace/tooling",
            },
            steps=[
                {
                    "title": "Install binary",
                    "command": "cp ./tool /usr/local/bin/tool",
                    "output": "",
                    "exit_code": 0,
                },
                {
                    "command": "tool --version",
                    "output": "tool 1.2.0",
                    "exit_code": 0,
                },
            ],
            final_answer="Installation complete.",
        )

        assert candidate.startswith("Terminal Trajectory")
        assert "Summary:" in candidate
        assert "Metadata" in candidate
        assert "Expected Output:" in candidate
        assert "Step 1 — Install binary" in candidate
        assert "Command:\ncp ./tool /usr/local/bin/tool" in candidate
        assert "Final Answer:\nInstallation complete." in candidate

    def test_format_swe_bench_trajectory_includes_patch(self):
        candidate = format_swe_bench_trajectory(
            summary="Reproduced the bug, patched the parser, and reran tests.",
            steps=[
                {
                    "command": "pytest tests/test_parser.py -q",
                    "output": "1 failed, 4 passed",
                    "exit_code": 1,
                }
            ],
            patch=(
                "diff --git a/parser.py b/parser.py\n"
                "--- a/parser.py\n"
                "+++ b/parser.py\n"
                "@@ -1,3 +1,4 @@\n"
                "+return value.strip()\n"
            ),
            final_answer="Patched parser and verified the focused test.",
        )

        assert candidate.startswith("SWE-bench Trajectory")
        assert "Final Patch:" in candidate
        assert "diff --git a/parser.py b/parser.py" in candidate
        assert "Step 1" in candidate

    def test_format_trajectory_requires_some_evidence(self):
        with pytest.raises(ValueError, match="Provide at least one"):
            format_terminal_trajectory()

    def test_call_executes_attempts_concurrently(self):
        model = ConcurrentTrackingModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[{"token": "A", "logprob": -0.01}],
                )
                for _ in range(4)
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION, SECOND_CRITERION],
            n_verifications=2,
        )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert model.max_active_calls > 1
        assert len(model.calls) == 4

    def test_verbose_mode_exposes_prompt_and_raw_outputs(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[{"token": "A", "logprob": -0.01}],
                )
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            verbose=True,
        )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        attempt = result.criteria_results[0].attempts[0]
        assert attempt.prompt_text == model.calls[0]["messages"]
        assert result.metadata["verbose"] is True
        assert result.metadata["raw_outputs"][0]["prompt"] == model.calls[0]["messages"]
        assert (
            result.metadata["raw_outputs"][0]["response_text"]
            == "Looks correct\n<score>A</score>"
        )

    def test_single_candidate_falls_back_to_text_without_logprobs(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>B</score>",
                    token=None,
                )
            ]
        )
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert result.criteria_results[0].attempts[0].evidence["answer"].method == (
            "text"
        )

    def test_single_candidate_strict_logprobs_requires_metadata(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token=None,
                )
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            strict_logprobs=True,
        )

        with pytest.raises(ValueError, match="Unable to extract logprobs"):
            verifier(
                task="What is 2 + 2?",
                candidates={"answer": "The answer is 4."},
            )

    def test_pairwise_comparison_sets_winner(self):
        model = MockChatModel(
            [
                _make_pairwise_response(
                    "Analysis\n<score_A>A</score_A>\n<score_B>T</score_B>",
                    token_a="A",
                    token_b="T",
                )
            ]
        )
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = verifier(
            task="Which answer is correct?",
            candidates={"correct": "4", "wrong": "5"},
        )

        assert result.verdict == "correct"
        assert result.winner == "correct"
        assert result.scores["correct"] > result.scores["wrong"]

    def test_single_candidate_matches_realistic_tag_tokenization(self):
        model = MockChatModel([_make_weird_tagged_response()])
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            strict_logprobs=True,
        )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert result.criteria_results[0].attempts[0].evidence["answer"].method == (
            "logprobs"
        )

    def test_single_candidate_handles_malformed_score_tag_with_logprobs(self):
        model = MockChatModel([_make_malformed_score_response()])
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            strict_logprobs=True,
        )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert result.criteria_results[0].attempts[0].evidence["answer"].method == (
            "logprobs"
        )

    def test_accepts_model_gateway(self):
        gateway = ModelGateway(
            models=[
                {
                    "model_name": "primary",
                    "model": MockChatModel(
                        [
                            _make_response(
                                "Looks correct\n<score>A</score>",
                                token="A",
                                alternatives=[{"token": "A", "logprob": -0.01}],
                            )
                        ]
                    ),
                }
            ]
        )
        verifier = LLMAsVerifier(model=gateway, criteria=[CRITERION])

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert result.metadata["model_provider"] == "gateway"

    def test_resolves_string_model(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[{"token": "A", "logprob": -0.01}],
                )
            ]
        )

        with patch(
            "msgflux.evaluate.metrics.llm_as_a_verifier.Model.chat_completion"
        ) as mock_chat_completion:
            mock_chat_completion.return_value = model
            verifier = LLMAsVerifier(
                model="openai/gpt-4.1-mini",
                criteria=[CRITERION],
            )

        result = verifier(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        mock_chat_completion.assert_called_once_with("openai/gpt-4.1-mini")

    @pytest.mark.asyncio
    async def test_acall_uses_async_model_path(self):
        model = MockChatModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[{"token": "A", "logprob": -0.01}],
                )
            ]
        )
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])

        result = await verifier.acall(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert model.calls[0]["logprobs"] is True

    @pytest.mark.asyncio
    async def test_acall_executes_attempts_concurrently(self):
        model = ConcurrentTrackingModel(
            [
                _make_response(
                    "Looks correct\n<score>A</score>",
                    token="A",
                    alternatives=[{"token": "A", "logprob": -0.01}],
                )
                for _ in range(4)
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION, SECOND_CRITERION],
            n_verifications=2,
        )

        result = await verifier.acall(
            task="What is 2 + 2?",
            candidates={"answer": "The answer is 4."},
        )

        assert result.verdict == "pass"
        assert model.max_active_calls > 1
        assert len(model.calls) == 4

    def test_select_best_runs_probabilistic_pivot_tournament(self):
        verifier = LLMAsVerifier(
            model=DynamicPairwiseModel(),
            criteria=[CRITERION],
        )

        result = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={
                "best": "best",
                "okay": "okay",
                "bad": "bad",
            },
        )

        assert result.winner == "best"
        assert result.ranking[0] == "best"
        assert result.wins["best"] > result.wins["okay"]
        assert result.wins["okay"] > result.wins["bad"]
        assert len(result.matches) == 6
        assert result.metadata["n_comparisons"] == 6
        assert result.metadata["pivots"] == 2
        assert result.metadata["seed"] == 0

    def test_select_best_supports_single_candidate(self):
        verifier = LLMAsVerifier(
            model=DynamicPairwiseModel(),
            criteria=[CRITERION],
        )

        result = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={"only": "answer"},
        )

        assert result.winner == "only"
        assert result.ranking == ["only"]
        assert result.wins == {"only": 1.0}
        assert result.matches == []
        assert result.metadata["n_comparisons"] == 0

    def test_select_best_pivots_and_seed_are_reproducible(self):
        verifier = LLMAsVerifier(
            model=DynamicPairwiseModel(),
            criteria=[CRITERION],
        )

        first = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={"best": "best", "okay": "okay", "bad": "bad"},
            pivots=1,
            seed=7,
        )
        second = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={"best": "best", "okay": "okay", "bad": "bad"},
            pivots=1,
            seed=7,
        )

        assert first.winner == second.winner == "best"
        assert first.wins == second.wins
        assert [
            (match.candidate_a_label, match.candidate_b_label)
            for match in first.matches
        ] == [
            (match.candidate_a_label, match.candidate_b_label)
            for match in second.matches
        ]

    def test_select_best_alternates_slots_for_repeated_verifications(self):
        model = MockChatModel(
            [
                _make_pairwise_response(
                    "Analysis\n<score_A>A</score_A>\n<score_B>T</score_B>",
                    token_a="A",
                    token_b="T",
                )
                for _ in range(4)
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
            n_verifications=2,
        )

        result = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={"first": "one", "second": "two"},
        )

        assert result.winner == "first"
        assert len(model.calls) == 4
        prompts = [call["messages"] for call in model.calls]
        assert sum("**Trajectory A:**\none" in p for p in prompts) == 2
        assert sum("**Trajectory A:**\ntwo" in p for p in prompts) == 2

    def test_select_best_executes_matches_concurrently(self):
        model = ConcurrentTrackingModel(
            [
                _make_pairwise_response(
                    "Analysis\n<score_A>A</score_A>\n<score_B>T</score_B>",
                    token_a="A",
                    token_b="T",
                )
                for _ in range(2)
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
        )

        result = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={"best": "best", "bad": "bad"},
        )

        assert result.winner == "best"
        assert model.max_active_calls > 1
        assert len(model.calls) == 2

    def test_select_best_verbose_mode_aggregates_match_outputs(self):
        verifier = LLMAsVerifier(
            model=DynamicPairwiseModel(),
            criteria=[CRITERION],
            verbose=True,
        )

        result = verifier.select_best(
            task="Pick the strongest final answer.",
            candidates={
                "best": "best",
                "okay": "okay",
                "bad": "bad",
            },
        )

        assert result.metadata["verbose"] is True
        assert len(result.metadata["raw_outputs"]) == 6
        assert result.metadata["raw_outputs"][0]["outputs"]

    @pytest.mark.asyncio
    async def test_aselect_best_executes_matches_concurrently(self):
        model = ConcurrentTrackingModel(
            [
                _make_pairwise_response(
                    "Analysis\n<score_A>A</score_A>\n<score_B>T</score_B>",
                    token_a="A",
                    token_b="T",
                )
                for _ in range(2)
            ]
        )
        verifier = LLMAsVerifier(
            model=model,
            criteria=[CRITERION],
        )

        result = await verifier.aselect_best(
            task="Pick the strongest final answer.",
            candidates={"best": "best", "bad": "bad"},
        )

        assert result.winner == "best"
        assert model.max_active_calls > 1
        assert len(model.calls) == 2

    def test_call_rejects_more_than_two_candidates(self):
        verifier = LLMAsVerifier(
            model=DynamicPairwiseModel(),
            criteria=[CRITERION],
        )

        with pytest.raises(ValueError, match="at most 2 item"):
            verifier(
                task="Pick the strongest final answer.",
                candidates={
                    "best": "best",
                    "okay": "okay",
                    "bad": "bad",
                },
            )

    def test_model_request_kwargs_cannot_override_verifier_keys(self):
        model = MockChatModel([])

        with pytest.raises(ValueError, match="verifier-managed keys"):
            LLMAsVerifier(
                model=model,
                criteria=[CRITERION],
                model_request_kwargs={"stream": True},
            )


class TestLLMAsVerifierMetric:
    @staticmethod
    def _passing_response():
        return _make_response(
            "Looks correct\n<score>A</score>",
            token="A",
            alternatives=[{"token": "A", "logprob": -0.01}],
        )

    @staticmethod
    def _failing_response():
        return _make_response(
            "Looks incorrect\n<score>T</score>",
            token="T",
            alternatives=[{"token": "T", "logprob": -0.01}],
        )

    def test_as_metric_returns_score_and_feedback(self):
        model = MockChatModel([self._passing_response()])
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])
        metric = verifier.as_metric()
        example = Example("What is 2 + 2?", "4")

        score, feedback = metric(example, "The answer is 4.")

        assert isinstance(metric, LLMAsVerifierMetric)
        assert score > 0.9
        assert feedback == {"feedback": "pass"}
        assert "What is 2 + 2?" in model.calls[0]["messages"]
        assert "The answer is 4." in model.calls[0]["messages"]

    def test_as_metric_binarizes_score_when_trace_is_set(self):
        model = MockChatModel([self._passing_response(), self._failing_response()])
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])
        metric = verifier.as_metric(threshold=0.7)
        example = SimpleNamespace(question="What is 2 + 2?", answer="4")

        score, _ = metric(example, {"answer": "4"})
        assert isinstance(score, float)
        assert score > 0.9

        gated, feedback = metric.forward(example, {"answer": "4"}, trace=object())
        assert gated is False
        assert feedback == {"feedback": "fail"}

    def test_llm_as_verifier_metric_factory_accepts_options(self):
        model = MockChatModel([self._passing_response()])
        verifier = LLMAsVerifier(model=model, criteria=[CRITERION])
        metric = llm_as_verifier_metric(
            verifier,
            criteria=[SECOND_CRITERION],
            threshold=0.8,
        )

        score, feedback = metric(Example("What is 2 + 2?", "4"), "4")

        assert score > 0.9
        assert feedback == {"feedback": "pass"}
        assert metric.threshold == 0.8
        assert "the candidate fully answers the task" in model.calls[0]["messages"]

    def test_as_metric_validates_threshold(self):
        verifier = LLMAsVerifier(model=MockChatModel([]), criteria=[CRITERION])

        with pytest.raises(ValueError, match="threshold"):
            verifier.as_metric(threshold=1.5)
