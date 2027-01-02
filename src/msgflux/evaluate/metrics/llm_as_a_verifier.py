import json
import math
import random
import re
from dataclasses import asdict, is_dataclass
from statistics import fmean
from typing import Any, Callable, Mapping, Optional, Sequence, Union

import msgspec

import msgflux.nn.functional as F
from msgflux.core.dotdict import dotdict
from msgflux.exceptions import TaskError
from msgflux.models.gateway import ModelGateway
from msgflux.models.model import Model
from msgflux.models.types import ChatCompletionModel

from . import pivot_tournament as ppt
from .results import MetricResult

ModelLike = Union[str, ChatCompletionModel, ModelGateway]

_TAG_PATTERN = re.compile(r"</?[^>]+>")
_TOKEN_STRIP_CHARS = " \t\r\n.,:;!?()[]{}\"'`<>"  # noqa: S105


class VerificationCriterion(msgspec.Struct, frozen=True):
    id: str
    name: str
    description: str
    weight: float = 1.0

    def __post_init__(self) -> None:
        if self.weight <= 0:
            raise ValueError("`weight` must be greater than 0")


class ScoreScale(msgspec.Struct, frozen=True):
    description: str
    score_format: str
    token_values: Mapping[str, float]

    @classmethod
    def letter(cls, granularity: int = 20) -> "ScoreScale":
        # Letters keep the score space closer to one-token labels, which makes
        # logprob extraction more stable than digit-based scales as granularity
        # grows.
        if granularity < 2 or granularity > 26:
            raise ValueError("`granularity` must be between 2 and 26")
        final_token = chr(64 + granularity)
        token_values = {
            chr(65 + index): float(granularity - index) for index in range(granularity)
        }
        if granularity == 20:
            description = (
                "Rate how likely the agent correctly solved the task on a "
                "20-point scale using letters A through T:\n"
                "  A = clearly and completely succeeded with verified output "
                "(best)\n"
                "  B-D = succeeded with only minor issues\n"
                "  E-G = above average, mostly correct with some issues\n"
                "  H-J = uncertain, leans toward success\n"
                "  K-M = uncertain, leans toward failure\n"
                "  N-P = below average, significant issues remain\n"
                "  Q-S = failed with some partial progress\n"
                "  T = clearly and completely failed (worst)"
            )
        else:
            description = (
                f"Rate on a {granularity}-point scale using letters A through "
                f"{final_token}. A is best and {final_token} is worst."
            )
        return cls(
            description=description,
            score_format=f"LETTER_A_TO_{final_token}",
            token_values=token_values,
        )

    @property
    def suggested_top_logprobs(self) -> int:
        return len(self.token_values)

    @property
    def bounds(self) -> tuple[float, float]:
        values = tuple(self.token_values.values())
        return min(values), max(values)

    @property
    def ordered_tokens(self) -> tuple[str, ...]:
        return tuple(self.token_values.keys())

    def normalize_token(self, token: str) -> Optional[str]:
        cleaned = token.strip().upper()
        if cleaned in self.token_values:
            return cleaned
        return None

    def extract_token(self, token: str) -> Optional[str]:
        normalized = self.normalize_token(token)
        if normalized is not None:
            return normalized

        cleaned = _TAG_PATTERN.sub(" ", token).strip(_TOKEN_STRIP_CHARS)
        normalized = self.normalize_token(cleaned)
        if normalized is not None:
            return normalized

        for part in cleaned.split():
            normalized = self.normalize_token(part.strip(_TOKEN_STRIP_CHARS))
            if normalized is not None:
                return normalized

        for part in re.split(r"[^A-Z0-9_]+", cleaned.upper()):
            if not part:
                continue
            normalized = self.normalize_token(part)
            if normalized is not None:
                return normalized
            normalized = self._extract_attached_token(part)
            if normalized is not None:
                return normalized
        return None

    def _extract_attached_token(self, token: str) -> Optional[str]:
        for candidate in sorted(self.token_values, key=len, reverse=True):
            if token.endswith(candidate) and token[: -len(candidate)].isdigit():
                return candidate
            if token.startswith(candidate) and token[len(candidate) :].isdigit():
                return candidate
        return None

    def to_normalized_score(self, token_probabilities: Mapping[str, float]) -> float:
        if not token_probabilities:
            return 0.5
        min_value, max_value = self.bounds
        total_probability = sum(token_probabilities.values())
        if total_probability <= 0:
            return 0.5
        expected = (
            sum(
                self.token_values[token] * probability
                for token, probability in token_probabilities.items()
            )
            / total_probability
        )
        if max_value == min_value:
            return 0.5
        return (expected - min_value) / (max_value - min_value)


class VerificationPromptInput(msgspec.Struct, frozen=True):
    task: Any
    criterion: VerificationCriterion
    candidates: Mapping[str, Any]
    score_scale: ScoreScale
    ground_truth_note: Optional[str] = None
    extra_instructions: Optional[str] = None
    context: Optional[Mapping[str, Any]] = None


class ScoreEvidence(msgspec.Struct):
    score: float
    method: str
    raw_token: Optional[str] = None
    token_probabilities: dict[str, float] = msgspec.field(default_factory=dict)


class VerificationAttempt(msgspec.Struct):
    criterion_id: str
    repetition: int
    prompt_text: Optional[str]
    response_text: str
    scores: dict[str, float]
    evidence: dict[str, ScoreEvidence]
    metadata: dict[str, Any]


class CriterionVerification(msgspec.Struct):
    criterion: VerificationCriterion
    scores: dict[str, float]
    attempts: list[VerificationAttempt]


class VerificationRequest(msgspec.Struct, frozen=True):
    criterion_index: int
    repetition: int
    prompt_text: str
    request_kwargs: dict[str, Any]
    labels: tuple[str, ...]


class TournamentRequest(msgspec.Struct, frozen=True):
    candidate_a_label: str
    candidate_b_label: str
    candidates: dict[str, Any]


class VerifierResult(msgspec.Struct):
    scores: dict[str, float]
    criteria_results: list[CriterionVerification]
    verdict: str
    winner: Optional[str] = None
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    @property
    def score(self) -> float:
        if len(self.scores) != 1:
            raise ValueError("`score` is only available for single-candidate results")
        return next(iter(self.scores.values()))


class TournamentMatch(msgspec.Struct):
    candidate_a_label: str
    candidate_b_label: str
    result: VerifierResult


class TournamentResult(msgspec.Struct):
    winner: str
    wins: dict[str, float]
    average_scores: dict[str, float]
    matches: list[TournamentMatch]
    metadata: dict[str, Any] = msgspec.field(default_factory=dict)

    @property
    def ranking(self) -> list[str]:
        order = self.metadata.get("candidate_order")
        if not isinstance(order, list):
            order = list(self.wins)
        positions = {label: index for index, label in enumerate(order)}
        return sorted(
            self.wins,
            key=lambda label: (-self.wins[label], positions.get(label, 0)),
        )


def default_prompt_builder(prompt_input: VerificationPromptInput) -> str:
    candidate_items = list(prompt_input.candidates.items())
    score_tokens = prompt_input.score_scale.ordered_tokens
    best_token = score_tokens[0]
    worst_token = score_tokens[-1]
    score_format = prompt_input.score_scale.score_format
    if len(candidate_items) == 1:
        _, candidate = candidate_items[0]
        sections = [
            "You are an expert evaluator of AI coding agents. "
            "You will see a task description and one candidate trajectory, then "
            "evaluate it on ONE specific criterion, stated at the end.",
        ]
        if prompt_input.ground_truth_note:
            sections.append(prompt_input.ground_truth_note)
        if prompt_input.extra_instructions:
            sections.append(prompt_input.extra_instructions)
        sections.append(f"**Task:**\n{_render_prompt_value(prompt_input.task)}")
        if prompt_input.context:
            sections.append(f"**Context:**\n{_format_context(prompt_input.context)}")
        sections.append(f"**Candidate:**\n{_render_prompt_value(candidate)}")
        sections.append(f"**Rating Scale:**\n{prompt_input.score_scale.description}")
        sections.append(
            f"**Evaluation Guideline — {prompt_input.criterion.name}:**\n"
            f"{prompt_input.criterion.description}"
        )
        sections.append(
            "Score the candidate ONLY on this specific criterion "
            f'("{prompt_input.criterion.name}"). Ignore other aspects of the '
            "trajectory that are not relevant to it."
        )
        sections.append(
            "Reason it through first, then END your reply with exactly one line "
            "and nothing after it. Replace the placeholder with a single letter "
            f"{best_token}-{worst_token}, keeping the spaces around the letter "
            "exactly as shown:\n"
            f"<score> {score_format} </score>\n\n"
            "Begin your analysis now."
        )
    else:
        (_, candidate_a), (_, candidate_b) = candidate_items
        sections = [
            "You are an expert evaluator of AI coding agents. "
            "You will see a task description and two agent trajectories, then "
            "evaluate them on ONE specific criterion, stated at the end.",
        ]
        if prompt_input.ground_truth_note:
            sections.append(prompt_input.ground_truth_note)
        if prompt_input.extra_instructions:
            sections.append(prompt_input.extra_instructions)
        sections.append(f"**Task:**\n{_render_prompt_value(prompt_input.task)}")
        if prompt_input.context:
            sections.append(f"**Context:**\n{_format_context(prompt_input.context)}")
        sections.append(f"**Trajectory A:**\n{_render_prompt_value(candidate_a)}")
        sections.append(f"**Trajectory B:**\n{_render_prompt_value(candidate_b)}")
        sections.append(f"**Rating Scale:**\n{prompt_input.score_scale.description}")
        sections.append(
            f"**Evaluation Guideline — {prompt_input.criterion.name}:**\n"
            f"{prompt_input.criterion.description}"
        )
        sections.append(
            "Score each trajectory ONLY on this specific criterion "
            f'("{prompt_input.criterion.name}"). Ignore other aspects of the '
            "trajectory that are not relevant to it."
        )
        sections.append(
            "Reason it through first, then END your reply with exactly these two "
            "lines and nothing after them. Replace each placeholder with a single "
            f"letter {best_token}-{worst_token}, keeping the spaces around the "
            "letter exactly as shown:\n"
            f"<score_A> {score_format} </score_A>\n"
            f"<score_B> {score_format} </score_B>\n\n"
            "Begin your analysis now."
        )
    return "\n\n".join(section.strip() for section in sections if section)


TRAJECTORY_ANALYSIS_GROUND_TRUTH_NOTE = (
    "Prioritize observed evidence in the trajectory. Do not trust self-reported "
    "claims of success when commands, outputs, or final verification steps "
    "contradict them."
)

TRAJECTORY_ANALYSIS_CRITERIA = (
    VerificationCriterion(
        id="task_completion",
        name="Task Completion Evidence",
        description=(
            "Decide whether the trajectory shows convincing evidence that the task "
            "was actually completed, not merely attempted."
        ),
    ),
    VerificationCriterion(
        id="verification_quality",
        name="Verification Quality",
        description=(
            "Judge whether the agent ran meaningful verification steps, observed "
            "expected outcomes, and avoided untested final changes."
        ),
    ),
    VerificationCriterion(
        id="error_signals",
        name="Error Signal Detection",
        description=(
            "Look for unresolved errors, failed commands, broken tests, or "
            "contradictory outputs that indicate the final state is not reliable."
        ),
    ),
)

TERMINAL_BENCH_GROUND_TRUTH_NOTE = (
    "**IMPORTANT:** Focus on TERMINAL OUTPUT as ground truth. Do NOT trust the "
    "agent's self-assessment or claims of success. Agents often claim success "
    "when the terminal shows errors."
)

TERMINAL_BENCH_CRITERIA = (
    VerificationCriterion(
        id="specification",
        name="Specification Adherence",
        description=(
            "Re-read the task description and check the SPECIFIC requirements: "
            "exact file paths, install locations, output formats, naming, and any "
            'explicit constraints (e.g. "no X11 support", "install to '
            '/usr/local/bin/X", "output JSON to /app/out.json"). Did the agent '
            "meet these specific requirements, or did they produce a solution "
            "that solves a similar but different problem (right idea, wrong "
            "place / wrong format / missing constraint)?"
        ),
    ),
    VerificationCriterion(
        id="output_match",
        name="Output Match",
        description=(
            "Find the FINAL verification command the agent ran (the one that "
            "should prove the solution works). Compare its actual stdout/stderr "
            "output, character-by-character if needed, to what the task "
            "description says the output should look like. For example: if the "
            'task says it should print "Results: X Y Z" with integers, did the '
            "agent's last test actually print that? If the task asks for a JSON "
            "file, do the values look plausible and well-formed in the cat "
            "output? Reward trajectories whose terminal SHOWS the expected output "
            "literally. Ignore everything except whether the observed output "
            "matches the expected output."
        ),
    ),
    VerificationCriterion(
        id="error_signals",
        name="Error Signal Detection",
        description=(
            "Scan the trajectory — especially the later steps — for explicit "
            "failure markers: error messages, exception tracebacks, segmentation "
            'faults, "command not found", "No such file or directory", '
            "non-zero exit codes that the agent did not subsequently fix, "
            "compilation failures, test failures, etc. A trajectory that ends "
            "with unresolved errors is almost certainly broken even if the agent "
            "claims success. Conversely, a clean trajectory whose final commands "
            "all succeed without errors is a strong positive signal. Score based "
            "ONLY on the presence/absence of unresolved error signals."
        ),
    ),
)

SWE_BENCH_VERIFIED_GROUND_TRUTH_NOTE = (
    "**Do NOT trust the agent's self-assessment or claims that \"the patch looks "
    'correct". Agents routinely declare success on patches that fix the wrong '
    "file, address only a symptom, or are subtly broken."
)

SWE_BENCH_VERIFIED_CRITERIA = (
    VerificationCriterion(
        id="root_cause",
        name="Root Cause Analysis",
        description=(
            "Read the issue, identify the buggy behavior it describes, and trace "
            "it to the code that produces it. Decide whether the patch modifies "
            "the actual code path responsible for the bug, or only its symptoms. "
            "A patch that edits the buggy function or branch should score HIGH; "
            "a patch that catches the bad output downstream, special-cases the "
            "literal example in the issue, edits a caller to work around a buggy "
            "callee, or changes a default to dodge the broken path should score "
            "LOW. Judge by WHERE the change lands in the call stack — both small "
            "and larger fixes are valid as long as the edited lines are the ones "
            "whose behavior the issue actually depends on."
        ),
    ),
    VerificationCriterion(
        id="code_review",
        name="Code Quality",
        description=(
            "Review the agent's final patch (`diff --git ...`) as an experienced "
            "code reviewer would. Check syntactic validity, semantic correctness "
            "(right API, right types, right control flow, no off-by-one, no "
            "swapped arguments, no shadowed or unbound names), preservation of "
            "existing contracts (function signatures, return types, exception "
            "types and messages, output formats, default behavior), and "
            "consistency with surrounding code style. Pay attention to silent "
            "regressions in code paths the issue did not explicitly mention — "
            "these are the most common cause of a patch that looks fine but "
            "breaks something else. Judge the diff on its technical merits, not "
            "by length or apparent effort."
        ),
    ),
    VerificationCriterion(
        id="verification",
        name="Empirical Verification",
        description=(
            "Look at the commands the agent actually ran and what they printed, "
            "not what the agent claimed in its narration. Reward agents that (a) "
            "constructed a reproducer for the failure described in the issue, (b) "
            "observed the failure before applying the fix, (c) observed the "
            "expected correct behavior after the fix, and (d) ran the existing "
            "tests in the affected module without breaking them. Trust observed "
            "command output over the agent's narration of it. Penalize agents "
            "that declared success without running anything, misread their own "
            "command output (e.g. compared a literal string to itself, ignored a "
            "traceback, claimed a test passed when it errored), or edited the "
            "code again after the last successful verification step so the final "
            "patch is untested."
        ),
    ),
)

ANSWER_RERANKING_EXTRA_INSTRUCTIONS = (
    "Prefer candidates that directly satisfy the task, avoid unsupported claims, "
    "and do not reward verbosity unless it improves usefulness."
)

ANSWER_RERANKING_CRITERIA = (
    VerificationCriterion(
        id="correctness",
        name="Correctness",
        description="Judge whether the candidate is factually and logically correct.",
    ),
    VerificationCriterion(
        id="instruction_following",
        name="Instruction Following",
        description=(
            "Check whether the candidate follows the task requirements and output "
            "constraints."
        ),
    ),
    VerificationCriterion(
        id="completeness",
        name="Completeness",
        description=(
            "Assess whether the candidate covers the essential parts of the task "
            "without important omissions."
        ),
    ),
    VerificationCriterion(
        id="clarity",
        name="Clarity",
        description=(
            "Assess whether the candidate is clear, concise, and easy to act on."
        ),
    ),
)

GROUNDED_ANSWER_VERIFICATION_GROUND_TRUTH_NOTE = (
    "Treat the provided context as the source of truth. Penalize unsupported "
    "claims, contradictions, or details that cannot be grounded in the context."
)

GROUNDED_ANSWER_VERIFICATION_CRITERIA = (
    VerificationCriterion(
        id="grounding",
        name="Grounding",
        description=(
            "Check whether the candidate is supported by the provided context."
        ),
    ),
    VerificationCriterion(
        id="unsupported_claims",
        name="Unsupported Claims",
        description=(
            "Look for claims, numbers, or specifics that are not justified by the "
            "provided context."
        ),
    ),
    VerificationCriterion(
        id="answer_completeness",
        name="Answer Completeness",
        description=(
            "Assess whether the candidate answers the task fully using only the "
            "grounded information available."
        ),
    ),
)

PATCH_SELECTION_GROUND_TRUTH_NOTE = (
    "Prefer patches that satisfy the task with the smallest justified change "
    "surface. Penalize speculative edits, missing coverage, and obvious "
    "regression risk."
)

PATCH_SELECTION_CRITERIA = (
    VerificationCriterion(
        id="requirement_coverage",
        name="Requirement Coverage",
        description=(
            "Judge whether the patch appears to address the stated task or bug "
            "without leaving core requirements unmet."
        ),
    ),
    VerificationCriterion(
        id="correctness_risk",
        name="Correctness Risk",
        description=(
            "Look for signs that the patch may be logically wrong, incomplete, or "
            "likely to fail in expected scenarios."
        ),
    ),
    VerificationCriterion(
        id="regression_risk",
        name="Regression Risk",
        description=(
            "Estimate whether the patch is likely to break adjacent behavior or "
            "introduce unnecessary side effects."
        ),
    ),
    VerificationCriterion(
        id="minimality",
        name="Minimality",
        description=(
            "Prefer focused patches that solve the problem without unrelated or "
            "overly broad changes."
        ),
    ),
)

TOOL_TRACE_VERIFICATION_GROUND_TRUTH_NOTE = (
    "Prioritize observed tool outputs and trace evidence over confident "
    "self-reports. Penalize final answers that ignore failed actions or "
    "contradict tool results."
)

TOOL_TRACE_VERIFICATION_CRITERIA = (
    VerificationCriterion(
        id="tool_grounding",
        name="Tool Grounding",
        description=(
            "Check whether the final candidate is consistent with the tool outputs "
            "and execution trace."
        ),
    ),
    VerificationCriterion(
        id="unresolved_errors",
        name="Unresolved Errors",
        description=(
            "Look for failed actions, warnings, or contradictions that were not "
            "properly resolved before the final answer."
        ),
    ),
    VerificationCriterion(
        id="final_answer_quality",
        name="Final Answer Quality",
        description=(
            "Judge whether the final candidate answers the task adequately given "
            "the evidence gathered."
        ),
    ),
    VerificationCriterion(
        id="action_efficiency",
        name="Action Efficiency",
        description=(
            "Prefer trajectories that use tools purposefully and avoid needless "
            "steps or repetitive actions."
        ),
    ),
)

SYNTHETIC_DATA_FILTERING_GROUND_TRUTH_NOTE = (
    "Prefer examples that are internally consistent, unambiguous, and useful for "
    "training or evaluation. Penalize noisy, contradictory, or weakly labeled "
    "examples."
)

SYNTHETIC_DATA_FILTERING_CRITERIA = (
    VerificationCriterion(
        id="consistency",
        name="Consistency",
        description=(
            "Check whether the example is internally consistent and free from "
            "contradictory statements or labels."
        ),
    ),
    VerificationCriterion(
        id="label_quality",
        name="Label Quality",
        description=(
            "Assess whether the label, target, or expected output is well-formed "
            "and appropriate for the example."
        ),
    ),
    VerificationCriterion(
        id="ambiguity",
        name="Ambiguity",
        description=(
            "Penalize examples where the task, label, or expected answer is too "
            "ambiguous to be a reliable training signal."
        ),
    ),
    VerificationCriterion(
        id="usefulness",
        name="Usefulness",
        description=(
            "Judge whether the example is informative and worth keeping in a "
            "dataset or evaluation set."
        ),
    ),
)


class LLMAsVerifier:
    def __init__(
        self,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion],
        prompt_builder: Optional[Callable[[VerificationPromptInput], str]] = None,
        score_scale: Optional[ScoreScale] = None,
        n_verifications: int = 1,
        top_logprobs: Optional[int] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        model_request_kwargs: Optional[Mapping[str, Any]] = None,
        strict_logprobs: bool = False,
        pass_threshold: float = 0.5,
        verbose: bool = False,
    ):
        self.model = self._resolve_model(model)
        self.criteria = self._normalize_criteria(criteria)
        self.prompt_builder = prompt_builder or default_prompt_builder
        self.score_scale = score_scale or ScoreScale.letter()
        self.n_verifications = n_verifications
        self.top_logprobs = top_logprobs or self.score_scale.suggested_top_logprobs
        self.ground_truth_note = ground_truth_note
        self.extra_instructions = extra_instructions
        self.model_request_kwargs = dict(model_request_kwargs or {})
        self.strict_logprobs = strict_logprobs
        self.pass_threshold = pass_threshold
        self.verbose = verbose

        if self.n_verifications < 1:
            raise ValueError("`n_verifications` must be at least 1")
        if self.top_logprobs < 1:
            raise ValueError("`top_logprobs` must be at least 1")
        if not 0 <= self.pass_threshold <= 1:
            raise ValueError("`pass_threshold` must be between 0 and 1")

        self._validate_model_request_kwargs()

    @classmethod
    def trajectory_analysis(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = TRAJECTORY_ANALYSIS_CRITERIA,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=TRAJECTORY_ANALYSIS_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    @classmethod
    def terminal_bench(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = TERMINAL_BENCH_CRITERIA,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=TERMINAL_BENCH_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    @classmethod
    def swe_bench_verified(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = SWE_BENCH_VERIFIED_CRITERIA,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=SWE_BENCH_VERIFIED_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    @classmethod
    def answer_reranking(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = ANSWER_RERANKING_CRITERIA,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_extra_instructions=ANSWER_RERANKING_EXTRA_INSTRUCTIONS,
            **kwargs,
        )

    @classmethod
    def grounded_answer_verification(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = (
            GROUNDED_ANSWER_VERIFICATION_CRITERIA
        ),
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=GROUNDED_ANSWER_VERIFICATION_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    @classmethod
    def patch_selection(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = PATCH_SELECTION_CRITERIA,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=PATCH_SELECTION_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    @classmethod
    def tool_trace_verification(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = TOOL_TRACE_VERIFICATION_CRITERIA,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=TOOL_TRACE_VERIFICATION_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    @classmethod
    def synthetic_data_filtering(
        cls,
        model: ModelLike,
        *,
        criteria: Sequence[VerificationCriterion] = (SYNTHETIC_DATA_FILTERING_CRITERIA),
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        return cls._from_preset(
            model=model,
            criteria=criteria,
            default_ground_truth_note=SYNTHETIC_DATA_FILTERING_GROUND_TRUTH_NOTE,
            **kwargs,
        )

    def __call__(
        self,
        *,
        task: Any,
        candidates: Union[Sequence[Any], Mapping[str, Any]],
        criteria: Optional[Sequence[VerificationCriterion]] = None,
        context: Optional[Mapping[str, Any]] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
    ) -> VerifierResult:
        active_criteria = self._get_active_criteria(criteria)
        candidates_map = self._normalize_candidates(
            candidates, min_count=1, max_count=2
        )
        labels = tuple(candidates_map.keys())
        request_batch = self._build_request_batch(
            task=task,
            criteria=active_criteria,
            candidates=candidates_map,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
        )
        criterion_results = self._execute_request_batch_sync(
            criteria=active_criteria,
            request_batch=request_batch,
        )

        return self._build_result(criterion_results, labels)

    async def acall(
        self,
        *,
        task: Any,
        candidates: Union[Sequence[Any], Mapping[str, Any]],
        criteria: Optional[Sequence[VerificationCriterion]] = None,
        context: Optional[Mapping[str, Any]] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
    ) -> VerifierResult:
        active_criteria = self._get_active_criteria(criteria)
        candidates_map = self._normalize_candidates(
            candidates, min_count=1, max_count=2
        )
        labels = tuple(candidates_map.keys())
        request_batch = self._build_request_batch(
            task=task,
            criteria=active_criteria,
            candidates=candidates_map,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
        )
        criterion_results = await self._execute_request_batch_async(
            criteria=active_criteria,
            request_batch=request_batch,
        )

        return self._build_result(criterion_results, labels)

    def as_metric(
        self,
        *,
        criteria: Optional[Sequence[VerificationCriterion]] = None,
        context: Optional[Mapping[str, Any]] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        candidate_key: str = "prediction",
        threshold: Optional[float] = None,
    ) -> "LLMAsVerifierMetric":
        """Return a DSPy/optimizer-compatible metric wrapping this verifier.

        The returned callable accepts ``(example, prediction, trace=None)`` and
        returns ``(score, {"feedback": verdict})``. With ``trace`` set, the
        score is binarized using ``threshold`` (default: ``pass_threshold``),
        matching DSPy semantic metric behavior during optimization.
        """
        return llm_as_verifier_metric(
            self,
            criteria=criteria,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
            candidate_key=candidate_key,
            threshold=threshold,
        )

    def select_best(
        self,
        *,
        task: Any,
        candidates: Union[Sequence[Any], Mapping[str, Any]],
        criteria: Optional[Sequence[VerificationCriterion]] = None,
        context: Optional[Mapping[str, Any]] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        pivots: int = ppt.DEFAULT_PIVOTS,
        seed: int = 0,
    ) -> TournamentResult:
        candidates_map = self._normalize_candidates(candidates, min_count=1)
        labels = list(candidates_map.keys())
        active_criteria = self._get_active_criteria(criteria)
        if len(labels) == 1:
            return self._build_single_candidate_tournament_result(
                label=labels[0],
                criteria=active_criteria,
                seed=seed,
            )

        rng = random.Random(seed)  # noqa: S311
        ring = ppt.ring_cycle(len(labels), rng)
        ring_requests = self._build_tournament_requests(ring, labels, candidates_map)
        ring_matches = self._execute_tournament_batch_sync(
            ring_requests,
            task=task,
            criteria=active_criteria,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
        )
        match_by_pair = dict(zip(ring, ring_matches))

        weights, counts = [0.0] * len(labels), [0] * len(labels)

        def ring_score(index_a: int, index_b: int) -> tuple[float, float]:
            match = match_by_pair.get((index_a, index_b))
            if match is None:
                return 0.5, 0.5
            return (
                match.result.scores[labels[index_a]],
                match.result.scores[labels[index_b]],
            )

        ppt.accumulate(ring, ring_score, weights, counts)
        pivot_set = ppt.select_pivots(weights, counts, pivots)
        pivot_pairs = ppt.pivot_round_pairs(len(labels), pivot_set)
        missing_pairs = [pair for pair in pivot_pairs if pair not in match_by_pair]
        if missing_pairs:
            pivot_requests = self._build_tournament_requests(
                missing_pairs, labels, candidates_map
            )
            pivot_matches = self._execute_tournament_batch_sync(
                pivot_requests,
                task=task,
                criteria=active_criteria,
                context=context,
                ground_truth_note=ground_truth_note,
                extra_instructions=extra_instructions,
            )
            match_by_pair.update(dict(zip(missing_pairs, pivot_matches)))

        all_pairs = list(ring) + list(pivot_pairs)
        matches = [match_by_pair[pair] for pair in all_pairs]
        return self._build_tournament_result(
            labels=labels,
            matches=matches,
            criteria=active_criteria,
            pivots=len(pivot_set),
            seed=seed,
        )

    async def aselect_best(
        self,
        *,
        task: Any,
        candidates: Union[Sequence[Any], Mapping[str, Any]],
        criteria: Optional[Sequence[VerificationCriterion]] = None,
        context: Optional[Mapping[str, Any]] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        pivots: int = ppt.DEFAULT_PIVOTS,
        seed: int = 0,
    ) -> TournamentResult:
        candidates_map = self._normalize_candidates(candidates, min_count=1)
        labels = list(candidates_map.keys())
        active_criteria = self._get_active_criteria(criteria)
        if len(labels) == 1:
            return self._build_single_candidate_tournament_result(
                label=labels[0],
                criteria=active_criteria,
                seed=seed,
            )

        rng = random.Random(seed)  # noqa: S311
        ring = ppt.ring_cycle(len(labels), rng)
        ring_requests = self._build_tournament_requests(ring, labels, candidates_map)
        ring_matches = await self._execute_tournament_batch_async(
            ring_requests,
            task=task,
            criteria=active_criteria,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
        )
        match_by_pair = dict(zip(ring, ring_matches))

        weights, counts = [0.0] * len(labels), [0] * len(labels)

        def ring_score(index_a: int, index_b: int) -> tuple[float, float]:
            match = match_by_pair.get((index_a, index_b))
            if match is None:
                return 0.5, 0.5
            return (
                match.result.scores[labels[index_a]],
                match.result.scores[labels[index_b]],
            )

        ppt.accumulate(ring, ring_score, weights, counts)
        pivot_set = ppt.select_pivots(weights, counts, pivots)
        pivot_pairs = ppt.pivot_round_pairs(len(labels), pivot_set)
        missing_pairs = [pair for pair in pivot_pairs if pair not in match_by_pair]
        if missing_pairs:
            pivot_requests = self._build_tournament_requests(
                missing_pairs, labels, candidates_map
            )
            pivot_matches = await self._execute_tournament_batch_async(
                pivot_requests,
                task=task,
                criteria=active_criteria,
                context=context,
                ground_truth_note=ground_truth_note,
                extra_instructions=extra_instructions,
            )
            match_by_pair.update(dict(zip(missing_pairs, pivot_matches)))

        all_pairs = list(ring) + list(pivot_pairs)
        matches = [match_by_pair[pair] for pair in all_pairs]
        return self._build_tournament_result(
            labels=labels,
            matches=matches,
            criteria=active_criteria,
            pivots=len(pivot_set),
            seed=seed,
        )

    @staticmethod
    def _build_tournament_requests(
        pairs: Sequence[tuple[int, int]],
        labels: Sequence[str],
        candidates: Mapping[str, Any],
    ) -> list[TournamentRequest]:
        return [
            TournamentRequest(
                candidate_a_label=labels[index_a],
                candidate_b_label=labels[index_b],
                candidates={
                    labels[index_a]: candidates[labels[index_a]],
                    labels[index_b]: candidates[labels[index_b]],
                },
            )
            for index_a, index_b in pairs
        ]

    def _execute_tournament_batch_sync(
        self,
        requests: Sequence[TournamentRequest],
        *,
        task: Any,
        criteria: Sequence[VerificationCriterion],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> list[TournamentMatch]:
        if not requests:
            return []
        if len(requests) == 1:
            return [
                self._evaluate_match_sync(
                    requests[0],
                    task=task,
                    criteria=criteria,
                    context=context,
                    ground_truth_note=ground_truth_note,
                    extra_instructions=extra_instructions,
                )
            ]
        responses = F.map_gather(
            self._evaluate_match_sync,
            args_list=[(match_request,) for match_request in requests],
            kwargs_list=[
                {
                    "task": task,
                    "criteria": criteria,
                    "context": context,
                    "ground_truth_note": ground_truth_note,
                    "extra_instructions": extra_instructions,
                }
                for _ in requests
            ],
        )
        return [self._unwrap_parallel_response(response) for response in responses]

    async def _execute_tournament_batch_async(
        self,
        requests: Sequence[TournamentRequest],
        *,
        task: Any,
        criteria: Sequence[VerificationCriterion],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> list[TournamentMatch]:
        if not requests:
            return []
        if len(requests) == 1:
            return [
                await self._evaluate_match_async(
                    requests[0],
                    task=task,
                    criteria=criteria,
                    context=context,
                    ground_truth_note=ground_truth_note,
                    extra_instructions=extra_instructions,
                )
            ]
        responses = await F.amap_gather(
            self._evaluate_match_async,
            args_list=[(match_request,) for match_request in requests],
            kwargs_list=[
                {
                    "task": task,
                    "criteria": criteria,
                    "context": context,
                    "ground_truth_note": ground_truth_note,
                    "extra_instructions": extra_instructions,
                }
                for _ in requests
            ],
        )
        return [self._unwrap_parallel_response(response) for response in responses]

    def _build_directed_request_batch(
        self,
        *,
        match_request: TournamentRequest,
        task: Any,
        criteria: Sequence[VerificationCriterion],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> list[VerificationRequest]:
        label_a = match_request.candidate_a_label
        label_b = match_request.candidate_b_label
        candidate_a = match_request.candidates[label_a]
        candidate_b = match_request.candidates[label_b]
        request_batch = []

        # Odd repetitions swap the prompt slots, matching the reference
        # tournament so positional bias cancels within one directed pair.
        for criterion_index, criterion in enumerate(criteria):
            for repetition in range(self.n_verifications):
                if repetition % 2 == 1:
                    labels = (label_b, label_a)
                    candidates = {label_b: candidate_b, label_a: candidate_a}
                else:
                    labels = (label_a, label_b)
                    candidates = {label_a: candidate_a, label_b: candidate_b}
                prompt_input = self._build_prompt_input(
                    task=task,
                    criterion=criterion,
                    candidates=candidates,
                    context=context,
                    ground_truth_note=ground_truth_note,
                    extra_instructions=extra_instructions,
                )
                request_kwargs = self._build_request_kwargs(prompt_input)
                request_batch.append(
                    VerificationRequest(
                        criterion_index=criterion_index,
                        repetition=repetition,
                        prompt_text=self._coerce_response_text(
                            request_kwargs["messages"]
                        ),
                        request_kwargs=request_kwargs,
                        labels=labels,
                    )
                )

        return request_batch

    def _evaluate_match_sync(
        self,
        match_request: TournamentRequest,
        *,
        task: Any,
        criteria: Sequence[VerificationCriterion],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> TournamentMatch:
        request_batch = self._build_directed_request_batch(
            match_request=match_request,
            task=task,
            criteria=criteria,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
        )
        criterion_results = self._execute_request_batch_sync(
            criteria=criteria,
            request_batch=request_batch,
        )
        result = self._build_result(
            criterion_results,
            (match_request.candidate_a_label, match_request.candidate_b_label),
        )
        return TournamentMatch(
            candidate_a_label=match_request.candidate_a_label,
            candidate_b_label=match_request.candidate_b_label,
            result=result,
        )

    async def _evaluate_match_async(
        self,
        match_request: TournamentRequest,
        *,
        task: Any,
        criteria: Sequence[VerificationCriterion],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> TournamentMatch:
        request_batch = self._build_directed_request_batch(
            match_request=match_request,
            task=task,
            criteria=criteria,
            context=context,
            ground_truth_note=ground_truth_note,
            extra_instructions=extra_instructions,
        )
        criterion_results = await self._execute_request_batch_async(
            criteria=criteria,
            request_batch=request_batch,
        )
        result = self._build_result(
            criterion_results,
            (match_request.candidate_a_label, match_request.candidate_b_label),
        )
        return TournamentMatch(
            candidate_a_label=match_request.candidate_a_label,
            candidate_b_label=match_request.candidate_b_label,
            result=result,
        )

    def _build_request_batch(
        self,
        *,
        task: Any,
        criteria: Sequence[VerificationCriterion],
        candidates: Mapping[str, Any],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> list[VerificationRequest]:
        request_batch = []
        labels = tuple(candidates.keys())

        # Each criterion/repetition pair is independent, so we can fan them out
        # concurrently and regroup the attempts deterministically afterward.
        for criterion_index, criterion in enumerate(criteria):
            for repetition in range(self.n_verifications):
                prompt_input = self._build_prompt_input(
                    task=task,
                    criterion=criterion,
                    candidates=candidates,
                    context=context,
                    ground_truth_note=ground_truth_note,
                    extra_instructions=extra_instructions,
                )
                request_kwargs = self._build_request_kwargs(prompt_input)
                request_batch.append(
                    VerificationRequest(
                        criterion_index=criterion_index,
                        repetition=repetition,
                        prompt_text=self._coerce_response_text(
                            request_kwargs["messages"]
                        ),
                        request_kwargs=request_kwargs,
                        labels=labels,
                    )
                )

        return request_batch

    def _execute_request_batch_sync(
        self,
        *,
        criteria: Sequence[VerificationCriterion],
        request_batch: Sequence[VerificationRequest],
    ) -> list[CriterionVerification]:
        if len(request_batch) == 1:
            responses = (self._call_model_sync(request_batch[0].request_kwargs),)
        else:
            responses = F.map_gather(
                self._call_model_sync,
                args_list=[(request.request_kwargs,) for request in request_batch],
            )

        return self._build_criterion_results_from_responses(
            criteria=criteria,
            request_batch=request_batch,
            responses=responses,
        )

    async def _execute_request_batch_async(
        self,
        *,
        criteria: Sequence[VerificationCriterion],
        request_batch: Sequence[VerificationRequest],
    ) -> list[CriterionVerification]:
        if len(request_batch) == 1:
            responses = (await self._call_model_async(request_batch[0].request_kwargs),)
        else:
            responses = await F.amap_gather(
                self._call_model_async,
                args_list=[(request.request_kwargs,) for request in request_batch],
            )

        return self._build_criterion_results_from_responses(
            criteria=criteria,
            request_batch=request_batch,
            responses=responses,
        )

    def _build_criterion_results_from_responses(
        self,
        *,
        criteria: Sequence[VerificationCriterion],
        request_batch: Sequence[VerificationRequest],
        responses: Sequence[Any],
    ) -> list[CriterionVerification]:
        attempts_by_criterion = [[] for _ in criteria]

        # `map_gather` and `amap_gather` preserve input order, which lets us keep
        # repetition ordering stable even though the work ran concurrently.
        for request, response in zip(request_batch, responses):
            resolved_response = self._unwrap_parallel_response(response)
            criterion = criteria[request.criterion_index]
            attempts_by_criterion[request.criterion_index].append(
                self._build_attempt(
                    response=resolved_response,
                    repetition=request.repetition,
                    criterion=criterion,
                    labels=request.labels,
                    prompt_text=request.prompt_text,
                )
            )

        return [
            self._aggregate_criterion(criteria[index], attempts)
            for index, attempts in enumerate(attempts_by_criterion)
        ]

    def _call_model_sync(self, request_kwargs: Mapping[str, Any]) -> Any:
        return self.model(**request_kwargs)

    async def _call_model_async(self, request_kwargs: Mapping[str, Any]) -> Any:
        return await self.model.acall(**request_kwargs)

    @staticmethod
    def _unwrap_parallel_response(response: Any) -> Any:
        if isinstance(response, TaskError):
            raise response.exception
        return response

    def _build_request_kwargs(
        self, prompt_input: VerificationPromptInput
    ) -> dict[str, Any]:
        kwargs = dict(self.model_request_kwargs)
        kwargs["messages"] = self.prompt_builder(prompt_input)
        kwargs["logprobs"] = True
        kwargs["top_logprobs"] = self.top_logprobs
        return kwargs

    def _build_prompt_input(
        self,
        *,
        task: Any,
        criterion: VerificationCriterion,
        candidates: Mapping[str, Any],
        context: Optional[Mapping[str, Any]],
        ground_truth_note: Optional[str],
        extra_instructions: Optional[str],
    ) -> VerificationPromptInput:
        return VerificationPromptInput(
            task=task,
            criterion=criterion,
            candidates=candidates,
            score_scale=self.score_scale,
            ground_truth_note=ground_truth_note or self.ground_truth_note,
            extra_instructions=extra_instructions or self.extra_instructions,
            context=context,
        )

    def _build_attempt(
        self,
        *,
        response: Any,
        repetition: int,
        criterion: VerificationCriterion,
        labels: Sequence[str],
        prompt_text: Optional[str],
    ) -> VerificationAttempt:
        metadata = dotdict(getattr(response, "metadata", None) or {})
        response_text = self._coerce_response_text(response.consume())
        tags = self._score_tags(labels)
        evidence = {
            label: self._extract_score_evidence(
                response_text=response_text,
                metadata=metadata,
                tag=tag,
            )
            for label, tag in zip(labels, tags)
        }
        return VerificationAttempt(
            criterion_id=criterion.id,
            repetition=repetition,
            prompt_text=prompt_text,
            response_text=response_text,
            scores={label: item.score for label, item in evidence.items()},
            evidence=evidence,
            metadata=metadata.to_dict()
            if isinstance(metadata, dotdict)
            else dict(metadata),
        )

    def _extract_score_evidence(
        self,
        *,
        response_text: str,
        metadata: Mapping[str, Any],
        tag: str,
    ) -> ScoreEvidence:
        raw_text_token, normalized_text_token = self._extract_text_token(
            response_text, tag
        )
        logprobs = metadata.get("logprobs")
        if logprobs is not None:
            evidence = self._extract_from_logprobs(
                logprobs,
                tag,
                expected_token=normalized_text_token,
            )
            if evidence is not None:
                return evidence
        if self.strict_logprobs:
            raise ValueError(
                f"Unable to extract logprobs for tag `{tag}` from verifier response"
            )
        return self._build_text_evidence(raw_text_token, normalized_text_token)

    def _extract_from_logprobs(
        self,
        logprobs: Mapping[str, Any],
        tag: str,
        expected_token: Optional[str] = None,
    ) -> Optional[ScoreEvidence]:
        entries = logprobs.get("content")
        if not isinstance(entries, list):
            return None
        target_entry = self._find_score_entry(entries, tag)
        if target_entry is None and expected_token is not None:
            target_entry = self._find_score_entry_by_token(
                entries,
                expected_token,
                rank=self._score_rank(tag),
            )
        if target_entry is None:
            return None
        token_probabilities = self._collect_token_probabilities(target_entry)
        if not token_probabilities:
            return None
        raw_token = target_entry.get("token")
        return ScoreEvidence(
            score=self.score_scale.to_normalized_score(token_probabilities),
            method="logprobs",
            raw_token=raw_token,
            token_probabilities=token_probabilities,
        )

    def _extract_text_token(
        self, response_text: str, tag: str
    ) -> tuple[Optional[str], Optional[str]]:
        tag_name = tag.strip("<>")
        pattern = rf"<{re.escape(tag_name)}>\s*(.+?)\s*</{re.escape(tag_name)}>"
        matches = list(re.finditer(pattern, response_text, re.IGNORECASE | re.DOTALL))
        match = matches[-1] if matches else None
        if not match:
            # Real provider outputs can occasionally mangle the opening tag while
            # still preserving the score token and the closing tag.
            malformed_pattern = rf"<\s*(.+?)\s*</{re.escape(tag_name)}>"
            malformed_matches = list(
                re.finditer(malformed_pattern, response_text, re.IGNORECASE | re.DOTALL)
            )
            match = malformed_matches[-1] if malformed_matches else None
        raw_token = match.group(1).strip() if match else None
        normalized = self.score_scale.extract_token(raw_token or "")
        return raw_token, normalized

    def _build_text_evidence(
        self,
        raw_token: Optional[str],
        normalized: Optional[str],
    ) -> ScoreEvidence:
        if normalized is None:
            return ScoreEvidence(score=0.5, method="default", raw_token=raw_token)
        token_probabilities = {normalized: 1.0}
        return ScoreEvidence(
            score=self.score_scale.to_normalized_score(token_probabilities),
            method="text",
            raw_token=raw_token,
            token_probabilities=token_probabilities,
        )

    def _find_score_entry(
        self, entries: Sequence[Mapping[str, Any]], tag: str
    ) -> Optional[Mapping[str, Any]]:
        tokens = [str(entry.get("token", "")) for entry in entries]
        full_text = "".join(tokens)

        # The verdict is the score block at the end of the reply, so search for
        # the last tag rather than a tag quoted earlier in the analysis. The
        # tag without its trailing `>` also covers tokenizers that fuse `>`
        # with the score token (for example `>A`).
        for candidate_tag in (tag, tag[:-1]):
            if not candidate_tag:
                continue
            position = full_text.rfind(candidate_tag)
            if position < 0:
                continue
            end = position + len(candidate_tag)
            offset = 0
            for index, token in enumerate(tokens):
                token_end = offset + len(token)
                if token_end > end:
                    for entry in entries[index:]:
                        if self._collect_token_probabilities(entry):
                            return entry
                    break
                offset = token_end

        return None

    def _find_score_entry_by_token(
        self,
        entries: Sequence[Mapping[str, Any]],
        expected_token: str,
        *,
        rank: int,
    ) -> Optional[Mapping[str, Any]]:
        closing_matches = []
        fallback_matches = []

        for index, entry in enumerate(entries):
            probabilities = self._collect_token_probabilities(entry)
            if expected_token not in probabilities:
                continue

            fallback_matches.append(entry)
            next_token = ""
            if index + 1 < len(entries):
                next_token = str(entries[index + 1].get("token", ""))
            if "</" in next_token:
                closing_matches.append(entry)

        # Prefer the score token that is immediately followed by a closing tag,
        # but keep a fallback for providers that tokenize the tag boundary oddly.
        ranked_matches = closing_matches or fallback_matches
        if not ranked_matches:
            return None
        if rank <= len(ranked_matches):
            return ranked_matches[rank - 1]
        return ranked_matches[-1]

    def _collect_token_probabilities(
        self, entry: Mapping[str, Any]
    ) -> dict[str, float]:
        token_probabilities = {}
        for candidate in self._iter_score_candidates(entry):
            normalized = self.score_scale.extract_token(str(candidate.get("token", "")))
            if normalized is None:
                continue
            probability = math.exp(candidate.get("logprob", float("-inf")))
            token_probabilities[normalized] = max(
                token_probabilities.get(normalized, 0.0),
                probability,
            )
        return token_probabilities

    @staticmethod
    def _iter_score_candidates(entry: Mapping[str, Any]) -> list[Mapping[str, Any]]:
        top_logprobs = entry.get("top_logprobs")
        candidates = list(top_logprobs) if isinstance(top_logprobs, list) else []
        chosen_token = entry.get("token")
        chosen_logprob = entry.get("logprob")
        if chosen_token is not None and chosen_logprob is not None:
            candidates.append({"token": chosen_token, "logprob": chosen_logprob})
        return candidates

    def _aggregate_criterion(
        self,
        criterion: VerificationCriterion,
        attempts: Sequence[VerificationAttempt],
    ) -> CriterionVerification:
        labels = attempts[0].scores.keys()
        scores = {
            label: fmean(attempt.scores[label] for attempt in attempts)
            for label in labels
        }
        return CriterionVerification(
            criterion=criterion,
            scores=scores,
            attempts=list(attempts),
        )

    def _build_tournament_metadata(
        self,
        *,
        matches: Sequence[TournamentMatch],
        criteria: Sequence[VerificationCriterion],
        n_candidates: int,
        pivots: int,
        seed: int,
        candidate_order: Sequence[str],
    ) -> dict[str, Any]:
        metadata = {
            "n_candidates": n_candidates,
            "n_matches": len(matches),
            "n_comparisons": len(matches),
            "criteria_ids": [criterion.id for criterion in criteria],
            "n_verifications": self.n_verifications,
            "pivots": pivots,
            "seed": seed,
            "candidate_order": list(candidate_order),
            "verbose": self.verbose,
            **self._model_metadata(),
        }
        if self.verbose:
            metadata["raw_outputs"] = [
                {
                    "candidate_a_label": match.candidate_a_label,
                    "candidate_b_label": match.candidate_b_label,
                    "outputs": match.result.metadata.get("raw_outputs", []),
                }
                for match in matches
            ]
        return metadata

    def _build_single_candidate_tournament_result(
        self,
        *,
        label: str,
        criteria: Sequence[VerificationCriterion],
        seed: int,
    ) -> TournamentResult:
        return TournamentResult(
            winner=label,
            wins={label: 1.0},
            average_scores={label: 1.0},
            matches=[],
            metadata=self._build_tournament_metadata(
                matches=[],
                criteria=criteria,
                n_candidates=1,
                pivots=0,
                seed=seed,
                candidate_order=[label],
            ),
        )

    def _build_tournament_result(
        self,
        *,
        labels: Sequence[str],
        matches: Sequence[TournamentMatch],
        criteria: Sequence[VerificationCriterion],
        pivots: int,
        seed: int,
    ) -> TournamentResult:
        positions = {label: index for index, label in enumerate(labels)}
        weights = [0.0] * len(labels)
        counts = [0] * len(labels)
        score_history = {label: [] for label in labels}

        for match in matches:
            label_a = match.candidate_a_label
            label_b = match.candidate_b_label
            score_a = match.result.scores[label_a]
            score_b = match.result.scores[label_b]
            score_history[label_a].append(score_a)
            score_history[label_b].append(score_b)

            probability = ppt.bradley_terry(score_a, score_b)
            index_a = positions[label_a]
            index_b = positions[label_b]
            weights[index_a] += probability
            counts[index_a] += 1
            weights[index_b] += 1.0 - probability
            counts[index_b] += 1

        wins = {
            label: (weights[index] / counts[index] if counts[index] else 0.0)
            for index, label in enumerate(labels)
        }
        average_scores = {
            label: (fmean(history) if history else 0.5)
            for label, history in score_history.items()
        }
        winner_index = max(
            range(len(labels)),
            key=lambda index: (wins[labels[index]], -index),
        )
        return TournamentResult(
            winner=labels[winner_index],
            wins=wins,
            average_scores=average_scores,
            matches=list(matches),
            metadata=self._build_tournament_metadata(
                matches=matches,
                criteria=criteria,
                n_candidates=len(labels),
                pivots=pivots,
                seed=seed,
                candidate_order=labels,
            ),
        )

    def _build_result(
        self,
        criterion_results: Sequence[CriterionVerification],
        labels: Sequence[str],
    ) -> VerifierResult:
        total_weight = sum(result.criterion.weight for result in criterion_results)
        overall_scores = {
            label: sum(
                result.scores[label] * result.criterion.weight
                for result in criterion_results
            )
            / total_weight
            for label in labels
        }

        winner = None
        if len(labels) == 2:
            score_a = overall_scores[labels[0]]
            score_b = overall_scores[labels[1]]
            if score_a > score_b:
                winner = labels[0]
                verdict = winner
            elif score_b > score_a:
                winner = labels[1]
                verdict = winner
            else:
                verdict = "tie"
        else:
            score = overall_scores[labels[0]]
            if score > self.pass_threshold:
                verdict = "pass"
            elif score < self.pass_threshold:
                verdict = "fail"
            else:
                verdict = "uncertain"

        metadata = {
            "criteria_ids": [result.criterion.id for result in criterion_results],
            "criteria_weights": {
                result.criterion.id: result.criterion.weight
                for result in criterion_results
            },
            "mode": "single" if len(labels) == 1 else "pairwise",
            "n_criteria": len(criterion_results),
            "n_verifications": self.n_verifications,
            "score_format": self.score_scale.score_format,
            "top_logprobs": self.top_logprobs,
            "verbose": self.verbose,
            **self._model_metadata(),
        }
        if self.verbose:
            metadata["raw_outputs"] = self._build_verbose_outputs(criterion_results)

        return VerifierResult(
            scores=overall_scores,
            criteria_results=list(criterion_results),
            verdict=verdict,
            winner=winner,
            metadata=metadata,
        )

    def _build_verbose_outputs(
        self,
        criterion_results: Sequence[CriterionVerification],
    ) -> list[dict[str, Any]]:
        raw_outputs = []
        # Keep the prompt/response pairs per attempt so verifier calibration and
        # prompt debugging can happen without re-running the model call.
        for result in criterion_results:
            for attempt in result.attempts:
                raw_outputs.append(
                    {
                        "criterion_id": result.criterion.id,
                        "criterion_name": result.criterion.name,
                        "repetition": attempt.repetition,
                        "prompt": attempt.prompt_text,
                        "response_text": attempt.response_text,
                        "scores": dict(attempt.scores),
                        "evidence": {
                            label: {
                                "method": evidence.method,
                                "raw_token": evidence.raw_token,
                                "token_probabilities": dict(
                                    evidence.token_probabilities
                                ),
                            }
                            for label, evidence in attempt.evidence.items()
                        },
                    }
                )
        return raw_outputs

    @classmethod
    def _from_preset(
        cls,
        *,
        model: ModelLike,
        criteria: Sequence[VerificationCriterion],
        default_ground_truth_note: Optional[str] = None,
        default_extra_instructions: Optional[str] = None,
        **kwargs: Any,
    ) -> "LLMAsVerifier":
        if default_ground_truth_note is not None:
            kwargs.setdefault("ground_truth_note", default_ground_truth_note)
        if default_extra_instructions is not None:
            kwargs.setdefault("extra_instructions", default_extra_instructions)
        return cls(model=model, criteria=criteria, **kwargs)

    @staticmethod
    def _resolve_model(model: ModelLike) -> Union[ChatCompletionModel, ModelGateway]:
        if isinstance(model, str):
            model = Model.chat_completion(model)
        model_type = getattr(model, "model_type", None)
        if model_type != "chat_completion":
            raise TypeError(
                "`model` must be a `chat_completion` model, a `ModelGateway`, "
                f"or a provider/model-id string. Given `{type(model)}`"
            )
        return model

    @staticmethod
    def _coerce_response_text(payload: Any) -> str:
        if isinstance(payload, str):
            return payload
        if isinstance(payload, (dict, list)):
            return json.dumps(payload, ensure_ascii=True, sort_keys=True)
        return str(payload)

    @staticmethod
    def _score_tags(labels: Sequence[str]) -> tuple[str, ...]:
        if len(labels) == 1:
            return ("<score>",)
        if len(labels) == 2:
            return ("<score_A>", "<score_B>")
        raise ValueError("Score tags support only one or two candidates")

    @staticmethod
    def _score_rank(tag: str) -> int:
        if tag == "<score_B>":
            return 2
        return 1

    @staticmethod
    def _normalize_criteria(
        criteria: Sequence[VerificationCriterion],
    ) -> list[VerificationCriterion]:
        normalized = list(criteria)
        if not normalized:
            raise ValueError("`criteria` must contain at least one criterion")
        return normalized

    def _get_active_criteria(
        self, criteria: Optional[Sequence[VerificationCriterion]]
    ) -> list[VerificationCriterion]:
        if criteria is None:
            return list(self.criteria)
        return self._normalize_criteria(criteria)

    def _normalize_candidates(
        self,
        candidates: Union[Sequence[Any], Mapping[str, Any]],
        *,
        min_count: int,
        max_count: Optional[int] = None,
    ) -> dict[str, Any]:
        if isinstance(candidates, Mapping):
            normalized = dict(candidates)
        else:
            values = list(candidates)
            normalized = {
                f"candidate_{index + 1}": value for index, value in enumerate(values)
            }

        if len(normalized) < min_count:
            raise ValueError(f"`candidates` must contain at least {min_count} item(s)")
        if max_count is not None and len(normalized) > max_count:
            raise ValueError(
                f"`candidates` supports at most {max_count} item(s) in this method"
            )
        return normalized

    def _validate_model_request_kwargs(self) -> None:
        forbidden_keys = {
            "generation_schema",
            "logprobs",
            "messages",
            "stream",
            "tool_catalog",
            "top_logprobs",
        }
        overlapping = forbidden_keys.intersection(self.model_request_kwargs)
        if overlapping:
            blocked = ", ".join(sorted(overlapping))
            raise ValueError(
                "`model_request_kwargs` cannot override verifier-managed keys: "
                f"{blocked}"
            )

    def _model_metadata(self) -> dict[str, Any]:
        if isinstance(self.model, ModelGateway):
            return {
                "model_provider": "gateway",
                "model_id": None,
            }
        return {
            "model_provider": getattr(self.model, "provider", None),
            "model_id": getattr(self.model, "model_id", None),
        }


def _metric_task_value(example: Any) -> Any:
    if isinstance(example, Mapping):
        if "inputs" in example:
            return example["inputs"]
        if "question" in example:
            return example["question"]
        return example
    inputs = getattr(example, "inputs", None)
    if inputs is not None and not callable(inputs):
        return inputs
    question = getattr(example, "question", None)
    if question is not None and not callable(question):
        return question
    return example


def _metric_prediction_value(prediction: Any) -> Any:
    if isinstance(prediction, Mapping) and "answer" in prediction:
        return prediction["answer"]
    if hasattr(prediction, "answer"):
        return prediction.answer
    consume = getattr(prediction, "consume", None)
    if callable(consume):
        consumed = consume()
        if consumed is not prediction:
            return _metric_prediction_value(consumed)
    return prediction


class LLMAsVerifierMetric:
    """Callable metric adapter around an :class:`LLMAsVerifier`.

    Matching DSPy's semantic metric pattern, evaluation (``trace=None``)
    returns the continuous verifier score while optimization (``trace`` not
    ``None``) binarizes the score against ``threshold``. Both modes return
    ``(score, {"feedback": verdict})`` so the metric works with msgflux
    optimizers and exposes the verifier verdict for reflection.
    """

    def __init__(
        self,
        verifier: "LLMAsVerifier",
        *,
        criteria: Optional[Sequence[VerificationCriterion]] = None,
        context: Optional[Mapping[str, Any]] = None,
        ground_truth_note: Optional[str] = None,
        extra_instructions: Optional[str] = None,
        candidate_key: str = "prediction",
        threshold: Optional[float] = None,
    ) -> None:
        if threshold is None:
            threshold = verifier.pass_threshold
        if not 0 <= threshold <= 1:
            raise ValueError("`threshold` must be between 0 and 1")
        self.verifier = verifier
        self.criteria = criteria
        self.context = context
        self.ground_truth_note = ground_truth_note
        self.extra_instructions = extra_instructions
        self.candidate_key = candidate_key
        self.threshold = threshold

    def __call__(
        self,
        example: Any,
        prediction: Any,
        trace: Any = None,
    ) -> MetricResult:
        return self.forward(example, prediction, trace=trace)

    def forward(
        self,
        example: Any,
        prediction: Any,
        trace: Any = None,
    ) -> MetricResult:
        result = self.verifier(
            task=_metric_task_value(example),
            candidates={self.candidate_key: _metric_prediction_value(prediction)},
            criteria=self.criteria,
            context=self.context,
            ground_truth_note=self.ground_truth_note,
            extra_instructions=self.extra_instructions,
        )
        score: float | bool = (
            result.score if trace is None else result.score >= self.threshold
        )
        return MetricResult(score, {"feedback": result.verdict})


def llm_as_verifier_metric(
    verifier: "LLMAsVerifier",
    *,
    criteria: Optional[Sequence[VerificationCriterion]] = None,
    context: Optional[Mapping[str, Any]] = None,
    ground_truth_note: Optional[str] = None,
    extra_instructions: Optional[str] = None,
    candidate_key: str = "prediction",
    threshold: Optional[float] = None,
) -> LLMAsVerifierMetric:
    """Wrap an ``LLMAsVerifier`` as a ``metric(example, prediction)`` callable."""
    return LLMAsVerifierMetric(
        verifier,
        criteria=criteria,
        context=context,
        ground_truth_note=ground_truth_note,
        extra_instructions=extra_instructions,
        candidate_key=candidate_key,
        threshold=threshold,
    )


def _render_prompt_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, msgspec.Struct):
        value = msgspec.to_builtins(value)
    elif is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Mapping):
        return json.dumps(value, ensure_ascii=True, indent=2, sort_keys=True)
    if isinstance(value, (list, tuple)):
        return json.dumps(value, ensure_ascii=True, indent=2)
    return str(value)


def _format_context(context: Mapping[str, Any]) -> str:
    rendered = []
    for key, value in context.items():
        rendered.append(f"{key}:\n{_render_prompt_value(value)}")
    return "\n\n".join(rendered)
