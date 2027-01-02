# Evaluation Metrics

`msgflux.evaluate.metrics` contains deterministic answer metrics with a
DSPy-compatible callable interface, plus the [LLM-as-a-Verifier](verifiers.md)
metric.

Metric callables receive `(example, prediction)` and return a numeric score
(`bool` or `float`). The answer metrics also accept the DSPy `trace=None`
argument for compatibility with metric call sites that pass it. Examples and
predictions can use either msgflux objects (`Example(inputs, labels)`, raw
prediction values) or DSPy-style objects and mappings exposing `answer` and
`context`.

## Exact Match

Use `answer_exact_match` to compare a prediction against a string answer or a
list of acceptable answers.

```python
from msgflux import Example
from msgflux.evaluate.metrics import answer_exact_match

example = Example("What is the capital of France?", ["Paris", "City of Light"])

print(answer_exact_match(example, "The capital is Paris."))
print(answer_exact_match(example, {"answer": "Lyon"}))
```

The first call prints `False` because exact match compares the full normalized
prediction against each reference; the second call prints `False` for the wrong
city. Use `frac` to switch from exact match to a token-F1 threshold:

```python
from types import SimpleNamespace

from msgflux.evaluate.metrics import answer_exact_match

example = SimpleNamespace(answer="Eiffel Tower")
prediction = SimpleNamespace(answer="The Eiffel Tower is in Paris")

print(answer_exact_match(example, prediction))            # False (EM)
print(answer_exact_match(example, prediction, frac=0.5))  # True (F1 >= 0.5)
```

Text is normalized with Unicode NFD, lowercasing, punctuation removal,
English article removal (`a`, `an`, `the`), and whitespace collapse.

## Passage Match

Use `answer_passage_match` when the prediction carries retrieved passages in a
`context` field. A match is true when any passage contains any reference answer
after normalization and DPR-style tokenization.

```python
from msgflux import Example
from msgflux.evaluate.metrics import answer_passage_match

example = Example("Where is the Eiffel Tower?", "Eiffel Tower")
prediction = {
    "context": [
        "The Louvre is in Paris.",
        "The Eiffel Tower is in Paris.",
    ]
}

print(answer_passage_match(example, prediction))  # True
```

Passages may be supplied as a list of strings or a single string; predictions
may be mappings or objects with a `context` attribute.

## Low-Level Helpers

The individual scoring helpers are exported for custom metrics and tests:

```python
from msgflux.evaluate.metrics import (
    EM,
    F1,
    HotPotF1,
    em_score,
    f1_score,
    hotpot_f1_score,
    normalize_text,
    precision_score,
)

print(normalize_text("The,  Eiffel  Tower!"))  # "eiffel tower"
print(EM("The Eiffel Tower", ["Eiffel Tower", "Louvre"]))  # True
print(round(F1("Eiffel Tower is in Paris", ["Paris"]), 2))  # 0.33
print(HotPotF1("yes", ["no"]))  # 0.0
print(precision_score("eiffel tower in paris", "eiffel tower"))  # 0.5
```

`EM`, `F1`, and `HotPotF1` take a raw prediction string and a list of reference
answers. `HotPotF1` returns `0` when either side is one of `yes`, `no`, or
`noanswer` and they differ. `em_score`, `f1_score`, `hotpot_f1_score`, and
`precision_score` compare against one reference string.

## Semantic LLM Judges

For long-form answers, DSPy-style LLM judges are available as `nn.Module`
metric classes. They return a `MetricResult` tuple `(score, feedback)`, expose
`.score` and `.feedback`, and follow the DSPy `trace` convention: with
`trace=None` they return the continuous score; with a non-`None` `trace` they
return `score >= threshold` for optimization.

### `SemanticF1`

`SemanticF1` asks the model for precision and recall against the reference
response and computes their F1. Use `decompositional=True` to enumerate key
ideas before scoring.

```python
import msgflux as mf
from msgflux import Example
from msgflux.evaluate.metrics import SemanticF1

model = mf.Model.chat_completion("openai/gpt-4.1-mini")
metric = SemanticF1(model=model, threshold=0.66)

example = Example("What is the capital of France?", "Paris")
prediction = {"response": "The capital of France is Paris."}
score, feedback = metric(example, prediction)

print(score)     # F1 of model-estimated precision and recall
print(feedback)  # {"precision": ..., "recall": ...}
```

The judge reads the question from `example.question` / `example.inputs`, the
ground truth from `example.response` / `example.labels`, and the candidate from
`prediction.response` / `prediction.answer` / the prediction value.

### `CompleteAndGrounded`

`CompleteAndGrounded` runs two model judges: one for answer completeness
against the reference and one for groundedness against the retrieved context.
It returns the F1 of those two scores.

```python
from msgflux import Example
from msgflux.evaluate.metrics import CompleteAndGrounded

metric = CompleteAndGrounded(model=model, threshold=0.66)
example = Example("What is the capital of France?", "Paris")
prediction = {
    "response": "The capital of France is Paris.",
    "context": "France is a country in Europe whose capital is Paris.",
}

score, feedback = metric(example, prediction)
print(score)
print(feedback)  # {"completeness": ..., "groundedness": ...}
```

Both classes are `nn.Module` subclasses, so they can be nested, inspected, and
used as metric callables by future optimizer integrations.

## LLM-as-a-Verifier as a Metric

`LLMAsVerifier` has its own verification API (`verifier(task=..., candidates=...)`),
separate from the deterministic metric functions. Wrap it as a metric with
`verifier.as_metric(...)` or the `llm_as_verifier_metric(verifier, ...)`
factory:

```python
import msgflux as mf
from msgflux import Example
from msgflux.evaluate.metrics import LLMAsVerifier, VerificationCriterion

criterion = VerificationCriterion(
    id="correctness",
    name="Correctness",
    description="Assess whether the answer is correct.",
)
verifier = LLMAsVerifier(
    model=mf.Model.chat_completion("openai/gpt-4.1-mini"),
    criteria=[criterion],
)
metric = verifier.as_metric(threshold=0.7)

example = Example("What is 2 + 2?", "4")
score, feedback = metric(example, "The answer is 4.")
print(score, feedback)  # continuous score and {"feedback": "pass"}

gated, feedback = metric(example, "The answer is 4.", trace=object())
print(gated, feedback)  # bool score >= threshold during optimization
```

Following the DSPy semantic metric pattern (`SemanticF1` /
`CompleteAndGrounded`), `trace=None` returns the continuous verifier score,
while a non-`None` `trace` binarizes the score with `threshold` (default:
`verifier.pass_threshold`) for optimization. Both modes return
`(score, {"feedback": verdict})`. The task is read from `example.inputs` or
`example.question`, and the prediction from `prediction.answer`, a mapping with
`"answer"`, or the prediction value itself.

## Optimizer Metric Interface

Because each metric accepts `(example, prediction)`, deterministic metrics and
verifier metric adapters can be passed directly to optimizer/evaluation APIs:

```python
from msgflux import Example
from msgflux.evaluate.metrics import answer_exact_match

examples = [
    Example("What is 2 + 2?", "4"),
    Example("What is the capital of France?", "Paris"),
]

for example in examples:
    score = answer_exact_match(example, "Paris")
    print(example.inputs, score)
```

Metrics may be composed into named metric mappings by optimizer integrations;
each metric receives the same prediction and returns its own score. Verifier
adapters optionally return a feedback dictionary for reflection models.
