"""Result helpers shared by evaluation metrics."""

from __future__ import annotations

from typing import Any


class MetricResult(tuple):
    """A ``(score, feedback)`` tuple with named attribute access.

    The tuple shape works with msgflux optimizer metrics, while ``.score`` and
    ``.feedback`` provide DSPy-style prediction access.
    """

    __slots__ = ()

    def __new__(
        cls,
        score: Any,
        feedback: dict[str, Any] | None = None,
    ) -> MetricResult:
        return super().__new__(cls, (score, feedback if feedback is not None else {}))

    @property
    def score(self) -> Any:
        return self[0]

    @property
    def feedback(self) -> dict[str, Any]:
        return self[1]

    def __repr__(self) -> str:
        return f"MetricResult(score={self.score!r}, feedback={self.feedback!r})"


__all__ = ["MetricResult"]
