import math
import random

import pytest

from msgflux.evaluate.metrics import pivot_tournament as ppt


def test_ring_cycle_visits_each_candidate_in_both_slots():
    rng = random.Random(0)  # noqa: S311
    ring = ppt.ring_cycle(5, rng)

    assert len(ring) == 5
    assert sorted(a for a, _ in ring) == list(range(5))
    assert sorted(b for _, b in ring) == list(range(5))
    assert ring == ppt.ring_cycle(5, random.Random(0))  # noqa: S311


def test_ring_cycle_handles_small_sizes():
    assert ppt.ring_cycle(0, random.Random(0)) == []  # noqa: S311
    assert ppt.ring_cycle(1, random.Random(0)) == []  # noqa: S311


@pytest.mark.parametrize(("ra", "rb"), [(0.0, 0.0), (1.0, 0.0), (0.25, 0.75)])
def test_bradley_terry_returns_sigmoid_of_reward_gap(ra, rb):
    assert ppt.bradley_terry(ra, rb) == pytest.approx(
        1.0 / (1.0 + math.exp(-(ra - rb)))
    )


def test_select_pivots_uses_mean_preference_and_clamps_k():
    w = [0.5, 1.5, 0.0]
    c = [1, 2, 1]

    assert ppt.select_pivots(w, c, 2) == [1, 0]
    assert ppt.select_pivots(w, c, 99) == [1, 0, 2]


def test_pivot_round_pairs_match_reference_count_and_orientation():
    pivots = [1, 3]
    pairs = ppt.pivot_round_pairs(5, pivots)

    assert pairs == [(0, 1), (0, 3), (2, 1), (2, 3), (4, 1), (4, 3), (1, 3)]
    assert len(pairs) == 7  # k * (n - k) + C(k, 2)


def test_select_best_runs_full_pivot_tournament():
    ring = [(0, 1), (1, 2), (2, 3), (3, 0)]
    rewards = {
        (0, 1): (0.9, 0.1),
        (1, 2): (0.7, 0.2),
        (2, 3): (0.6, 0.3),
        (3, 0): (0.1, 0.9),
        (0, 2): (0.95, 0.05),
        (0, 3): (0.95, 0.05),
        (1, 3): (0.8, 0.2),
    }

    def score(a, b):
        return rewards.get((a, b), (0.5, 0.5))

    best, comparisons = ppt.select_best(4, ring, 2, score)

    assert best == 0
    assert comparisons == 4 + 2 * (4 - 2) + 1
