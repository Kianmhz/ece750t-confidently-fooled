"""The weighted matched comparison in scripts/fixes_controls.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import fixes_controls as C  # noqa: E402
import fixes_jev as F  # noqa: E402


def test_unit_weights_match_the_unweighted_routine():
    rng = np.random.default_rng(0)
    score = rng.integers(50, 100, 500) / 100  # rounded scores, so whole score levels matter
    wrong = (rng.random(500) > score).astype(float)
    ok = rng.random(500) > 0.05
    for target in (0.02, 0.05, 0.2):
        assert C.min_escalation_w(score, wrong, ok, np.ones(500), target) == F.min_escalation(score, wrong, ok, target)


def test_weights_count_as_repeated_pairs():
    score = np.array([0.9, 0.8, 0.7, 0.6])
    wrong = np.array([0.0, 1.0, 0.0, 0.0])
    ok = np.ones(4, bool)
    weight = np.array([3.0, 1.0, 1.0, 1.0])
    # Accept the top two levels: weighted error 1/4. The same pairs written out: 0.9 three times.
    rep_score, rep_wrong = np.array([0.9, 0.9, 0.9, 0.8, 0.7, 0.6]), np.array([0, 0, 0, 1, 0, 0.0])
    for target in (0.1, 0.25, 0.3):
        assert np.isclose(C.min_escalation_w(score, wrong, ok, weight, target),
                          F.min_escalation(rep_score, rep_wrong, np.ones(6, bool), target))


def test_nothing_accepted_when_no_level_meets_the_target():
    score, wrong = np.array([0.9, 0.8]), np.array([1.0, 1.0])
    assert C.min_escalation_w(score, wrong, np.ones(2, bool), np.ones(2), 0.05) == 1.0
