import itertools

import numpy as np
import pytest

import rba


def test_aurc_by_hand():
    # answer order: q0 (right), q1 (wrong), q2 (right) -> risks 0, 1/2, 1/3
    assert rba.aurc([3, 2, 1], [0, 1, 0]) == pytest.approx((0 + 1 / 2 + 1 / 3) / 3)


def test_risk_coverage_curve():
    cov, risk = rba.risk_coverage([0.1, 0.9, 0.5, 0.7], [1, 0, 0, 1])
    assert cov.tolist() == [0.25, 0.5, 0.75, 1.0]
    assert risk.tolist() == pytest.approx([0, 0.5, 1 / 3, 0.5])


def test_ties_follow_tiebreak():
    s, e = [1, 1], [1, 0]
    assert rba.aurc(s, e) == pytest.approx(1.0 * 0.5 + 0.5 * 0.5)  # input order: wrong one first
    assert rba.aurc(s, e, tiebreak=[2, 1]) == pytest.approx(0.25)    # tiebreak puts the right one first


def test_oracle_and_excess():
    e = np.array([1, 0, 1, 0, 0])
    assert rba.excess_aurc(-e, e) == 0
    assert rba.excess_aurc(e, e) > 0


def test_selective_risk():
    assert rba.selective_risk([4, 3, 2, 1], [0, 0, 1, 1], 0.5) == 0
    assert rba.selective_risk([4, 3, 2, 1], [0, 0, 1, 1], 1.0) == 0.5


def test_auroc_matches_pairwise_count():
    rng = np.random.default_rng(1)
    pos, neg = rng.integers(0, 5, 40), rng.integers(0, 5, 30)  # many ties
    pairs = [(p > n) + 0.5 * (p == n) for p, n in itertools.product(pos, neg)]
    assert rba.auroc(pos, neg) == pytest.approx(np.mean(pairs))


def test_input_validation():
    with pytest.raises(ValueError):
        rba.aurc([1, 2], [0])
    with pytest.raises(ValueError):
        rba.aurc([1, float("nan")], [0, 1])


def test_holm():
    adj = rba.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


@pytest.mark.parametrize("diff,ci,p,expected", [
    (-0.05, [-0.08, -0.02], 0.01, "WIN"),
    (-0.01, [-0.03, 0.00], 0.01, "INCONCLUSIVE"),  # significant but smaller than the minimum effect
    (0.08, [0.03, 0.13], 0.01, "LOSE"),
    (0.002, [-0.005, 0.012], 0.9, "NO_DIFFERENCE"),
    (-0.06, [-0.12, 0.00], 0.2, "INCONCLUSIVE"),
])
def test_decision_rule(diff, ci, p, expected):
    assert rba.decide(diff, ci, p) == expected


def test_policies():
    assert rba.product([1, 0.5], [0.8, -0.2]).tolist() == pytest.approx([0.8, 0.0])
    c = rba.cascade([0.6, 0.4], [0.0, 1.0], 0.5)
    assert c[0] > c[1]  # passing the dense floor beats a perfect speaker score
    tau = rba.leave_one_unit_out_floor([0.1, 0.2, 0.9, 0.8], [0, 0, 1, 1], [1, 1, 1, 1], q=0.5)
    assert tau.tolist() == pytest.approx([0.85, 0.85, 0.15, 0.15])
    s, e = rba.reader_abstention([True, False], [np.nan, -0.1], [-0.5, -0.2], [np.nan, 0], [1, 1])
    assert s.tolist() == pytest.approx([-100.5, -0.1]) and e.tolist() == [1, 0]


def test_bootstrap_is_paired_and_seeded():
    rng = np.random.default_rng(0)
    e = rng.integers(0, 2, 60)
    P = {"a": (rng.normal(size=60), e), "b": (rng.normal(size=60), e)}
    cl = np.repeat(np.arange(12), 5).tolist()
    b1 = rba.bootstrap_aurc(P, cl, B=50, seed=3)
    b2 = rba.bootstrap_aurc(P, cl, B=50, seed=3)
    assert all(np.array_equal(b1[k], b2[k]) for k in P)
    same = rba.bootstrap_aurc({"a": P["a"], "a2": P["a"]}, cl, B=50, seed=3)
    assert np.array_equal(same["a"], same["a2"])  # same resample for every policy
