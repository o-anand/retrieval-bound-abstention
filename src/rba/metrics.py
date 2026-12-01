"""Selective-prediction metrics: risk-coverage curves, AURC and AUROC.

Convention used throughout: a policy gives every question a confidence score (higher = answer first). Answering in
order of decreasing score, the selective risk at coverage k/n is the share of wrong answers among the k answered
questions, and AURC is the mean of that risk over k = 1..n (lower is better). An answered trap counts as wrong.

These functions are numerically identical to the frozen analysis code of the paper (score_e03.py, score_e01.py);
tests/test_frozen_equivalence.py checks that.
"""
from __future__ import annotations

import numpy as np

__all__ = ["answer_order", "risk_coverage", "aurc", "excess_aurc", "selective_risk", "auroc"]


def _arrays(scores, errors, tiebreak):
    s = np.asarray(scores, dtype=float)
    e = np.asarray(errors, dtype=float)
    if s.shape != e.shape or s.ndim != 1:
        raise ValueError(f"scores and errors must be 1-D arrays of the same length, got {s.shape} and {e.shape}")
    if np.isnan(s).any() or np.isnan(e).any():
        raise ValueError("scores and errors must not contain NaN")
    tb = np.arange(len(s)) if tiebreak is None else np.asarray(tiebreak)
    if tb.shape != s.shape:
        raise ValueError("tiebreak must have the same length as scores")
    return s, e, tb


def answer_order(scores, tiebreak=None) -> np.ndarray:
    """Indices in answer order: highest score first; ties broken by ascending `tiebreak` (default: input order).

    The paper breaks ties with a fixed hash of the question id, shared by every policy, so that no policy gains from
    the input order. Pass such a key as `tiebreak` when your scores have ties (e.g. a binary speaker check).
    """
    s = np.asarray(scores, dtype=float)
    tb = np.arange(len(s)) if tiebreak is None else np.asarray(tiebreak)
    return np.lexsort((tb, -s))


def _ordered_errors(scores, errors, tiebreak):
    s, e, tb = _arrays(scores, errors, tiebreak)
    return e[np.lexsort((tb, -s))]


def _aurc_ordered(e: np.ndarray) -> float:
    if len(e) == 0:
        return float("nan")
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def risk_coverage(scores, errors, tiebreak=None) -> tuple[np.ndarray, np.ndarray]:
    """Coverage k/n and selective risk (errors among the k most confident / k), for k = 1..n."""
    e = _ordered_errors(scores, errors, tiebreak)
    k = np.arange(1, len(e) + 1)
    return k / len(e), np.cumsum(e) / k


def aurc(scores, errors, tiebreak=None) -> float:
    """Area under the risk-coverage curve: mean selective risk over k = 1..n. Lower is better."""
    return _aurc_ordered(_ordered_errors(scores, errors, tiebreak))


def excess_aurc(scores, errors, tiebreak=None) -> float:
    """AURC minus the AURC of the oracle ordering (all correct answers first). 0 is a perfect ordering."""
    e = np.asarray(errors, dtype=float)
    return aurc(scores, errors, tiebreak) - aurc(-e, e, tiebreak)


def selective_risk(scores, errors, coverage: float, tiebreak=None) -> float:
    """Selective risk when answering the ceil(coverage * n) most confident questions."""
    if not 0 < coverage <= 1:
        raise ValueError("coverage must be in (0, 1]")
    e = _ordered_errors(scores, errors, tiebreak)
    k = int(np.ceil(coverage * len(e)))
    return float(e[:k].mean())


def auroc(pos, neg) -> float:
    """AUROC of separating `pos` (e.g. answerable questions) from `neg` (e.g. traps); ties count one half.

    Computed as the Mann-Whitney U statistic with mid-ranks. In the paper the answerable questions are the positive
    class, so AUROC > .5 means the score is higher on answerable questions than on traps.
    """
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    mid = np.cumsum(cnt) - (cnt - 1) / 2.0
    rp = mid[inv][: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
