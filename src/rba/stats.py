"""Paired cluster bootstrap, Holm correction and the paper's pre-registered decision rule.

Questions from the same conversation (or source haystack) are not independent, so the bootstrap resamples whole
clusters, and every policy is scored on the same resample (paired). This is the procedure of the frozen E03 analysis
(aurc_e03.py); with the same inputs and seed it gives the same numbers.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

from .metrics import aurc

__all__ = ["bootstrap_aurc", "compare", "holm", "decide", "evaluate", "MDE"]

MDE = 0.02  # pre-registered minimum effect on AURC


def _cluster_index(clusters):
    keys = sorted(set(clusters))
    idx = {k: [] for k in keys}
    for i, c in enumerate(clusters):
        idx[c].append(i)
    return keys, {k: np.array(v, dtype=int) for k, v in idx.items()}


def bootstrap_aurc(policies: Mapping[str, tuple], clusters: Sequence, B: int = 2000, seed=0, tiebreak=None):
    """AURC of every policy on B paired cluster-bootstrap resamples.

    policies  {name: (scores, errors)}; all arrays share one question order
    clusters  cluster label per question
    seed      int or numpy Generator. The frozen analysis uses np.random.default_rng(0).
    Returns {name: array of B AURC values}.
    """
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    n = len(clusters)
    tb = np.arange(n) if tiebreak is None else np.asarray(tiebreak)
    P = {k: (np.asarray(s, float), np.asarray(e, float)) for k, (s, e) in policies.items()}
    for k, (s, e) in P.items():
        if len(s) != n or len(e) != n:
            raise ValueError(f"policy {k!r}: expected {n} scores and errors")
    keys, idx = _cluster_index(clusters)
    out = {k: np.empty(B) for k in P}
    for t in range(B):
        pick = rng.integers(0, len(keys), len(keys))
        sel = np.concatenate([idx[keys[j]] for j in pick])
        for k, (s, e) in P.items():
            out[k][t] = aurc(s[sel], e[sel], tb[sel])
    return out


def compare(boot: Mapping[str, np.ndarray], point: Mapping[str, float], candidate: str, baseline: str) -> dict:
    """Paired difference AURC(candidate) - AURC(baseline): point value, 95% percentile CI, two-sided bootstrap p."""
    d = np.asarray(boot[candidate]) - np.asarray(boot[baseline])
    p = float(min(1.0, 2 * min(np.mean(d >= 0), np.mean(d <= 0))))
    return {"diff": point[candidate] - point[baseline], "ci": [float(x) for x in np.nanpercentile(d, [2.5, 97.5])], "p": p}


def holm(pvalues: Mapping[str, float]) -> dict:
    """Holm step-down adjusted p-values."""
    names = sorted(pvalues, key=pvalues.get)
    adj, run = {}, 0.0
    for i, n in enumerate(names):
        run = max(run, min(1.0, pvalues[n] * (len(names) - i)))
        adj[n] = run
    return adj


def decide(diff: float, ci: Sequence[float], p_adj: float, mde: float = MDE, alpha: float = 0.05) -> str:
    """The pre-registered rule for AURC(candidate) - AURC(baseline) (negative = candidate better).

    WIN            adjusted p < alpha and diff <= -mde
    LOSE           adjusted p < alpha and diff > 0
    NO_DIFFERENCE  the 95% CI lies inside (-mde, +mde)
    INCONCLUSIVE   otherwise
    """
    if p_adj < alpha and diff <= -mde:
        return "WIN"
    if p_adj < alpha and diff > 0:
        return "LOSE"
    if -mde < ci[0] and ci[1] < mde:
        return "NO_DIFFERENCE"
    return "INCONCLUSIVE"


def evaluate(policies: Mapping[str, tuple], clusters: Sequence, candidate: str, baselines: Sequence[str] | None = None,
             B: int = 2000, seed=0, tiebreak=None, mde: float = MDE) -> dict:
    """Full comparison: point AURC and 95% CI per policy, and the candidate against each baseline under Holm.

    Returns {"aurc": {...}, "ci": {...}, "vs": {baseline: {diff, ci, p, p_holm, verdict}}}.
    """
    baselines = [b for b in (baselines or policies) if b != candidate]
    point = {k: aurc(s, e, tiebreak) for k, (s, e) in policies.items()}
    boot = bootstrap_aurc(policies, clusters, B=B, seed=seed, tiebreak=tiebreak)
    ci = {k: [float(x) for x in np.nanpercentile(v, [2.5, 97.5])] for k, v in boot.items()}
    vs = {b: compare(boot, point, candidate, b) for b in baselines}
    adj = holm({b: r["p"] for b, r in vs.items()})
    for b, r in vs.items():
        r["p_holm"] = adj[b]
        r["verdict"] = decide(r["diff"], r["ci"], adj[b], mde)
    return {"n": len(clusters), "clusters": len(set(clusters)), "B": B, "aurc": point, "ci": ci, "vs": vs}
