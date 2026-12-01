"""E01 arm scorer. Prints ONE JSON line. CPU, numpy only.

  python -I harness/score_e01.py --arm {dense|speaker|product|floor|rmp|dense_aa|shuffle|oracle} --seed K

seed -> unit: 0-9 R1 LoCoMo conversation; 10-19 R2 LongMemEval group; 20-29 R2 BEAM group (100K+500K);
30-39 R3 LongMemEval group; 100-109 holdout R2 BEAM-1M group (harness/cache_holdout.json).
Control seeds 1000+j / 2000+j -> unit CTRL_UNITS[j % 4] (one unit per regime-dataset); shuffle pools its regime-dataset.
Score per arm (answerable = positive class; higher = more likely answerable):
  dense   = raw top-1 cosine          speaker = v1 speaker rule (question-only)      product = speaker * max(dense, 0)
  floor   = 10 * [dense >= tau] + speaker + 0.01 * dense, tau = 10th pct of answerable dense in the OTHER units of the
            same regime and dataset (leave-one-unit-out; no test fit)
  rmp     = dense - mean foreign top-1 (ALIEN arm)
  lex     = speaker first, dense breaks ties     rankmean = mean percentile rank of speaker and dense   (secondary)
  qonly   = SHAM: minus mean IDF of the question words (question text only)
  dense_aa = dense on unit 0 for every replicate (determinism check; the split-half A/A lives in dominance.py)
  shuffle = product with trap labels permuted inside the unit (negative control, expect ~.5)
  oracle  = 1 - trap (positive control, expect 1.0)
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
UNITS = list(range(0, 40))
CTRL_UNITS = [0, 10, 20, 30]


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg])
    # mid-ranks for ties (Mann-Whitney U), vectorised
    u, inv, cnt = np.unique(allv, return_inverse=True, return_counts=True)
    upper = np.cumsum(cnt)
    mid = upper - (cnt - 1) / 2.0
    ranks = mid[inv]
    rp = ranks[: len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def regime_of(unit):
    if unit < 10:
        return "R1", "locomo"
    if unit < 20:
        return "R2", "lme"
    if unit < 30:
        return "R2", "beam"
    if unit < 40:
        return "R3", "lme"
    return "R2", "beam"


def load(holdout):
    return json.load(open(os.path.join(HERE, "cache_holdout.json" if holdout else "cache.json"), encoding="utf-8"))["items"]


# design review_log 2026-11-30: R3 primary = same-haystack nm-entity + nm-time traps only.
# nm-detail (audit: 2/11 valid) and the I9 syn traps (cross-haystack swaps, not near-miss) are reported as strata.
def excluded(it, reg):
    return reg == "R3" and (it["kind"] == "nm-detail" or it["kind"].startswith("syn"))


def in_regime(it, reg, ds):
    return it["ds"] == ds and reg in it["regimes"] and not excluded(it, reg)


def members(items, reg, ds):
    return [it for it in items if in_regime(it, reg, ds)]


def floor_scores(M, reg, unit):
    other = np.array([it["dense"] for it in M if it["regimes"][reg]["unit"] != unit and not it["trap"]])
    tau = float(np.quantile(other, 0.10)) if len(other) else -1.0
    return tau


def pct_rank(v):
    """Mid-rank percentile in (0, 1] over one regime-dataset (label-free)."""
    v = np.asarray(v, float)
    u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    mid = np.cumsum(cnt) - (cnt - 1) / 2.0
    return mid[inv] / len(v)


def arm_scores(M, arm, tau_of):
    """Scores for every member of one regime-dataset. tau_of: unit -> floor cutoff (floor arm only)."""
    if arm == "rankmean":  # secondary combination (review-1 M7): mean percentile rank of speaker and dense
        return (pct_rank([it["spk"] for it in M]) + pct_rank([it["dense"] for it in M])) / 2.0
    return np.array([score(it, arm, tau_of(it) if arm == "floor" else None) for it in M])


def score(it, arm, tau=None):
    if arm in ("dense", "dense_aa"):
        return it["dense"]
    if arm == "speaker":
        return it["spk"]
    if arm in ("product", "shuffle"):
        return it["spk"] * max(it["dense"], 0.0)
    if arm == "floor":
        return 10.0 * (it["dense"] >= tau) + it["spk"] + 0.01 * it["dense"]
    if arm == "rmp":
        return it["rmp"]
    if arm == "lex":  # secondary (review-1 M7): speaker first, dense breaks ties (dense in [-1, 1])
        return 1000.0 * it["spk"] + it["dense"]
    if arm == "qonly":  # sham (review-1 M4): question text only, minus mean IDF
        return it["qonly"]
    if arm == "oracle":
        return 1.0 - it["trap"]
    raise SystemExit(f"unknown arm {arm}")


def unit_auroc(items, arm, unit, rng=None):
    reg, ds = regime_of(unit)
    M = members(items, reg, ds)
    # shuffle control: pooled over the whole regime-dataset (a per-unit null has SD ~.17 with 3 traps)
    sel = np.array([True] * len(M)) if rng is not None else np.array([it["regimes"][reg]["unit"] == unit for it in M])
    if arm == "dense_aa":  # determinism check only (identical code twice); the real A/A is dominance.py split-half
        unit, reg, ds = 0, "R1", "locomo"
        M = members(items, reg, ds)
        sel = np.array([it["regimes"][reg]["unit"] == 0 for it in M])
    tau = floor_scores(M, reg, unit) if arm == "floor" else None
    s = arm_scores(M, arm, lambda it: tau)[sel]
    y = np.array([it["trap"] for it in M])[sel]
    if rng is not None:
        y = rng.permutation(y)
    return auroc(s[y == 0], s[y == 1]), int((y == 0).sum()), int((y == 1).sum()), reg, ds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if int(os.environ.get("EXP_SMOKE", "0") or 0):
        items = load(False)
        v, npos, nneg, reg, ds = unit_auroc(items, a.arm, 0)
        print(json.dumps({"auroc": v, "ok": bool(v == v), "smoke": True}))
        return
    rng = None
    if a.seed >= 1000:
        j = a.seed % 1000
        unit = CTRL_UNITS[j % len(CTRL_UNITS)]  # controls cover every regime and dataset
        if a.arm == "shuffle":
            rng = np.random.default_rng(j)
    else:
        unit = a.seed
    items = load(100 <= unit < 1000)
    v, npos, nneg, reg, ds = unit_auroc(items, a.arm, unit, rng)
    if v != v:
        raise SystemExit(f"unit {unit} has one class only")
    print(json.dumps({"auroc": v, "n_pos": npos, "n_neg": nneg, "regime": reg, "dataset": ds, "unit": unit}))


if __name__ == "__main__":
    main()
