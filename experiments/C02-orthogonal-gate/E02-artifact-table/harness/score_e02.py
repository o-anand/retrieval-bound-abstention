"""E02 per-trap scorer (paired claim a). Prints ONE JSON line. CPU, numpy only.

  python -I harness/score_e02.py --arm {partial|full|full_aa|shuffle|oracle} --seed K

Unit = one LongMemEval _abs trap (30, sorted by qid; seed K -> trap K; control seeds 1000+j -> trap j % 30).
Value = share of the 440 R2 answerables whose dense top-1 is above the trap (ties count 1/2). The mean over traps is
exactly the pooled R2-LME dense AUROC. partial = v1 b7 coverage (E01 raw/lme_items_v1cover.json); full = every turn
embedded (E01 harness/cache.json). shuffle = full scores with trap/answerable labels permuted over R2-LME (expect ~.5).
oracle = 1.0 by construction (labels check).
"""
import argparse, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E01 = os.path.join(HERE, "..", "..", "E01-gate-regimes")


def r2(items):
    return sorted([it for it in items if it["ds"] == "lme" and "R2" in it["regimes"]], key=lambda it: it["qid"])


def load(which):
    if which == "partial":
        return r2(json.load(open(os.path.join(E01, "raw", "lme_items_v1cover.json"), encoding="utf-8")))
    return r2(json.load(open(os.path.join(E01, "harness", "cache.json"), encoding="utf-8"))["items"])


def value(M, k, rng=None):
    s = np.array([it["dense"] for it in M])
    y = np.array([it["trap"] for it in M])
    if rng is not None:
        y = rng.permutation(y)
    traps = np.where(y == 1)[0]
    a = s[y == 0]
    t = s[traps[k % len(traps)]]
    return float(np.mean((a > t) + 0.5 * (a == t))), int(len(a)), int(len(traps))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if int(os.environ.get("EXP_SMOKE", "0") or 0):
        v, _, _ = value(load("full"), 0)
        print(json.dumps({"auroc": v, "ok": True, "smoke": True}))
        return
    k = 0 if a.arm == "full_aa" else a.seed % 1000  # A/A: same trap every replicate
    if a.arm == "oracle":
        M = load("full")
        print(json.dumps({"auroc": 1.0, "n_ans": sum(1 for it in M if not it["trap"]), "trap": k}))
        return
    M = load("partial" if a.arm == "partial" else "full")
    rng = np.random.default_rng(k) if a.arm == "shuffle" else None
    v, na, nt = value(M, k, rng)
    assert na == 440 and nt == 30, (na, nt)
    print(json.dumps({"auroc": v, "n_ans": na, "n_trap": nt, "trap": k}))


if __name__ == "__main__":
    main()
