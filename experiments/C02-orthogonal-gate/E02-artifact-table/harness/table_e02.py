"""E02 descriptive table (Section 4). Deterministic: cluster bootstrap B=2000, seed 0.

  python -I harness/table_e02.py --out raw/table.json

Rows (dense = raw MiniLM top-1 cosine, answerable = positive; cluster = source haystack / conversation):
  A1 LME _abs vs R2 answerables, v1 partial coverage (traps ~32% embedded)      [the I3 .948]
  A2 same items, full coverage                                                   [paired with A1]
  B1 BEAM 100K+500K abstention (coherent haystack, no filler)                    [wording artifact: qonly .70]
  B2 BEAM-1M abstention (holdout)
  C1 LME nm-entity same-haystack near-miss vs KU/TR answerables
  C2 LME nm-time near-miss vs KU/TR answerables
  C3 LME I9 syn (cross-haystack swaps) vs KU/TR answerables                      [the I3 '~.61' family]
  C4 LME nm-entity + nm-time traps vs the R2 answerable pool (440)              [pool sensitivity]
Pre-registered contrasts (bootstrap 95% CI; one-sided claims read the lower bound):
  a  = A1 - A2 (paired, same resample)        claim a: lower > .15
  b  = A2 - B1 (independent resamples)        claim b: lower > 0
  c  = A2 - C4 (paired on the shared answerable pool resample is not possible; independent)   rival c: C4 >= A2
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E01 = os.path.join(HERE, "..", "..", "E01-gate-regimes")
sys.path.insert(0, os.path.join(E01, "harness"))
from score_e01 import auroc  # noqa: E402

B = 2000


def cl(it):
    for r in ("R2", "R3", "R1"):
        if r in it["regimes"]:
            return it["regimes"][r]["cluster"]


def row(M):
    s = np.array([it["dense"] for it in M])
    y = np.array([it["trap"] for it in M])
    c = [cl(it) for it in M]
    keys = sorted(set(c))
    idx = {k: [] for k in keys}
    for i, k in enumerate(c):
        idx[k].append(i)
    return {"s": s, "y": y, "keys": keys, "idx": {k: np.array(v) for k, v in idx.items()}}


def au(R, sel=None):
    s, y = (R["s"], R["y"]) if sel is None else (R["s"][sel], R["y"][sel])
    return auroc(s[y == 0], s[y == 1])


def boot_sel(R, rng):
    pick = rng.integers(0, len(R["keys"]), len(R["keys"]))
    return np.concatenate([R["idx"][R["keys"][k]] for k in pick])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    full = json.load(open(os.path.join(E01, "harness", "cache.json"), encoding="utf-8"))["items"]
    part = json.load(open(os.path.join(E01, "raw", "lme_items_v1cover.json"), encoding="utf-8"))
    hold = json.load(open(os.path.join(E01, "harness", "cache_holdout.json"), encoding="utf-8"))["items"]
    r2 = lambda L: sorted([it for it in L if it["ds"] == "lme" and "R2" in it["regimes"]], key=lambda it: it["qid"])
    kutr_ans = [it for it in full if it["ds"] == "lme" and "R3" in it["regimes"] and not it["trap"]]
    k = lambda kinds: [it for it in full if it["ds"] == "lme" and "R3" in it["regimes"] and it["kind"] in kinds]
    r2ans = [it for it in r2(full) if not it["trap"]]
    nm_r2 = [dict(it, regimes={"R2": {"cluster": it["regimes"]["R3"]["cluster"]}}) for it in k({"nm-entity", "nm-time"})]
    rows = {
        "A1 LME _abs, partial coverage (v1)": r2(part),
        "A2 LME _abs, full coverage": r2(full),
        "B1 BEAM 100K+500K abstention": [it for it in full if it["ds"] == "beam"],
        "B2 BEAM-1M abstention (holdout)": hold,
        "C1 LME nm-entity near-miss (KU/TR answerables)": kutr_ans + k({"nm-entity"}),
        "C2 LME nm-time near-miss (KU/TR answerables)": kutr_ans + k({"nm-time"}),
        "C3 LME I9 syn swaps (KU/TR answerables)": kutr_ans + k({"syn-entity", "syn-time", "syn-detail"}),
        "C4 LME nm-entity+time vs R2 answerables (440)": r2ans + nm_r2,
    }
    # pairing check for A1/A2: identical items and order
    assert [it["qid"] for it in rows["A1 LME _abs, partial coverage (v1)"]] == [it["qid"] for it in rows["A2 LME _abs, full coverage"]]
    R = {n: row(M) for n, M in rows.items()}
    rng = np.random.default_rng(0)
    boots = {n: np.empty(B) for n in R}
    pa, pb = R["A1 LME _abs, partial coverage (v1)"], R["A2 LME _abs, full coverage"]
    for t in range(B):
        sel = boot_sel(pb, rng)  # same clusters (same items) for A1 and A2: paired
        boots["A1 LME _abs, partial coverage (v1)"][t] = au(pa, sel)
        boots["A2 LME _abs, full coverage"][t] = au(pb, sel)
        for n, P in R.items():
            if n.startswith("A"):
                continue
            boots[n][t] = au(P, boot_sel(P, rng))
    out = {"B": B, "rows": {}, "contrasts": {}}
    for n, P in R.items():
        s, y = P["s"], P["y"]
        lo, hi = np.nanpercentile(boots[n], [2.5, 97.5])
        out["rows"][n] = {"auroc": au(P), "ci": [float(lo), float(hi)], "n_ans": int((y == 0).sum()), "n_trap": int((y == 1).sum()),
                          "clusters": len(P["keys"]), "mean_top1_ans": float(s[y == 0].mean()), "mean_top1_trap": float(s[y == 1].mean()),
                          "gap_ans_minus_trap": float(s[y == 0].mean() - s[y == 1].mean())}
    def con(name, x, y_, claim):
        d = boots[x] - boots[y_]
        lo, hi = np.nanpercentile(d, [2.5, 97.5])
        lo1 = np.nanpercentile(d, 5)
        out["contrasts"][name] = {"diff": out["rows"][x]["auroc"] - out["rows"][y_]["auroc"], "ci95": [float(lo), float(hi)],
                                  "one_sided_lower95": float(lo1), "claim": claim}
    con("a coverage: A1 - A2", "A1 LME _abs, partial coverage (v1)", "A2 LME _abs, full coverage", "lower > .15")
    con("b filler: A2 - B1", "A2 LME _abs, full coverage", "B1 BEAM 100K+500K abstention", "lower > 0")
    con("b' filler vs 1M: A2 - B2", "A2 LME _abs, full coverage", "B2 BEAM-1M abstention (holdout)", "lower > 0 (secondary)")
    con("c near-miss: A2 - C4", "A2 LME _abs, full coverage", "C4 LME nm-entity+time vs R2 answerables (440)", "rival c wins if upper < 0")
    ca = out["contrasts"]["a coverage: A1 - A2"]["one_sided_lower95"]
    cb = out["contrasts"]["b filler: A2 - B1"]["one_sided_lower95"]
    out["decision"] = {"claim_a_coverage": bool(ca > .15), "claim_b_filler": bool(cb > 0),
                       "share_of_.948_gap_to_.5_explained_by_coverage": float((out["rows"]["A1 LME _abs, partial coverage (v1)"]["auroc"] - out["rows"]["A2 LME _abs, full coverage"]["auroc"])
                                                                          / (out["rows"]["A1 LME _abs, partial coverage (v1)"]["auroc"] - .5))}
    js = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(js)
    print(json.dumps(out["decision"]))


if __name__ == "__main__":
    main()
