"""E03 POST-HOC diagnostic (not pre-registered; written 2026-12-01 after both verdicts were known).

Question: is the high forced-answer error (~.80) a reader failure or a retrieval failure? For every main-pool
answerable, mark whether the gold answer is in the top-5 turns the reader saw.

  gold_in (primary)  : >= .8 of the gold's content words (score_e03.norm minus STOP) occur in the top-5 turn text
  gold_in_strict     : the whole normalised gold token sequence occurs contiguously in the top-5 text

Outputs (one JSON file):
  table   : per answerable stratum x reader -> n, share gold_in, forced accuracy | gold_in, | not gold_in,
            abstain-prompt refusal rate | gold_in, | not gold_in
  pool    : AURC per arm on "traps + gold_in answerables" (what gating looks like when retrieval succeeded),
            with the same paired cluster bootstrap as aurc_e03.py (B=2000, seed 0). Descriptive only: the subset is
            conditioned on retrieval success, which is correlated with the dense score.

  python -I harness/diag_gold_e03.py --out raw/gold_diag.json
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_e03 as S  # noqa: E402
from aurc_e03 import boot  # noqa: E402

READERS = {"3B": "reader.jsonl", "7B": "reader_q7.jsonl"}
ANS = ["loc_ans", "lme_ans_kutr", "lme_ans_other"]
ARMS = ["prompt", "dense", "speaker", "product", "cascade", "provenance", "random", "oracle"]


def gold_flags(it):
    ctx = it["ctx"]
    toks = S.norm(" ".join(t["text"] for t in ctx))
    g = S.norm(it["gold"])
    gc = [w for w in g if w not in S.STOP] or g
    cs = set(toks)
    rec = sum(w in cs for w in gc) / len(gc) if gc else 0.0
    strict = any(toks[i:i + len(g)] == g for i in range(len(toks) - len(g) + 1)) if g else False
    return rec >= 0.8, strict


def rate(xs):
    return (float(np.mean(xs)) if len(xs) else None), len(xs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(HERE, "..", "raw", "gold_diag.json"))
    a = ap.parse_args()
    items = {it["qid"]: it for it in json.load(open(os.path.join(HERE, "sample.json"), encoding="utf-8"))["items"]}
    flags = {q: gold_flags(it) for q, it in items.items() if not it["trap"] and it["ds"] != "beam"}
    out = {"definition": __doc__.split("Outputs")[0].strip(), "table": {}, "pool": {}, "share_gold_in": {}}
    for st in ANS + ["all_answerable"]:
        qs = [q for q, it in items.items() if q in flags and (st == "all_answerable" or it["stratum"] == st)]
        out["share_gold_in"][st] = {"n": len(qs), "gold_in": float(np.mean([flags[q][0] for q in qs])),
                                    "gold_in_strict": float(np.mean([flags[q][1] for q in qs]))}
    for rd, fn in READERS.items():
        os.environ["READER_FILE"] = fn
        Q = [q for q in S.load() if q["ds"] != "beam"]
        out["table"][rd] = {}
        for st in ANS + ["all_answerable"]:
            A = [q for q in Q if not q["trap"] and (st == "all_answerable" or q["stratum"] == st)]
            row = {}
            for key, sel in (("in", True), ("out", False)):
                sub = [q for q in A if flags[q["qid"]][0] == sel]
                row[f"acc_forced_{key}"], row[f"n_{key}"] = rate([1 - q["err_forced"] for q in sub])
                row[f"refuse_{key}"], _ = rate([q["abstained"] for q in sub])
                sub2 = [q for q in A if flags[q["qid"]][1] == sel]
                row[f"acc_forced_strict_{key}"], row[f"n_strict_{key}"] = rate([1 - q["err_forced"] for q in sub2])
            row["acc_forced_all"], row["n"] = rate([1 - q["err_forced"] for q in A])
            out["table"][rd][st] = row
        P = [q for q in Q if q["trap"] or flags[q["qid"]][0]]
        res = {"n": len(P), "n_trap": sum(q["trap"] for q in P),
               "base_error_forced": float(np.mean([q["err_forced"] for q in P])),
               "aurc": {arm: S.aurc(S.order_and_err(P, arm)) for arm in ARMS}}
        bs, ncl = boot(P, ARMS, np.random.default_rng(0), 2000)
        res["clusters"] = ncl
        res["ci"] = {arm: [float(np.percentile(bs[arm], 2.5)), float(np.percentile(bs[arm], 97.5))] for arm in ARMS}
        res["diff"] = {}
        for b in ["prompt", "dense", "speaker", "product", "provenance"]:
            d = bs["cascade"] - bs[b]
            p = float(min(1.0, 2 * min(np.mean(d <= 0), np.mean(d >= 0))))
            res["diff"][f"cascade-{b}"] = {"diff": res["aurc"]["cascade"] - res["aurc"][b],
                                           "ci": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))], "p": p}
        res["curves"] = {arm: [[float(x), float(y)] for x, y in zip(*S.risk_curve(S.order_and_err(P, arm)))][::7]
                         for arm in ARMS}
        out["pool"][rd] = res
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({"ok": True, "share_gold_in": out["share_gold_in"]["all_answerable"],
                      "pool_aurc": {r: {k: round(v, 3) for k, v in out["pool"][r]["aurc"].items()} for r in READERS}}))


if __name__ == "__main__":
    main()
