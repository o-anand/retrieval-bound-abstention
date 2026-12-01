"""E03 post-hoc measurement sensitivity (NOT pre-registered; same change for every arm). B=2000, seed 0.

  python -I harness/sens_e03.py --out raw/sens.json

Variants of the error label (arm orderings unchanged):
  prereg     : F1 >= .5 or gold recall >= .8; any answered trap is wrong (the primary rule)
  lenient    : prereg, plus correct if >= .8 of the prediction's content words are in the gold (short correct answers)
  refusal    : lenient, and a forced answer that is a refusal ("not mentioned", "not specified", ...) counts as an
               abstention: correct on a trap, wrong on an answerable
"""
import argparse, json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import score_e03 as S  # noqa: E402
from aurc_e03 import STRATA, BASE, boot  # noqa: E402

REFUSE = re.compile(r"\b(not (mentioned|specified|stated|provided|clear|available|known|discussed|given|indicated)|"
                    r"no (information|mention|details?|record|specific)|doesn'?t (specify|mention|say)|does not (specify|mention|say)|"
                    r"unanswerable|unknown|cannot (be )?determine|can'?t determine|unclear|n/?a)\b", re.I)


def label_fn(variant):
    def err(ans, it):
        if variant == "refusal" and REFUSE.search(ans):
            return 0 if it["trap"] else 1
        if it["trap"]:
            return 1
        if S.correct(ans, it["gold"]):
            return 0
        if variant in ("lenient", "refusal"):
            p = [w for w in S.norm(ans) if w not in S.STOP]
            g = set(S.norm(it["gold"]))
            if p and sum(w in g for w in p) / len(p) >= 0.8:
                return 0
        return 1
    return err


def load(variant):
    items = {x["qid"]: x for x in json.load(open(os.path.join(HERE, "sample.json"), encoding="utf-8"))["items"]}
    R = {}
    for line in open(os.path.join(HERE, "..", "raw", os.environ.get("READER_FILE", "reader.jsonl")), encoding="utf-8"):
        r = json.loads(line)
        R[(r["qid"], r["prompt"])] = r
    Q = S.load()
    f = label_fn(variant)
    for q in Q:
        it = items[q["qid"]]
        q["err_forced"] = f(R[(q["qid"], "forced")]["answer"], it)
        ab = R[(q["qid"], "abstain")]
        q["err_abstain_ans"] = None if ab["abstained"] else f(ab["answer"], it)
        q["refused_forced"] = bool(REFUSE.search(R[(q["qid"], "forced")]["answer"]))
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {}
    arms = BASE + ["cascade", "provenance", "random", "oracle"]
    for v in ("prereg", "lenient", "refusal"):
        Q = load(v)
        rng = np.random.default_rng(0)
        out[v] = {}
        for name in [n for n in ("main", "speaker", "absence", "near_miss", "beam") if any(STRATA[n](q) for q in Q)]:
            Sx = [q for q in Q if STRATA[name](q)]
            pt = {arm: S.aurc(S.order_and_err(Sx, arm)) for arm in arms}
            bs, _ = boot(Sx, arms, rng, 2000)
            d = {}
            for b in BASE + ["provenance"]:
                x = bs["cascade"] - bs[b]
                d[f"cascade-{b}"] = [pt["cascade"] - pt[b]] + [float(t) for t in np.nanpercentile(x, [2.5, 97.5])]
            out[v][name] = {"aurc": pt, "diff": d, "base_err": float(np.mean([q["err_forced"] for q in Sx])),
                            "forced_refusal_rate": {"ans": float(np.mean([q["refused_forced"] for q in Sx if not q["trap"]] or [np.nan])),
                                                    "trap": float(np.mean([q["refused_forced"] for q in Sx if q["trap"]] or [np.nan]))}}
    js = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(js)
    for v in out:
        m = out[v]["main"]
        print(v, "err", round(m["base_err"], 3), {k: round(x, 3) for k, x in m["aurc"].items()})


if __name__ == "__main__":
    main()
