"""POST-HOC (not pre-registered): split reader-side abstention into its two signals (paper, Section 5.2).

The pre-registered prompt-only arm mixes (1) verbalized refusal (non-refused questions are answered first) and
(2) mean token log-probability (order inside each block). This script scores each signal alone on the E03 main pool,
for both readers, with the frozen E03 code:
  refusal_only : non-refused first, refused after; no log-prob (ties by the frozen question-id hash)
  lp_only      : every forced answer ordered by forced mean log-prob; refusal ignored
  prompt_order_forced_ans : answer-fixed control. The prompt-only ordering (refusal block, then abstain-prompt
                 log-prob) applied to the forced answers. Policies then differ only in order, not in answer content:
                 prompt - prompt_order_forced_ans isolates the effect of the abstain prompt changing the answers;
                 prompt_order_forced_ans - cascade compares orderings on identical answers.
Paired cluster bootstrap, B = 2000, seed 0, identical to aurc_e03.py.

  python -I reproduce/posthoc_lp_split.py [--out results/posthoc_lp_split.json]
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_replay  # noqa: E402,F401  (installs the text-free loader)
from score_e03 import aurc, load, order_and_err, risk_curve  # noqa: E402  (frozen, unmodified)

B = 2000
ARMS = ["refusal_only", "lp_only", "prompt", "cascade", "dense", "oracle", "random", "prompt_order_forced_ans"]
PAIRS = [("prompt", "lp_only"), ("prompt", "refusal_only"), ("lp_only", "refusal_only"),
         ("lp_only", "cascade"), ("refusal_only", "cascade"),
         ("prompt", "prompt_order_forced_ans"), ("prompt_order_forced_ans", "cascade")]


def order(Q, arm):
    if arm in ("prompt", "cascade", "dense", "oracle", "random"):
        return order_and_err(Q, arm)
    h = np.array([q["h"] for q in Q])
    ab = np.array([q["abstained"] for q in Q])
    if arm == "lp_only":
        s = np.array([q["lp_forced"] for q in Q])
        e = np.array([q["err_forced"] for q in Q], float)
    elif arm == "prompt_order_forced_ans":  # same key as the frozen prompt arm (score_e03.order_and_err), forced errors
        s = np.where(ab, -100.0 + np.array([q["lp_forced"] for q in Q]), np.array([q["lp_abstain"] for q in Q]))
        e = np.array([q["err_forced"] for q in Q], float)
    elif arm == "refusal_only":
        s = np.where(ab, 0.0, 1.0)
        e = np.array([q["err_forced"] if q["abstained"] else q["err_abstain_ans"] for q in Q], float)
    else:
        raise SystemExit(arm)
    return e[np.lexsort((h, -s))]


def run(reader_file):
    os.environ["READER_FILE"] = reader_file
    Q = [q for q in e03_replay.load() if q["ds"] != "beam"]
    keys = sorted({q["cluster"] for q in Q})
    idx = {k: [i for i, q in enumerate(Q) if q["cluster"] == k] for k in keys}
    pt = {a: aurc(order(Q, a)) for a in ARMS}
    rng = np.random.default_rng(0)
    bs = {a: np.empty(B) for a in ARMS}
    for t in range(B):
        sel = [Q[i] for k in rng.integers(0, len(keys), len(keys)) for i in idx[keys[k]]]
        for a in ARMS:
            bs[a][t] = aurc(order(sel, a))
    diffs = {}
    for a, b in PAIRS:
        d = bs[a] - bs[b]
        diffs[f"{a}-{b}"] = {"diff": pt[a] - pt[b], "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                             "p_unadj": float(min(1.0, 2 * min(np.mean(d >= 0), np.mean(d <= 0))))}
    curves = {}
    for a in ARMS:
        c, r = risk_curve(order(Q, a))
        g = np.linspace(c[0], 1, 50)
        curves[a] = [[float(x), float(np.interp(x, c, r))] for x in g]
    ans = [q for q in Q if not q["trap"]]
    nr = [q for q in Q if not q["abstained"]]
    # the control must use exactly the frozen prompt ordering: swapping its errors back must give the frozen prompt arm
    ab = np.array([q["abstained"] for q in Q])
    s = np.where(ab, -100.0 + np.array([q["lp_forced"] for q in Q]), np.array([q["lp_abstain"] for q in Q]))
    e_ab = np.array([q["err_forced"] if q["abstained"] else q["err_abstain_ans"] for q in Q], float)
    assert np.array_equal(e_ab[np.lexsort((np.array([q["h"] for q in Q]), -s))], order_and_err(Q, "prompt"))
    return {"n": len(Q), "n_trap": int(sum(q["trap"] for q in Q)), "clusters": len(keys),
            "refusal_rate_all": float(np.mean([q["abstained"] for q in Q])),
            "refusal_rate_answerable": float(np.mean([q["abstained"] for q in ans])),
            "refusal_rate_trap": float(np.mean([q["abstained"] for q in Q if q["trap"]])),
            "non_refused": {"n": len(nr), "err_abstain_ans": float(np.mean([q["err_abstain_ans"] for q in nr])),
                            "err_forced": float(np.mean([q["err_forced"] for q in nr]))},
            "aurc": pt, "ci": {a: [float(x) for x in np.percentile(bs[a], [2.5, 97.5])] for a in ARMS},
            "diff": diffs, "curves": curves}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"note": "POST-HOC, written after both E03 verdicts; not pre-registered", "B": B, "seed": 0,
           "readers": {"qwen2.5-3b": run("reader.jsonl"), "qwen2.5-7b": run("reader_q7.jsonl")}}
    for tag, f in (("qwen2.5-3b", "aurc.json"), ("qwen2.5-7b", "aurc_q7.json")):
        ref = json.load(open(e03_replay.E03 / "raw" / f, encoding="utf-8"))["strata"]["main"]["aurc"]
        for arm in ("prompt", "cascade", "dense"):
            assert abs(ref[arm] - out["readers"][tag]["aurc"][arm]) < 1e-12, (tag, arm)
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for tag, r in out["readers"].items():
        print(tag, {k: round(v, 3) for k, v in r["aurc"].items()})


if __name__ == "__main__":
    main()
