"""POST-HOC (not pre-registered): robustness of the E03 result beyond AURC (paper, Section 5).

Two checks on the E03 main pool (LoCoMo + LongMemEval, BEAM excluded as in the pre-registered analysis), for both
readers, with the frozen E03 ordering code:
  fixed_coverage : selective risk (error rate among the answered) when each policy answers its top 25 / 50 / 75 % of
                   questions; paired cluster bootstrap of prompt - cascade (B = 2000, seed 0, as in aurc_e03.py)
  leave_one_conversation_out : prompt - cascade AURC with each LoCoMo conversation removed in turn
These were written after both E03 verdicts and answer reviewer questions; they are not part of the pre-registration.

  python -I reproduce/posthoc_robustness.py [--out results/posthoc_robustness.json]
"""
import argparse, json, os, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e03_replay  # noqa: E402,F401  (installs the text-free loader)
from score_e03 import aurc, order_and_err  # noqa: E402  (frozen, unmodified)

B = 2000
COVERAGES = (0.25, 0.5, 0.75)
ARMS = ("prompt", "cascade", "dense")


def risk_at(e, c):
    """Selective risk when the first round(c * n) questions (at least one) in answer order are answered."""
    k = max(1, int(round(c * len(e))))
    return float(e[:k].mean())


def risks(Q):
    o = {a: order_and_err(Q, a) for a in ARMS}
    return {a: {c: risk_at(o[a], c) for c in COVERAGES} for a in ARMS}


def run(reader_file):
    os.environ["READER_FILE"] = reader_file
    Q = [q for q in e03_replay.load() if q["ds"] != "beam"]
    keys = sorted({q["cluster"] for q in Q})
    idx = {k: [i for i, q in enumerate(Q) if q["cluster"] == k] for k in keys}
    pt = risks(Q)
    rng = np.random.default_rng(0)
    bs = {c: np.empty(B) for c in COVERAGES}
    for t in range(B):
        r = risks([Q[i] for k in rng.integers(0, len(keys), len(keys)) for i in idx[keys[k]]])
        for c in COVERAGES:
            bs[c][t] = r["prompt"][c] - r["cascade"][c]
    fixed = {}
    for c in COVERAGES:
        d = bs[c]
        fixed[f"{c:.2f}"] = {"risk": {a: pt[a][c] for a in ARMS}, "prompt-cascade": pt["prompt"][c] - pt["cascade"][c],
                             "ci": [float(x) for x in np.percentile(d, [2.5, 97.5])],
                             "p_unadj": float(min(1.0, 2 * min(np.mean(d >= 0), np.mean(d <= 0))))}
    loco = {}
    for k in sorted({q["cluster"] for q in Q if q["ds"] == "locomo"}):
        S = [q for q in Q if q["cluster"] != k]
        loco[str(k)] = aurc(order_and_err(S, "prompt")) - aurc(order_and_err(S, "cascade"))
    full = aurc(order_and_err(Q, "prompt")) - aurc(order_and_err(Q, "cascade"))
    return {"n": len(Q), "clusters": len(keys), "datasets": sorted({q["ds"] for q in Q}),
            "fixed_coverage": fixed,
            "leave_one_conversation_out": {"prompt-cascade_full": full, "n_conversations": len(loco),
                                           "prompt-cascade_by_left_out": loco,
                                           "range": [min(loco.values()), max(loco.values())],
                                           "sign_flips": int(sum(np.sign(v) != np.sign(full) for v in loco.values()))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = {"note": "POST-HOC, written after both E03 verdicts; not pre-registered", "B": B, "seed": 0,
           "coverages": list(COVERAGES),
           "readers": {"qwen2.5-3b": run("reader.jsonl"), "qwen2.5-7b": run("reader_q7.jsonl")}}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    for tag, r in out["readers"].items():
        print(tag)
        for c, f in r["fixed_coverage"].items():
            print(f"  coverage {c}: prompt - cascade {f['prompt-cascade']:+.3f} [{f['ci'][0]:+.3f}, {f['ci'][1]:+.3f}]")
        lo, hi = r["leave_one_conversation_out"]["range"]
        print(f"  leave one LoCoMo conversation out: prompt - cascade AURC in [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
