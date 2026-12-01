"""E03 pre-registered AURC analysis. Deterministic (paired cluster bootstrap B=2000, seed 0).

  python -I harness/aurc_e03.py --out raw/aurc.json

Strata (each = its answerables + its traps; cluster = conversation / source haystack):
  main      : all LoCoMo + LongMemEval questions (PRIMARY)
  speaker   : loc_ans + loc_spk               absence : lme_ans_kutr + lme_ans_other + lme_abs
  near_miss : lme_ans_kutr + lme_nm           answerable_only : every main answerable (reader-accuracy ranking)
  beam      : beam_ans + beam_abs (separate; question-wording artifact)
Rule (primary = main, candidate = cascade, baselines = prompt, dense, speaker, product; Holm over the 4):
  cascade WINS vs b  if Holm-adjusted p < .05 and AURC(cascade) - AURC(b) <= -mde (.02)
  cascade LOSES vs b if Holm-adjusted p < .05 and the difference is > 0
  else NO_DIFFERENCE (|diff| CI inside +-mde) or INCONCLUSIVE.
  H holds only if cascade WINS vs all 4. Secondary: provenance (ALIEN) vs cascade; F1 threshold sensitivity .3/.5/.7.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_e03 import ARMS, aurc, load, order_and_err, risk_curve  # noqa: E402

B, MDE = 2000, 0.02
BASE = ["prompt", "dense", "speaker", "product"]
STRATA = {
    "main": lambda q: q["ds"] != "beam",
    "speaker": lambda q: q["stratum"] in ("loc_ans", "loc_spk"),
    "absence": lambda q: q["stratum"] in ("lme_ans_kutr", "lme_ans_other", "lme_abs"),
    "near_miss": lambda q: q["stratum"] in ("lme_ans_kutr", "lme_nm"),
    "answerable_only": lambda q: q["ds"] != "beam" and not q["trap"],
    "beam": lambda q: q["ds"] == "beam",
}


def boot(Q, arms, rng, nb):
    keys = sorted({q["cluster"] for q in Q})
    idx = {k: [] for k in keys}
    for i, q in enumerate(Q):
        idx[q["cluster"]].append(i)
    out = {a: np.empty(nb) for a in arms}
    for t in range(nb):
        pick = rng.integers(0, len(keys), len(keys))
        sel = [Q[i] for k in pick for i in idx[keys[k]]]
        for a in arms:
            out[a][t] = aurc(order_and_err(sel, a))
    return out, len(keys)


def holm(ps):
    names = sorted(ps, key=ps.get)
    adj, run = {}, 0.0
    for i, n in enumerate(names):
        run = max(run, min(1.0, ps[n] * (len(names) - i)))
        adj[n] = run
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--B", type=int, default=B)
    a = ap.parse_args()
    Q = load()
    rng = np.random.default_rng(0)
    res = {"B": a.B, "mde": MDE, "n": len(Q), "strata": {}}
    for name, f in STRATA.items():
        S = [q for q in Q if f(q)]
        if not S:
            continue
        pt = {arm: aurc(order_and_err(S, arm)) for arm in ARMS}
        bs, ncl = boot(S, ARMS, rng, a.B)
        rec = {"n": len(S), "n_trap": int(sum(q["trap"] for q in S)), "clusters": ncl,
               "base_error_forced": float(np.mean([q["err_forced"] for q in S])),
               "prompt_abstain_rate": float(np.mean([q["abstained"] for q in S])),
               "aurc": pt, "ci": {arm: [float(x) for x in np.nanpercentile(bs[arm], [2.5, 97.5])] for arm in ARMS}, "diff": {}}
        for b in BASE + ["provenance"]:
            d = bs["cascade"] - bs[b]
            p = float(min(1.0, 2 * min(np.mean(d >= 0), np.mean(d <= 0))))
            rec["diff"][f"cascade-{b}"] = {"diff": pt["cascade"] - pt[b], "ci": [float(x) for x in np.nanpercentile(d, [2.5, 97.5])], "p": p}
        # random-order and oracle bands; E-AURC (excess over oracle)
        rec["e_aurc"] = {arm: pt[arm] - pt["oracle"] for arm in ARMS}
        # curves (for the plot), coverage grid of 50 points
        rec["curves"] = {}
        for arm in ARMS:
            c, r = risk_curve(order_and_err(S, arm))
            g = np.linspace(c[0], 1, 50)
            rec["curves"][arm] = [[float(x), float(np.interp(x, c, r))] for x in g]
        res["strata"][name] = rec
    M = res["strata"]["main"]["diff"]
    adj = holm({b: M[f"cascade-{b}"]["p"] for b in BASE})
    dec = {}
    for b in BASE:
        r = M[f"cascade-{b}"]
        if adj[b] < 0.05 and r["diff"] <= -MDE:
            dec[b] = "WIN"
        elif adj[b] < 0.05 and r["diff"] > 0:
            dec[b] = "LOSE"
        elif -MDE < r["ci"][0] and r["ci"][1] < MDE:
            dec[b] = "NO_DIFFERENCE"
        else:
            dec[b] = "INCONCLUSIVE"
    res["decision"] = {"vs": dec, "holm_p": adj, "H_holds": all(v == "WIN" for v in dec.values())}
    # sensitivity: correctness thresholds (point AURC only, main)
    sens = {}
    for f1m, rm in ((0.3, 0.6), (0.5, 0.8), (0.7, 1.0)):
        Qs = [q for q in load(f1m, rm) if q["ds"] != "beam"]
        sens[f"f1>={f1m}|rec>={rm}"] = {arm: aurc(order_and_err(Qs, arm)) for arm in ARMS}
    res["sensitivity_main"] = sens
    js = json.dumps(res, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(js)
    print(json.dumps(res["decision"]))


if __name__ == "__main__":
    main()
