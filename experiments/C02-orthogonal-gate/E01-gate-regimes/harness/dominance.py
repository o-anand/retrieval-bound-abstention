"""E01 pre-registered dominance test (the H1 decision). Deterministic (seed 0, B = 5000).

  python -I harness/dominance.py [--holdout] [--out raw/dominance.json]

Components (answerable = positive class; pooled AUROC inside ONE dataset, never across datasets):
  R1-locomo  (speaker false-attribution, LoCoMo cat 5)
  R2-lme     (LongMemEval _abs)              R2-beam (BEAM 100K + 500K abstention)    [review-1 M6: separate]
  R3-lme     (same-haystack near-miss: nm-entity + nm-time only; nm-detail and I9 syn are strata)   [M2]
  --holdout: R2-beam1M only. It confirms R2-beam only (S1).
CI: cluster bootstrap (whole conversation / source haystack), all arms on the same resample (paired). Components are
resampled independently (valid for an intersection-union test).
Rule (review-1 M1, M7), candidate = product, baselines b in {dense, speaker}, margin m = .05 primary (.02 secondary):
  per component and b:  PASS          lower95(product - b) >= -m
                        FAIL          lower95 < -m and upper95 < 0 (significantly worse, inferiority beyond m not excluded)
                        INCONCLUSIVE  lower95 < -m and upper95 >= 0 (the data cannot resolve m)
  gain vs b: some component has lower(product - b) > 0 on the 1 - .05/K interval (K = number of components; Bonferroni)
  verdict:  DOES_NOT_DOMINATE if any FAIL; else INCONCLUSIVE if any INCONCLUSIVE; else DOMINATES if gain vs both
            baselines, else NON_INFERIOR_ONLY.
floor, rmp, lex, rankmean: exploratory secondary arms (no multiplicity claim). qonly: sham; a component with
|AUROC(qonly) - .5| > .10 is flagged surface-confounded.
Also reported: Hanley-McNeil expected half-width from counts, split-half A/A calibration of dense, Spearman(spk, dense),
speaker tie / zero shares per class, strata AUROC.
"""
import argparse, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from score_e01 import auroc, arm_scores, floor_scores, members  # noqa: E402

ARMS = ["dense", "speaker", "product", "floor", "rmp", "lex", "rankmean", "qonly"]
SECONDARY = ["floor", "rmp", "lex", "rankmean"]
MARGIN, MARGIN2, B, SHAM_FLAG = 0.05, 0.02, 5000, 0.10


def prepare(items, reg, ds, M=None):
    M = members(items, reg, ds) if M is None else M
    taus = {}
    for it in M:
        u = it["regimes"][reg]["unit"]
        if u not in taus:
            taus[u] = floor_scores(M, reg, u)
    S = {a: arm_scores(M, a, lambda it: taus[it["regimes"][reg]["unit"]]) for a in ARMS}
    y = np.array([it["trap"] for it in M])
    cl = [it["regimes"][reg]["cluster"] for it in M]
    keys = sorted(set(cl))
    idx = {k: [] for k in keys}
    for i, c in enumerate(cl):
        idx[c].append(i)
    return {"S": S, "y": y, "keys": keys, "idx": {k: np.array(v) for k, v in idx.items()}, "M": M}


def au(P, a, sel=None):
    s, y = P["S"][a], P["y"]
    if sel is not None:
        s, y = s[sel], y[sel]
    return auroc(s[y == 0], s[y == 1])


def resample(P, rng):
    pick = rng.integers(0, len(P["keys"]), len(P["keys"]))
    return np.concatenate([P["idx"][P["keys"][k]] for k in pick])


def hanley_mcneil(A, npos, nneg):
    q1, q2 = A / (2 - A), 2 * A * A / (1 + A)
    return float(np.sqrt((A * (1 - A) + (npos - 1) * (q1 - A * A) + (nneg - 1) * (q2 - A * A)) / (npos * nneg)))


def spearman(a, b):
    from score_e01 import pct_rank
    ra, rb = pct_rank(a), pct_rank(b)
    return float(np.corrcoef(ra, rb)[0, 1]) if ra.std() > 0 and rb.std() > 0 else float("nan")


def components(items, holdout):
    if holdout:
        return {"R2-beam1M": prepare(items, "R2", "beam")}
    R3 = members(items, "R3", "lme")
    out = {"R1-locomo": prepare(items, "R1", "locomo"), "R2-lme": prepare(items, "R2", "lme"),
           "R2-beam": prepare(items, "R2", "beam"), "R3-lme": prepare(items, "R3", "lme", R3)}
    return out


def strata(items):
    """Descriptive AUROC per trap kind (each kind's traps vs the component's answerables)."""
    out = {}
    lme = [it for it in items if it["ds"] == "lme" and "R3" in it["regimes"]]
    ans = [it for it in lme if not it["trap"]]
    for k in sorted({it["kind"] for it in lme if it["trap"]}):
        M = ans + [it for it in lme if it["kind"] == k]
        P = prepare(items, "R3", "lme", M)
        out[f"R3:{k}"] = {"n_trap": int(P["y"].sum()), **{a: au(P, a) for a in ("dense", "speaker", "product", "qonly")}}
    bm = [it for it in items if it["ds"] == "beam"]
    for key, f in (("split", "split"), ("abs_type", "abs_type")):
        for v in sorted({str(it.get(f)) for it in bm if it["trap"] or key == "split"}):
            M = [it for it in bm if (str(it.get(f)) == v) or (key == "abs_type" and not it["trap"])]
            if key == "split":
                M = [it for it in bm if str(it.get(f)) == v]
            P = prepare(items, "R2", "beam", M)
            out[f"R2-beam:{key}={v}"] = {"n_trap": int(P["y"].sum()), **{a: au(P, a) for a in ("dense", "speaker", "product", "qonly")}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache", default=None, help="test only: alternative cache file")
    ap.add_argument("--B", type=int, default=B)
    a = ap.parse_args()
    nb = a.B
    cp = a.cache or os.path.join(HERE, "cache_holdout.json" if a.holdout else "cache.json")
    items = json.load(open(cp, encoding="utf-8"))["items"]
    R = components(items, a.holdout)
    K = len(R)
    g_lo, g_hi = 100 * 0.05 / K / 2, 100 * (1 - 0.05 / K / 2)
    rng = np.random.default_rng(0)
    out = {"components": {}, "B": nb, "margin": MARGIN, "gain_interval": [g_lo, g_hi]}
    for name, P in R.items():
        point = {arm: au(P, arm) for arm in ARMS}
        boots = {arm: np.empty(nb) for arm in ARMS}
        for t in range(nb):
            sel = resample(P, rng)
            for arm in ARMS:
                boots[arm][t] = au(P, arm, sel)
        y, S = P["y"], P["S"]
        npos, nneg = int((y == 0).sum()), int((y == 1).sum())
        se_hm = hanley_mcneil(0.75, npos, nneg)
        rec = {"auroc": point, "n": {"pos": npos, "neg": nneg, "clusters": len(P["keys"])},
               "expected": {"hm_se_auc_at_.75": se_hm, "hm_halfwidth_diff_r.5": 1.96 * se_hm},
               "nan_replicates": {arm: int(np.isnan(boots[arm]).sum()) for arm in ARMS}}
        for b in ("dense", "speaker"):
            for c in ["product"] + SECONDARY:
                d = boots[c] - boots[b]
                lo, hi = np.nanpercentile(d, [2.5, 97.5])
                glo, ghi = np.nanpercentile(d, [g_lo, g_hi])
                rec[f"{c}-{b}"] = {"diff": point[c] - point[b], "lo": float(lo), "hi": float(hi), "gain_lo": float(glo)}
        for arm in ("dense", "speaker", "product"):
            lo, hi = np.nanpercentile(boots[arm], [2.5, 97.5])
            rec[f"ci_{arm}"] = [float(lo), float(hi)]
        # split-half A/A (review-1 M5): dense AUROC on two random halves of the clusters; SD(diff) ~ 2 x boot SD
        sh = []
        r2 = np.random.default_rng(1)
        for _ in range(500):
            perm = r2.permutation(len(P["keys"]))
            h = len(perm) // 2
            s1 = np.concatenate([P["idx"][P["keys"][k]] for k in perm[:h]])
            s2 = np.concatenate([P["idx"][P["keys"][k]] for k in perm[h:]])
            sh.append(au(P, "dense", s1) - au(P, "dense", s2))
        sh = np.array(sh)
        rec["aa_split_half"] = {"mean": float(np.nanmean(sh)), "sd": float(np.nanstd(sh)),
                                "ratio_to_2x_boot_sd": float(np.nanstd(sh) / (2 * np.nanstd(boots["dense"])))}
        rec["spearman_spk_dense"] = spearman(S["speaker"], S["dense"])
        rec["speaker_share"] = {cls: {"eq1": float(np.mean(S["speaker"][y == v] == 1.0)), "eq0": float(np.mean(S["speaker"][y == v] == 0.0))}
                                for cls, v in (("ans", 0), ("trap", 1))}
        rec["sham_flag"] = bool(abs(point["qonly"] - 0.5) > SHAM_FLAG)
        out["components"][name] = rec
    # IUT on the primary candidate; primary margin .05 (Hanley-McNeil half-widths .023-.074, review-1 M1), .02 secondary
    out["decision"] = {}
    for tag, m in (("primary_m.05", MARGIN), ("secondary_m.02", MARGIN2)):
        status, gain = {}, {}
        for b in ("dense", "speaker"):
            gain[b] = False
            for name, rec in out["components"].items():
                r = rec[f"product-{b}"]
                if r["lo"] >= -m:
                    st = "PASS"
                elif r["hi"] < 0:  # cannot exclude inferiority beyond m AND significantly worse
                    st = "FAIL"
                else:
                    st = "INCONCLUSIVE"
                status[f"{name} vs {b}"] = st
                if r["gain_lo"] > 0:
                    gain[b] = True
        sts = set(status.values())
        verdict = ("DOES_NOT_DOMINATE" if "FAIL" in sts else "INCONCLUSIVE" if "INCONCLUSIVE" in sts
                   else "DOMINATES" if all(gain.values()) else "NON_INFERIOR_ONLY")
        out["decision"][tag] = {"margin": m, "status": status, "gain_vs": gain, "verdict": verdict}
    out["decision"]["verdict"] = out["decision"]["primary_m.05"]["verdict"]
    out["decision"]["sham_flagged"] = [n for n, r in out["components"].items() if r["sham_flag"]]
    out["decision"]["scope"] = "R2-beam1M only (confirms R2-beam)" if a.holdout else "R1, R2-lme, R2-beam, R3-lme"
    if not a.holdout:
        out["strata"] = strata(items)
    js = json.dumps(out, indent=1)
    if a.out:
        open(a.out, "w", encoding="utf-8").write(js)
    print(json.dumps(out["decision"]))


if __name__ == "__main__":
    main()
