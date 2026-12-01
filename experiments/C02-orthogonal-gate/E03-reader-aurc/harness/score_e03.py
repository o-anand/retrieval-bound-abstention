"""E03 scoring: correctness, arm orderings, AURC. CPU, numpy. Prints ONE JSON line in CLI mode.

  python -I harness/score_e03.py --arm <arm> --seed <unit>      (run_harness row: AURC on one unit's questions)

Risk at coverage k = wrong answers among the k most-confident questions / k. AURC = mean risk over k = 1..n (lower is
better). An answered trap is always wrong. Ties in an arm's score are broken by a fixed hash of the question id (same
for every arm). Answer text: gate arms use the forced-answer prompt; prompt-only uses the abstain prompt's own order
(non-abstained first, by mean log-prob) and falls back to the forced answer once coverage passes its own abstentions.
Units (main sample): 0-9 = LoCoMo conversation, 10-19 = LongMemEval h10(source) bucket. BEAM units 20-29 (separate).
Control seeds 1000+j -> unit j % 20.
"""
import argparse, hashlib, json, os, re, string
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = ["prompt", "dense", "speaker", "product", "cascade", "provenance", "random", "oracle"]
STOP = set("a an the of to in on at for and or is was were be been are it its this that with by as from my your i you me "
           "he she they we his her their our did do does what which who when where how".split())


def norm(s):
    s = str(s).lower().replace("_", " ")
    s = "".join(ch if ch not in string.punctuation else " " for ch in s)
    return [w for w in s.split() if w not in ("a", "an", "the")]


def correct(pred, gold, f1_min=0.5, rec_min=0.8):
    p, g = norm(pred), norm(gold)
    if not p or not g:
        return False
    common = sum(min(p.count(w), g.count(w)) for w in set(g))
    if common == 0:
        return False
    prec, rec = common / len(p), common / len(g)
    f1 = 2 * prec * rec / (prec + rec)
    return f1 >= f1_min or rec >= rec_min


def provenance(ans, ctx):
    """ALIEN (forensic provenance): share of the answer's content words that occur in the retrieved turns."""
    w = [x for x in norm(ans) if x not in STOP]
    if not w:
        return 0.0
    c = set(norm(" ".join(t["text"] for t in ctx)))
    return sum(x in c for x in w) / len(w)


def hkey(qid):
    return int(hashlib.md5(qid.encode()).hexdigest(), 16) % 10**9 / 10**9


def unit_of(it):
    if it["ds"] == "locomo":
        return int(it["regimes"]["R1"]["unit"])
    b = int(hashlib.md5(it["regimes"]["R2" if "R2" in it["regimes"] else "R3"]["cluster"].encode()).hexdigest(), 16) % 10
    return (10 if it["ds"] == "lme" else 20) + b


def cluster_of(it):
    for r in ("R1", "R2", "R3"):
        if r in it["regimes"]:
            return it["regimes"][r]["cluster"]


def load(f1_min=0.5, rec_min=0.8):
    S = json.load(open(os.path.join(HERE, "sample.json"), encoding="utf-8"))["items"]
    R = {}
    for line in open(os.path.join(HERE, "..", "raw", os.environ.get("READER_FILE", "reader.jsonl")), encoding="utf-8"):
        r = json.loads(line)
        R[(r["qid"], r["prompt"])] = r
    out = []
    for it in S:
        fo, ab = R.get((it["qid"], "forced")), R.get((it["qid"], "abstain"))
        if fo is None or ab is None:
            continue
        ok = (lambda a: 0 if it["trap"] else int(correct(a, it["gold"], f1_min, rec_min)))
        out.append({**{k: it[k] for k in ("qid", "ds", "stratum", "trap", "dense", "spk", "tau", "regimes")},
                    "err_forced": 1 - ok(fo["answer"]), "err_abstain_ans": 1 - ok(ab["answer"]) if not ab["abstained"] else None,
                    "abstained": ab["abstained"], "lp_forced": fo["mean_lp"], "lp_abstain": ab["mean_lp"],
                    "prov": provenance(fo["answer"], it["ctx"]), "unit": unit_of(it), "cluster": cluster_of(it), "h": hkey(it["qid"])})
    return out


def order_and_err(Q, arm):
    """Returns the error vector in answer order (most confident first)."""
    h = np.array([q["h"] for q in Q])
    ef = np.array([q["err_forced"] for q in Q], float)
    if arm == "prompt":
        ab = np.array([q["abstained"] for q in Q])
        s = np.where(ab, -100.0 + np.array([q["lp_forced"] for q in Q]), np.array([q["lp_abstain"] for q in Q]))
        e = np.array([q["err_forced"] if q["abstained"] else q["err_abstain_ans"] for q in Q], float)
    else:
        e = ef
        if arm == "dense":
            s = np.array([q["dense"] for q in Q])
        elif arm == "speaker":
            s = np.array([q["spk"] for q in Q])
        elif arm == "product":
            s = np.array([q["spk"] * max(q["dense"], 0.0) for q in Q])
        elif arm == "cascade":  # stage 1: dense floor (E01 tau, leave-one-unit-out); stage 2: speaker among those that pass
            s = np.array([10.0 * (q["dense"] >= q["tau"]) + q["spk"] + 0.01 * q["dense"] for q in Q])
        elif arm == "provenance":
            s = np.array([q["prov"] for q in Q])
        elif arm == "random":
            s = np.zeros(len(Q))
        elif arm == "oracle":
            s = -ef
        else:
            raise SystemExit(f"unknown arm {arm}")
    o = np.lexsort((h, -s))  # primary: score desc; ties: hash
    return e[o]


def aurc(e):
    if len(e) == 0:
        return float("nan")
    return float(np.mean(np.cumsum(e) / np.arange(1, len(e) + 1)))


def risk_curve(e):
    return (np.arange(1, len(e) + 1) / len(e)), np.cumsum(e) / np.arange(1, len(e) + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Q = load()
    if int(os.environ.get("EXP_SMOKE", "0") or 0):
        print(json.dumps({"aurc": aurc(order_and_err(Q, a.arm)), "n": len(Q), "ok": True, "smoke": True}))
        return
    u = a.seed % 1000 if a.seed < 1000 else (a.seed - 1000) % 20
    arm = "dense" if a.arm == "dense_aa" else a.arm
    U = [q for q in Q if q["unit"] == u]
    print(json.dumps({"aurc": aurc(order_and_err(U, arm)), "n": len(U), "n_trap": sum(q["trap"] for q in U), "unit": u}))


if __name__ == "__main__":
    main()
