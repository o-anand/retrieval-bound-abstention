"""E03 sample + reader inputs. Run with ~/.vdense python (sentence-transformers, pyarrow).

  python -I harness/build_e03.py            -> harness/sample.json

Stratified sample (seed 0) from E01 cache.json; for each question: top-5 turns (MiniLM-L6 re-encode of its haystack,
same pipeline as E01) and the gold answer. Gate scores (dense, spk, floor tau) are copied from E01, never re-tuned.
Check: live top-1 cosine == cached dense (|diff| < 1e-3) for every item.
"""
import ast, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
E01H = os.path.abspath(os.path.join(HERE, "..", "..", "E01-gate-regimes", "harness"))
V2 = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
V1 = os.path.abspath(os.path.join(V2, "..", "query-shift-memory"))
sys.path.insert(0, E01H)
from score_e01 import floor_scores, members  # noqa: E402

K_CTX, MAXC = 5, 600
STRATA = [  # (name, filter, n)
    ("loc_ans", lambda it: it["ds"] == "locomo" and not it["trap"], 80),
    ("loc_spk", lambda it: it["ds"] == "locomo" and it["trap"], 60),
    ("lme_ans_kutr", lambda it: it["ds"] == "lme" and it["kind"] == "ans" and "R3" in it["regimes"], 60),
    ("lme_ans_other", lambda it: it["ds"] == "lme" and it["kind"] == "ans" and "R2" in it["regimes"] and "R3" not in it["regimes"], 60),
    ("lme_abs", lambda it: it["ds"] == "lme" and it["kind"] == "abs" and "R2" in it["regimes"], 10**6),
    ("lme_nm", lambda it: it["ds"] == "lme" and it["kind"] in ("nm-entity", "nm-time"), 60),
    ("beam_ans", lambda it: it["ds"] == "beam" and not it["trap"], 50),
    ("beam_abs", lambda it: it["ds"] == "beam" and it["trap"], 50),
]


def enc_model():
    os.environ.setdefault("HF_HOME", os.path.join(sys.prefix, "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device=os.environ.get("ENC_DEVICE", "cpu"))


def enc(m, texts):
    return m.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def taus(items):
    """E01 floor tau per item (leave-one-unit-out inside its regime-dataset)."""
    out = {}
    for reg, ds in (("R1", "locomo"), ("R2", "lme"), ("R2", "beam"), ("R3", "lme")):
        M = members(items, reg, ds)
        cache = {}
        for it in M:
            u = it["regimes"][reg]["unit"]
            if u not in cache:
                cache[u] = floor_scores(M, reg, u)
            out.setdefault(it["qid"], cache[u])  # R2 first for LME items in both R2 and R3
    return out


def cut(s):
    s = " ".join(str(s).split())
    return s if len(s) <= MAXC else s[:MAXC] + " ..."


def main():
    items = json.load(open(os.path.join(E01H, "cache.json"), encoding="utf-8"))["items"]
    tau = taus(items)
    rng = random.Random(0)
    sample = []
    for name, f, n in STRATA:
        pool = sorted([it for it in items if f(it)], key=lambda it: it["qid"])
        pick = pool if n >= len(pool) else rng.sample(pool, n)
        for it in sorted(pick, key=lambda it: it["qid"]):
            sample.append(dict(it, stratum=name, tau=tau.get(it["qid"])))
    print({s: sum(1 for x in sample if x["stratum"] == s) for s, _, _ in STRATA}, file=sys.stderr)
    m = enc_model()
    # ---- LoCoMo
    L = json.load(open(os.path.join(V1, "data", "locomo", "locomo10.json"), encoding="utf-8"))
    loc = {}
    qi = 0
    for ci, c in enumerate(L):
        cv = c["conversation"]
        ks = sorted([k for k in cv if re.fullmatch(r"session_\d+", k)], key=lambda k: int(k.split("_")[1]))
        T = [(t["speaker"], f"{t.get('speaker', '')}: {t.get('text', '')}" + (f" [shares {t['blip_caption']}]" if t.get("blip_caption") else ""),
              cv.get(k + "_date_time", "")) for k in ks for t in cv[k]]  # v1 eval_b6 text format
        for qa in c["qa"]:
            loc[f"lc{ci}_{qi}"] = (ci, qa)
            qi += 1
        loc[("T", ci)] = T
    # ---- LongMemEval
    D = json.load(open(os.path.join(V1, "data", "longmemeval", "longmemeval_s_cleaned.json"), encoding="utf-8"))
    by = {e["question_id"]: e for e in D}
    nm = {x["qid"]: x for x in json.load(open(os.path.join(E01H, "near_miss_traps.json"), encoding="utf-8"))}
    # ---- BEAM
    import pyarrow.parquet as pq
    beam = {}
    for sp in ("100K", "500K"):
        for r in pq.read_table(os.path.join(V2, "data", "beam", f"{sp}.parquet"), columns=["conversation_id", "probing_questions", "chat"]).to_pylist():
            p = r["probing_questions"]
            try:
                P = json.loads(p)
            except Exception:
                P = ast.literal_eval(p)
            T = [(t.get("role", ""), str(t.get("content", "")), str(t.get("time_anchor", ""))) for s in r["chat"] for t in s]
            Q = {}
            for typ, xs in P.items():
                for x in xs:
                    Q.setdefault(x["question"], x)
            beam[f"{sp}:{r['conversation_id']}"] = (T, Q)
    hay_cache = {}
    bad = 0
    for k, it in enumerate(sample):
        q = it["q"]
        if it["ds"] == "locomo":
            ci, qa = loc[it["qid"]]
            T = loc[("T", ci)]
            hk = ("loc", ci)
            gold = None if it["trap"] else str(qa.get("answer", ""))
        elif it["ds"] == "lme":
            e = by[it["src"]]
            T = [(t["role"], str(t.get("content", "")), d) for s, d in zip(e["haystack_sessions"], e["haystack_dates"]) for t in s]
            hk = ("lme", it["src"])
            gold = None if it["trap"] else str(e["answer"])
            if it["kind"].startswith("nm-"):
                assert nm[it["qid"]]["question"] == q
        else:
            cid = it["regimes"]["R2"]["cluster"].split("beam:", 1)[1]
            T, Q = beam[cid]
            hk = ("beam", cid)
            x = Q[q]
            gold = None
            if not it["trap"]:
                ru = (x.get("rubric", []) or [""])[0]  # first rubric point only (long multi-point golds defeat token F1)
                mm = re.search(r"should state:?\s*(.+)", ru, re.I)
                gold = mm.group(1).strip() if mm else str(x.get("answer", ""))
        if hk not in hay_cache:
            if len(hay_cache) > 40:
                hay_cache.clear()
            hay_cache[hk] = enc(m, [t[1] for t in T])
        X = hay_cache[hk]
        sims = X @ enc(m, [q])[0]
        top = np.argsort(-sims, kind="stable")[:K_CTX]
        d = float(sims[top[0]])
        if abs(d - it["dense"]) > 1e-3:
            bad += 1
        it["dense_live"] = d
        it["ctx"] = [{"who": T[i][0], "date": T[i][2], "text": cut(T[i][1]), "sim": float(sims[i])} for i in top]
        it["gold"] = gold
        if k % 50 == 0:
            print(k, len(sample), file=sys.stderr, flush=True)
    out = {"n": len(sample), "dense_mismatch": bad, "items": sample}
    json.dump(out, open(os.path.join(HERE, "sample.json"), "w", encoding="utf-8"), ensure_ascii=False)
    print(json.dumps({"n": len(sample), "dense_mismatch": bad}))


if __name__ == "__main__":
    main()
