"""E01 cache augment + build checks (review-1 M3, M4, M5). Run once with the ~/.vdense python, before any score is read:

  python -I harness/augment_e01.py            # cache.json   (LoCoMo, LME, BEAM 100K/500K)
  python -I harness/augment_e01.py --holdout  # cache_holdout.json (BEAM 1M)

Adds to every item:
  q     = question text (rebuilt in the same order as build_e01.py)
  qonly = SHAM arm (question text only): minus the mean IDF of the question's content words, IDF over all questions of
          the same dataset (no labels, no haystack). A regime where |AUROC(qonly) - .5| > .10 is flagged surface-confounded.
Checks (assert; written to raw/build_checks.json):
  M3  live re-encode of 30 random cached questions and 30 random turns per pipeline vs the cached vectors: max |cos diff| < 1e-3
      (LoCoMo b9, LME b7, I3 syn); LME turns dropped for a missing embedding are counted and reported
  M5  expected item counts per regime, dataset, class and trap kind
"""
import argparse, ast, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_e01 as B  # noqa: E402
s9 = B.s9

EXPECT = {"R1:locomo:ans": 1540, "R1:locomo:trap": 446, "R2:lme:ans": 440, "R2:lme:trap": 30,
          "R2:beam:ans": 440, "R2:beam:trap": 110}
EXPECT_KIND = {"nm-entity": 91, "nm-time": 8, "nm-detail": 99}


def check_pipeline(model, name, texts, cached, rng, out):
    pick = rng.sample(range(len(texts)), min(30, len(texts)))
    live = B.enc(model, [texts[i] for i in pick])
    cv = cached[pick]
    cv = cv / np.linalg.norm(cv, axis=1, keepdims=True)
    d = float(np.max(np.abs(np.sum(live * cv, axis=1) - 1.0)))
    out[name] = {"n": len(pick), "max_abs_1_minus_cos": d, "pass": d < 1e-3}


def lme_texts():
    D = json.load(open(os.path.join(B.V1, "data", "longmemeval", "longmemeval_s_cleaned.json"), encoding="utf-8"))
    ids = np.load(os.path.join(B.V1, "runs", "b7", "emb", "turn_ids.npy"))
    row_of = {int(g): r for r, g in enumerate(ids)}
    sidx, nxt, turn_text, total, dropped = {}, 0, {}, 0, 0
    for e in D:
        for sid, s in zip(e["haystack_session_ids"], e["haystack_sessions"]):
            if sid in sidx:
                continue
            sidx[sid] = nxt
            nxt += len(s)
            for j, t in enumerate(s):
                g = sidx[sid] + j
                total += 1
                if g in row_of:
                    turn_text[row_of[g]] = str(t.get("content", ""))
                else:
                    dropped += 1
    return D, turn_text, total, dropped


def beam_questions(splits):
    Q = []
    for sp in splits:
        for r in B.load_beam(sp):
            p = r["probing_questions"]
            try:
                P = json.loads(p)
            except Exception:
                P = ast.literal_eval(p)
            for typ in B.BEAM_ANS:
                for x in P.get(typ, []):
                    Q.append(x["question"])
            for x in P.get("abstention", []):
                Q.append(x["question"])
    return Q


def add_qonly(items):
    by_ds = {}
    for it in items:
        by_ds.setdefault(it["ds"], []).append(it)
    for ds, M in by_ds.items():
        idf = s9.Idf([s9.words(it["q"]) for it in M])
        for it in M:
            w = [x for x in s9.words(it["q"]) if x not in s9.QWORDS]
            it["qonly"] = -float(np.mean([idf(x) for x in w])) if w else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    path = os.path.join(HERE, "cache_holdout.json" if a.holdout else "cache.json")
    C = json.load(open(path, encoding="utf-8"))
    items = C["items"]
    checks = {"pipelines": {}}
    if a.holdout:
        Q = beam_questions(["1M"])
        assert len(Q) == len(items), (len(Q), len(items))
        for it, q in zip(items, Q):
            it["q"] = q
    else:
        model = B.encoder()
        rng = random.Random(3)
        # LoCoMo (b9 vectors, order = qa order)
        L = json.load(open(os.path.join(B.V1, "data", "locomo", "locomo10.json"), encoding="utf-8"))
        lq = [qa["question"] for c in L for qa in c["qa"]]
        sys.path.insert(0, B.V1)
        import eval_b6 as B6  # v1 row order: turns sorted globally by date (see build_locomo)
        lt = B6.Data(os.path.join(B.V1, "data", "locomo", "locomo10.json")).text
        check_pipeline(model, "locomo_q", lq, np.load(os.path.join(B.V1, "runs", "b9", "emb", "q_emb.npy")), rng, checks["pipelines"])
        check_pipeline(model, "locomo_turn", lt, np.load(os.path.join(B.V1, "runs", "b9", "emb", "turn_emb.npy")), rng, checks["pipelines"])
        # LME (b7) + I3 syn
        D, turn_text, total, dropped = lme_texts()
        rows = sorted(turn_text)
        X = np.load(os.path.join(B.V1, "runs", "b7", "emb", "turn_emb.npy"))
        check_pipeline(model, "lme_q", [e["question"] for e in D], np.load(os.path.join(B.V1, "runs", "b7", "emb", "q_emb.npy")), rng, checks["pipelines"])
        check_pipeline(model, "lme_turn", [turn_text[r] for r in rows], X[rows], rng, checks["pipelines"])
        syn_q = json.load(open(os.path.join(B.I3H, "syn_questions.json"), encoding="utf-8"))
        check_pipeline(model, "lme_syn_q", [q for _, q, _ in syn_q], np.load(os.path.join(B.I3H, "syn_q_emb.npy")), rng, checks["pipelines"])
        checks["lme_turns"] = {"total_unique": total, "dropped_no_embedding": dropped}
        # question text per item
        qtext, k = {}, 0
        for ci, c in enumerate(L):
            for qa in c["qa"]:
                qtext[f"lc{ci}_{k}"] = qa["question"]
                k += 1
        for e in D:
            qtext[e["question_id"]] = e["question"]
        for m in json.load(open(os.path.join(HERE, "near_miss_traps.json"), encoding="utf-8")):
            qtext[m["qid"]] = m["question"]
        for qid, q, _ in syn_q:
            qtext[qid] = q
        bq = beam_questions(["100K", "500K"])
        bi = 0
        for it in items:
            if it["ds"] == "beam":
                it["q"] = bq[bi]
                bi += 1
            else:
                it["q"] = qtext[it["qid"]]
        assert bi == len(bq), (bi, len(bq))
    add_qonly(items)
    cnt, kinds = {}, {}
    for it in items:
        for r in it["regimes"]:
            key = f"{r}:{it['ds']}:{'trap' if it['trap'] else 'ans'}"
            cnt[key] = cnt.get(key, 0) + 1
        kinds[it["kind"]] = kinds.get(it["kind"], 0) + 1
    checks["counts"], checks["kinds"] = cnt, kinds
    if not a.holdout:
        bad = {k: (cnt.get(k), v) for k, v in EXPECT.items() if cnt.get(k) != v}
        bad.update({k: (kinds.get(k), v) for k, v in EXPECT_KIND.items() if kinds.get(k) != v})
        checks["count_mismatch"] = bad
        assert not bad, bad
        assert all(p["pass"] for p in checks["pipelines"].values()), checks["pipelines"]
    json.dump(C, open(path, "w", encoding="utf-8"))
    out = os.path.join(HERE, "..", "raw", "build_checks_holdout.json" if a.holdout else "build_checks.json")
    json.dump(checks, open(out, "w", encoding="utf-8"), indent=1)
    print(json.dumps({"pipelines": {k: round(v["max_abs_1_minus_cos"], 6) for k, v in checks["pipelines"].items()},
                      "lme_turns": checks.get("lme_turns"), "ok": True}))


if __name__ == "__main__":
    main()
