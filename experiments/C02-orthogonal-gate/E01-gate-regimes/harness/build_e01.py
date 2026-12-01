"""E01 cache builder. Run with the ~/.vdense python (sentence-transformers, pyarrow):

  python -I harness/build_e01.py            # LoCoMo + LongMemEval-S + BEAM 100K/500K -> harness/cache.json
  python -I harness/build_e01.py --holdout  # BEAM 1M only -> harness/cache_holdout.json (confirmation step only)

Per question (no reader, no labels used in scoring):
  dense = raw MiniLM-L6 cosine of the question with the best turn of its own haystack
  spk   = v1 speaker rule (score_i9.slot_vector, question-only: ans = "") over the dense top-10 turns
  rmp   = dense - mean(top-1 cosine of the same question on 10 foreign haystacks of the same dataset)  [ALIEN arm]
R3a traps: one same-haystack near-miss per LME knowledge-update / temporal-reasoning answerable. One slot of the question
(entity, else time, else detail word) is replaced by a word taken from the 5 non-evidence turns most similar to the
question, and absent from every evidence session.
"""
import argparse, ast, hashlib, json, os, random, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
V1 = os.path.abspath(os.path.join(V2, "..", "query-shift-memory"))
I9H = os.path.join(V2, "experiments", "001-queryshift-v2-proxy-I9", "harness")
I3H = os.path.join(V2, "experiments", "001-queryshift-v2-proxy-I3", "harness")
sys.path.insert(0, I9H)
import score_i9 as s9  # noqa: E402  (slot_vector, words, Idf, ASSIST_RE, TIME_RE, MONTHS, DAYS, QWORDS, STOP)

K_TOP, K_FOREIGN = 10, 10
BEAM_ANS = ("information_extraction", "knowledge_update", "temporal_reasoning", "multi_session_reasoning")


def h10(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % 10


def encoder():
    os.environ.setdefault("HF_HOME", os.path.join(sys.prefix, "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")


def enc(model, texts):
    return model.encode(texts, batch_size=64, normalize_embeddings=True, show_progress_bar=False).astype(np.float32)


def who_lme(q):
    return "assistant" if s9.ASSIST_RE.search(q) else ("user" if re.search(r"\b(i|my|me|i've|i'm)\b", q.lower()) else None)


def spk_score(q, T, who, idf):
    _, spk, _ = s9.slot_vector(q, "", T, who, idf, None)
    return float(spk)


def topk(sims, k):
    k = min(k, len(sims))
    idx = np.argpartition(-sims, k - 1)[:k]
    return idx[np.argsort(-sims[idx], kind="stable")]


# ---------------- LoCoMo (R1) ----------------
def build_locomo():
    L = json.load(open(os.path.join(V1, "data", "locomo", "locomo10.json"), encoding="utf-8"))
    X = np.load(os.path.join(V1, "runs", "b9", "emb", "turn_emb.npy")).astype(np.float32)
    Qe = np.load(os.path.join(V1, "runs", "b9", "emb", "q_emb.npy")).astype(np.float32)
    # v1 (eval_b6.Data) sorts every turn globally by (date, conv, session, turn) before encoding, so the b9 rows are
    # NOT contiguous per conversation in file order. Map each turn through v1's own (conv, dia_id) -> row index.
    sys.path.insert(0, V1)
    import eval_b6 as B6  # noqa: E402
    V1D = B6.Data(os.path.join(V1, "data", "locomo", "locomo10.json"))
    convs, ti = [], 0
    for ci, c in enumerate(L):
        cv = c["conversation"]
        ks = sorted([k for k in cv if re.fullmatch(r"session_\d+", k)], key=lambda k: int(k.split("_")[1]))
        T = []
        for k in ks:
            for t in cv[k]:
                txt = t.get("text", "")
                T.append((t["speaker"], s9.words(txt), txt, cv.get(k + "_date_time", "")))
        rows = np.array([V1D.dia[(ci, str(t.get("dia_id", "")))] for k in ks for t in cv[k]])
        assert len(rows) == len(T)
        convs.append({"T": T, "rows": rows, "names": [cv["speaker_a"], cv["speaker_b"]],
                      "idf": s9.Idf([t[1] for t in T])})
        ti += len(T)
    assert ti == len(X) and len(np.unique(np.concatenate([c["rows"] for c in convs]))) == len(X)
    items, qi = [], 0
    for ci, c in enumerate(L):
        C = convs[ci]
        Xc = X[C["rows"]]
        for qa in c["qa"]:
            q, qv = qa["question"], Qe[qi]
            qi += 1
            sims = Xc @ qv
            top = topk(sims, K_TOP)
            nm = [n for n in C["names"] if re.search(rf"\b{re.escape(n.split()[0])}\b", q)]
            who = nm[0] if len(nm) == 1 else None
            spk = spk_score(q, [C["T"][i] for i in top], who, C["idf"])
            foreign = [float((X[convs[j]["rows"]] @ qv).max()) for j in range(len(L)) if j != ci]
            d = float(sims.max())
            items.append({"ds": "locomo", "qid": f"lc{ci}_{qi - 1}", "kind": "cat5" if qa["category"] == 5 else f"cat{qa['category']}",
                          "trap": int(qa["category"] == 5), "cat": qa["category"], "who": who,
                          "dense": d, "spk": spk, "rmp": d - float(np.mean(foreign)),
                          "regimes": {"R1": {"unit": ci, "cluster": f"lc{ci}"}}})
    assert qi == len(Qe)
    return items


# ---------------- LongMemEval-S (R2 + R3) ----------------
def entity_tokens(text):
    out = []
    for sent in re.split(r"(?<=[.?!])\s+", text):
        toks = re.findall(r"[A-Za-z][A-Za-z\-]+", sent)
        for i, t in enumerate(toks):
            if i == 0 or not t[0].isupper() or len(t) < 3:
                continue
            lw = t.lower()
            if lw in s9.QWORDS or lw in s9.STOP or lw in s9.MONTHS or lw in s9.DAYS or lw in ("i", "i'm", "i've"):
                continue
            out.append(t)
    return out


def make_near_miss(e, texts, sess, sims, rng):
    """Same-haystack near-miss: swap one question slot for a word from similar non-evidence turns."""
    q = e["question"]
    ev = set(e["answer_session_ids"])
    ev_text = " ".join(t for t, s in zip(texts, sess) if s in ev).lower()
    non = [i for i in np.argsort(-sims, kind="stable") if sess[i] not in ev][:5]
    near = " ".join(texts[i] for i in non)
    qents = [w for w in entity_tokens(q) if w.lower() in q.lower()]
    cand_ent = [w for w in dict.fromkeys(entity_tokens(near)) if w.lower() not in ev_text and w.lower() not in q.lower()]
    if qents and cand_ent:
        old, new = rng.choice(qents), rng.choice(cand_ent)
        return re.sub(rf"\b{re.escape(old)}\b", new, q, count=1), "nm-entity", old, new
    mt = s9.TIME_RE.search(q)
    if mt and mt.group(0).lower() in s9.MONTHS + s9.DAYS:
        v = mt.group(0).lower()
        pool = [m for m in (s9.MONTHS if v in s9.MONTHS else s9.DAYS) if m != v and m not in ev_text]
        if pool:
            new = rng.choice(pool).capitalize()
            return q[: mt.start()] + new + q[mt.end():], "nm-time", mt.group(0), new
    qw = [w for w in re.findall(r"[a-z]{5,}", q) if w not in s9.STOP and w not in s9.QWORDS]
    cand = [w for w in dict.fromkeys(re.findall(r"[a-z]{5,}", near.lower()))
            if w not in s9.STOP and w not in ev_text and w not in q.lower()]
    if qw and cand:
        old, new = rng.choice(qw), rng.choice(cand)
        return re.sub(rf"\b{re.escape(old)}\b", new, q, count=1), "nm-detail", old, new
    return None


def build_lme(model):
    D = json.load(open(os.path.join(V1, "data", "longmemeval", "longmemeval_s_cleaned.json"), encoding="utf-8"))
    X = np.load(os.path.join(V1, "runs", "b7", "emb", "turn_emb.npy")).astype(np.float32)
    ids = np.load(os.path.join(V1, "runs", "b7", "emb", "turn_ids.npy"))
    row_of = {int(g): r for r, g in enumerate(ids)}
    Qe = np.load(os.path.join(V1, "runs", "b7", "emb", "q_emb.npy")).astype(np.float32)
    syn_q = json.load(open(os.path.join(I3H, "syn_questions.json"), encoding="utf-8"))
    Se = np.load(os.path.join(I3H, "syn_q_emb.npy")).astype(np.float32)
    C9 = json.load(open(os.path.join(I3H, "i9_cache.json"), encoding="utf-8"))
    syn_kind = {it["qid"]: it["kind"] for it in C9["items"] if it["ds"] == "lme"}
    by_qid = {e["question_id"]: e for e in D}
    # v1 b7 encoded only the sessions its sampled streams needed: the _abs haystacks were ~32% covered while every
    # answerable haystack was 100% covered (review-1 M3 check). Encode every missing turn live (same pipeline, |1-cos|
    # < 1e-4 vs cached) so dense top-1 is taken over the FULL haystack for every class.
    seen, nxt, miss = {}, 0, []
    for e in D:
        for sid, s in zip(e["haystack_session_ids"], e["haystack_sessions"]):
            if sid in seen:
                continue
            seen[sid] = nxt
            miss += [(nxt + j, str(t.get("content", ""))) for j, t in enumerate(s) if nxt + j not in row_of]
            nxt += len(s)
    if miss:
        print(f"lme: encoding {len(miss)} turns missing from v1 b7", file=sys.stderr)
        Xm = enc(model, [t for _, t in miss])
        for k, (g, _) in enumerate(miss):
            row_of[g] = len(X) + k
        X = np.concatenate([X, Xm])
    # haystacks
    sidx, nxt, H = {}, 0, []
    for e in D:
        gids, sess, texts, T = [], [], [], []
        for sid, s, date in zip(e["haystack_session_ids"], e["haystack_sessions"], e["haystack_dates"]):
            if sid not in sidx:
                sidx[sid] = nxt
                nxt += len(s)
            for j, t in enumerate(s):
                g = sidx[sid] + j
                if g in row_of:
                    gids.append(row_of[g])
                    sess.append(sid)
                    texts.append(str(t.get("content", "")))
                    T.append((t["role"], s9.words(texts[-1]), texts[-1], date))
        H.append({"rows": np.array(gids), "sess": sess, "texts": texts, "T": T, "idf": s9.Idf([t[1] for t in T])})
    qpos = {e["question_id"]: i for i, e in enumerate(D)}
    # R3a near-miss traps (generated before any scoring; one per KU/TR answerable)
    rng = random.Random(11)
    jobs = []  # (qid, question, src_qid, kind, vec or None)
    nm_meta = []
    for i, e in enumerate(D):
        jobs.append((e["question_id"], e["question"], e["question_id"], "abs" if e["question_id"].endswith("_abs") else "ans", Qe[i]))
    for i, e in enumerate(D):
        if e["question_id"].endswith("_abs") or e["question_type"] not in ("knowledge-update", "temporal-reasoning"):
            continue
        Hh = H[i]
        sims = X[Hh["rows"]] @ Qe[i]
        r = make_near_miss(e, Hh["texts"], Hh["sess"], sims, rng)
        if r:
            tq, kind, old, new = r
            nm_meta.append({"qid": e["question_id"] + "_nm", "question": tq, "src": e["question_id"], "kind": kind,
                            "old": old, "new": new, "orig": e["question"], "answer": str(e["answer"])})
    NMe = enc(model, [m["question"] for m in nm_meta]) if nm_meta else np.zeros((0, 384), np.float32)
    for m, v in zip(nm_meta, NMe):
        jobs.append((m["qid"], m["question"], m["src"], m["kind"], v))
    for j, (qid, q, src) in enumerate(syn_q):
        jobs.append((qid, q, src, syn_kind.get(qid, "syn"), Se[j]))
    # foreign haystacks for rmp: 10 other source questions, fixed by hash
    srcs = [e["question_id"] for e in D]
    items = []
    for qid, q, src, kind, qv in jobs:
        e = by_qid[src]
        i = qpos[src]
        Hh = H[i]
        sims = X[Hh["rows"]] @ qv
        top = topk(sims, K_TOP)
        spk = spk_score(q, [Hh["T"][t] for t in top], who_lme(q), Hh["idf"])
        fr = random.Random(int(hashlib.md5(src.encode()).hexdigest(), 16))
        fq = fr.sample([s for s in srcs if s != src and s.replace("_abs", "") != src.replace("_abs", "")], K_FOREIGN)
        foreign = [float((X[H[qpos[f]]["rows"]] @ qv).max()) for f in fq]
        d = float(sims.max())
        qt = e["question_type"]
        base_src = src.replace("_abs", "")
        it = {"ds": "lme", "qid": qid, "src": src, "kind": kind, "qtype": qt, "trap": int(kind != "ans"),
              "dense": d, "spk": spk, "rmp": d - float(np.mean(foreign)), "who": who_lme(q), "regimes": {}}
        clus = f"lme:{base_src}"
        if kind in ("ans", "abs") and qt != "single-session-preference":
            it["regimes"]["R2"] = {"unit": 10 + h10(base_src), "cluster": clus}
        ku_tr = qt in ("knowledge-update", "temporal-reasoning") and not src.endswith("_abs")
        if ku_tr and (kind == "ans" or kind.startswith("nm-") or kind.startswith("syn")):
            it["regimes"]["R3"] = {"unit": 30 + h10(base_src), "cluster": clus}
        items.append(it)
    return items, nm_meta


# ---------------- BEAM (R2) ----------------
def load_beam(split):
    import pyarrow.parquet as pq
    return pq.read_table(os.path.join(V2, "data", "beam", f"{split}.parquet"),
                         columns=["conversation_id", "probing_questions", "chat"]).to_pylist()


def build_beam(model, splits, unit_base):
    convs = []
    for sp in splits:
        for r in load_beam(sp):
            p = r["probing_questions"]
            try:
                P = json.loads(p)
            except Exception:
                P = ast.literal_eval(p)
            T, texts = [], []
            for sess in r["chat"]:
                for t in sess:
                    txt = str(t.get("content", ""))
                    texts.append(txt)
                    T.append((t.get("role", ""), s9.words(txt), txt, str(t.get("time_anchor", ""))))
            Q = []
            for typ in BEAM_ANS:
                for x in P.get(typ, []):
                    Q.append((x["question"], typ, 0, None))
            for x in P.get("abstention", []):
                Q.append((x["question"], "abstention", 1, x.get("abstention_type")))
            convs.append({"cid": f"{sp}:{r['conversation_id']}", "texts": texts, "T": T, "Q": Q})
    print(f"BEAM {splits}: {len(convs)} conversations, {sum(len(c['texts']) for c in convs)} turns", file=sys.stderr)
    for c in convs:
        c["X"] = enc(model, c["texts"])
        c["Qe"] = enc(model, [q for q, _, _, _ in c["Q"]])
        c["idf"] = s9.Idf([t[1] for t in c["T"]])
        c["tlen"] = float(np.mean([len(t.split()) for t in c["texts"]]))
    items = []
    for ci, c in enumerate(convs):
        fr = random.Random(int(hashlib.md5(c["cid"].encode()).hexdigest(), 16))
        fq = fr.sample([j for j in range(len(convs)) if j != ci], min(K_FOREIGN, len(convs) - 1))
        for (q, typ, trap, atype), qv in zip(c["Q"], c["Qe"]):
            sims = c["X"] @ qv
            top = topk(sims, K_TOP)
            spk = spk_score(q, [c["T"][t] for t in top], who_lme(q), c["idf"])
            foreign = [float((convs[j]["X"] @ qv).max()) for j in fq]
            d = float(sims.max())
            items.append({"ds": "beam", "qid": f"{c['cid']}:{len(items)}", "kind": "abs" if trap else "ans", "qtype": typ,
                          "abs_type": atype, "trap": trap, "dense": d, "spk": spk, "rmp": d - float(np.mean(foreign)),
                          "who": who_lme(q), "split": c["cid"].split(":")[0],
                          "regimes": {"R2": {"unit": unit_base + ci % 10, "cluster": f"beam:{c['cid']}"}}})
    return items, {c["cid"]: c["tlen"] for c in convs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", action="store_true")
    ap.add_argument("--only-locomo", action="store_true", help="rebuild only the LoCoMo items of cache.json")
    ap.add_argument("--only-lme", action="store_true", help="rebuild only the LongMemEval items of cache.json")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if a.only_locomo or a.only_lme:
        model = None
    else:
        model = encoder()
    if a.holdout and not (a.only_locomo or a.only_lme):
        items, tlen = build_beam(model, ["1M"], 100)
        json.dump({"items": items, "beam_turn_words": tlen}, open(os.path.join(HERE, "cache_holdout.json"), "w", encoding="utf-8"))
        print(json.dumps({"n": len(items), "traps": sum(it["trap"] for it in items)}))
        return
    lc = build_locomo()
    print(f"locomo {len(lc)}", file=sys.stderr)
    if a.only_locomo:
        p = os.path.join(HERE, "cache.json")
        C = json.load(open(p, encoding="utf-8"))
        C["items"] = lc + [it for it in C["items"] if it["ds"] != "locomo"]
        json.dump(C, open(p, "w", encoding="utf-8"))
        print(json.dumps({"n": len(C["items"]), "locomo": len(lc), "locomo_traps": sum(it["trap"] for it in lc)}))
        return
    if a.only_lme:
        lm, nm_meta = build_lme(encoder())
        p = os.path.join(HERE, "cache.json")
        C = json.load(open(p, encoding="utf-8"))
        C["items"] = [it for it in C["items"] if it["ds"] == "locomo"] + lm + [it for it in C["items"] if it["ds"] == "beam"]
        json.dump(C, open(p, "w", encoding="utf-8"))
        json.dump(nm_meta, open(os.path.join(HERE, "near_miss_traps.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
        print(json.dumps({"n": len(C["items"]), "lme": len(lm), "near_miss": len(nm_meta)}))
        return
    lm, nm_meta = build_lme(model)
    print(f"lme {len(lm)} (near-miss {len(nm_meta)})", file=sys.stderr)
    bm, tlen = build_beam(model, ["100K", "500K"], 20)
    items = lc + lm + bm
    json.dump({"items": items, "beam_turn_words": tlen}, open(os.path.join(HERE, "cache.json"), "w", encoding="utf-8"))
    json.dump(nm_meta, open(os.path.join(HERE, "near_miss_traps.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    cnt = {}
    for it in items:
        for r in it["regimes"]:
            k = f"{r}:{it['ds']}:{'trap' if it['trap'] else 'ans'}"
            cnt[k] = cnt.get(k, 0) + 1
    print(json.dumps({"n": len(items), "counts": cnt}))


if __name__ == "__main__":
    main()
