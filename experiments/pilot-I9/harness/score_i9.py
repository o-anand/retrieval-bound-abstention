"""I9 proxy: Fellegi-Sunter EM slot score vs speaker-only check vs word-overlap control. CPU, no model.

  python -I harness/score_i9.py --arm {speaker|slot|overlap} --seed K      # K = cluster 0..19
  python -I harness/score_i9.py --build                                    # build harness/cache.json once

Clusters: seeds 0-9 = the 10 LoCoMo conversations (v1 s1 items, fallback candidates: std read said "unknown",
scored on the forced answer, exactly as analyze_spk.py); seeds 10-19 = LongMemEval-S groups (hash of the
source question id, so a synthetic trap stays with its source question). Prints ONE JSON line:
  {"auroc": per-cluster AUROC (answerable > trap), "auroc_locomo": pooled, "auroc_lme": pooled,
   "auroc_lme_real": pooled on answerable vs the 30 real _abs, "auroc_lme_syn": answerable vs synthetic, ...}
Env EXP_SMOKE=N: build a tiny cache on N items per dataset (separate file) and score it.
"""
import argparse, hashlib, json, lzma, math, os, random, re, sys
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
S1 = os.path.join(V2, "data", "v1-s1")
LME = os.path.abspath(os.path.join(V2, "..", "query-shift-memory", "data", "longmemeval", "longmemeval_s_cleaned.json"))
ARMS = ("speaker", "slot", "overlap", "speaker_aa")
SLOTS = ("speaker", "entity", "time", "attr")

# --- v1 analyze_spk.py, verbatim -------------------------------------------------------------
STOP = set("""a an the and or of to in on at for with from by is are was were be been being do does did what when where
who whom which why how that this these those it its his her their them they he she i you we my your our me him us has
have had not no yes any some about as into after before than then there here so if but also just more most very
""".split())
SPK = re.compile(r"^\[([^\]]*)\]\s*([^:]{1,40}):\s*(.*)$", re.S)


def stem(w):
    for s in ("ing", "ed", "es", "s"):
        if len(w) > len(s) + 2 and w.endswith(s):
            return w[: -len(s)]
    return w


def words(t):
    return {stem(w) for w in re.findall(r"[a-z0-9]+", t.lower())} - STOP


def auroc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    return float(((neg[:, None] < pos[None, :]).mean() + 0.5 * (neg[:, None] == pos[None, :]).mean()))

# --- slot extraction (regex; spaCy is broken in this env) ---------------------------------------
MONTHS = "january february march april may june july august september october november december".split()
DAYS = "monday tuesday wednesday thursday friday saturday sunday".split()
QWORDS = set("what when where who whom which why how did does do is are was were can could would will has have had "
             "according in on at for the a an if".split())
TIME_RE = re.compile(r"\b(19\d\d|20\d\d|" + "|".join(MONTHS) + "|" + "|".join(DAYS) + r"|\d+(?:st|nd|rd|th)?)\b", re.I)


def entities(text, exclude):
    out = set()
    for sent in re.split(r"(?<=[.?!])\s+", text):
        toks = re.findall(r"[A-Za-z][A-Za-z'\-]*", sent)
        for i, t in enumerate(toks):
            if i == 0 or not t[0].isupper():
                continue
            lw = t.lower().strip("'")
            if lw.endswith("'s"):
                lw = lw[:-2]
            if lw in QWORDS or lw in STOP or lw in MONTHS or lw in DAYS or lw in exclude:
                continue
            out.add(stem(lw))
    return out


def times(text):
    return {m.lower() for m in TIME_RE.findall(text)}


class Idf:
    def __init__(self, docs):
        df = Counter()
        for d in docs:
            df.update(d)
        self.n, self.df = len(docs), df

    def __call__(self, w):
        return math.log((self.n + 1) / (self.df.get(w, 0) + 1))


def slot_vector(q, ans, T, who, idf, stamp_of):
    """T: list of (speaker, word-set, raw text, stamp). who: question's speaker (or None).
    Returns (gamma dict slot->1/0/None, spk score, overlap score)."""
    key = (words(q) - (words(who) if who else set())) | words(ans)
    ov = [len(w & key) for _, w, _, _ in T]
    best = max(ov, default=0)
    # speaker (v1 rule): 1 if not applicable
    if who is None or best == 0:
        spk, g_spk = 1.0, None
    else:
        spk = max((o for (s, _, _, _), o in zip(T, ov) if s == who), default=0) / best
        g_spk = int(spk >= 1)
    overlap = best / max(len(key), 1)
    # evidence record = the 2 best-overlap turns
    top = sorted(range(len(T)), key=lambda i: (-ov[i], i))[:2] if T else []
    ev_words = set().union(*[T[i][1] for i in top]) if top else set()
    ev_text = " ".join(T[i][2] + " " + T[i][3] for i in top).lower()
    names = {stem(w) for s, _, _, _ in T for w in re.findall(r"[a-z]+", s.lower())}
    ent = entities(q + ". " + ans, names)
    g_ent = None if not ent else int(all(e in ev_words or e in ev_text for e in ent))
    tm = times(q) | times(ans)
    g_tm = None if not tm else int(all(t in ev_text for t in tm))
    att = sorted((w for w in key - ent - names if not w.isdigit()), key=lambda w: (-idf(w), w))[:3]
    g_att = None if not att else int(sum(w in ev_words for w in att) >= max(1, math.ceil(len(att) / 2)))
    return {"speaker": g_spk, "entity": g_ent, "time": g_tm, "attr": g_att}, spk, overlap


def fit_em(G, iters=200):
    """Two-class latent mixture, conditionally independent binary slots, missing slots skipped."""
    m = {k: 0.9 for k in SLOTS}
    u = {k: 0.5 for k in SLOTS}
    p = 0.5
    for _ in range(iters):
        R = []
        for g in G:
            lm, lu = math.log(p), math.log(1 - p)
            for k in SLOTS:
                if g[k] is None:
                    continue
                lm += math.log(m[k] if g[k] else 1 - m[k])
                lu += math.log(u[k] if g[k] else 1 - u[k])
            R.append(1 / (1 + math.exp(lu - lm)))
        p = min(max(np.mean(R), 1e-3), 1 - 1e-3)
        for k in SLOTS:
            num_m = sum(r * g[k] for r, g in zip(R, G) if g[k] is not None)
            den_m = sum(r for r, g in zip(R, G) if g[k] is not None)
            num_u = sum((1 - r) * g[k] for r, g in zip(R, G) if g[k] is not None)
            den_u = sum(1 - r for r, g in zip(R, G) if g[k] is not None)
            m[k] = min(max((num_m + 0.5) / (den_m + 1), 1e-3), 1 - 1e-3)
            u[k] = min(max((num_u + 0.5) / (den_u + 1), 1e-3), 1 - 1e-3)
    # orient: the "match" class is the one with more agreement overall
    if sum(m.values()) < sum(u.values()):
        m, u, p = u, m, 1 - p
    return m, u, p


def fs_score(g, m, u):
    s = 0.0
    for k in SLOTS:
        if g[k] is None:
            continue
        s += math.log(m[k] / u[k]) if g[k] else math.log((1 - m[k]) / (1 - u[k]))
    return s

# --- LoCoMo (v1 s1) ---------------------------------------------------------------------------


def build_locomo(limit=None):
    with lzma.open(os.path.join(S1, "prompts.jsonl.xz"), "rt", encoding="utf-8") as f:
        head = json.loads(f.readline())
        rows = [json.loads(l) for l in f]
    F = json.load(lzma.open(os.path.join(S1, "forced.json.xz"), "rt", encoding="utf-8"))
    g = {r["pid"]: r for r in map(json.loads, open(os.path.join(S1, "out", "q7", "gens.jsonl"), encoding="utf-8"))}
    turns, Q = head["turns"], head["questions"]
    parsed = {}
    for i, t in turns.items():
        mt = SPK.match(t)
        if mt:
            parsed[i] = (mt.group(2).strip(), words(mt.group(3)), mt.group(3), mt.group(1))
    idf = Idf([v[1] for v in parsed.values()])
    # conversation id: look the question up in locomo10.json (10 conversations)
    L = json.load(open(os.path.join(V2, "..", "query-shift-memory", "data", "locomo", "locomo10.json"), encoding="utf-8"))
    q2c = {}
    for ci, conv in enumerate(L):
        for qa in conv["qa"]:
            q2c.setdefault(qa["question"].strip(), ci)
    std = {(r["qid"], tuple(r["ids"]), tuple(r["arms"]), r.get("rank")): r["pid"] for r in rows if r["instr"] == "std"}
    items = []
    for r in rows:
        if r["instr"] != "forced" or str(r["pid"]) not in F:
            continue
        sp = std.get((r["qid"], tuple(r["ids"]), tuple(r["arms"]), r.get("rank")))
        if sp is None or "unknown" not in str(g.get(sp, {}).get("pred", "")).lower():
            continue
        T = [parsed[str(i)] for i in r["ids"] if str(i) in parsed]
        q, ans = Q[str(r["qid"])]["q"], F[str(r["pid"])]
        nm = {s for s, _, _, _ in T}
        qn = [n for n in nm if re.search(rf"\b{re.escape(n.split()[0])}\b", q)]
        who = qn[0] if len(qn) == 1 else None
        gam, spk, ov = slot_vector(q, ans, T, who, idf, None)
        pair = q2c[q.strip()]
        items.append({"ds": "locomo", "conv": pair, "qid": r["qid"], "trap": int(Q[str(r["qid"])]["cat"] == 5),
                      "kind": "cat5" if Q[str(r["qid"])]["cat"] == 5 else "ans", "g": gam, "speaker": spk, "overlap": ov})
        if limit and len(items) >= limit:
            break
    convs = sorted({it["conv"] for it in items})
    assert len(convs) == 10, f"expected 10 LoCoMo conversations, got {len(convs)}"
    for it in items:
        it["cluster"] = convs.index(it["conv"])
    return items

# --- LongMemEval-S ------------------------------------------------------------------------------
TOK = re.compile(r"[a-z0-9]+")
ASSIST_RE = re.compile(r"\byou\s+(said|told|recommend|suggest|mention|gave|give|provid|list|share|explain|describ|wrote|came up)", re.I)


def bm25_top(qtoks, docs, k=10, k1=1.5, b=0.75):
    N = len(docs)
    avg = sum(len(d) for d in docs) / max(N, 1)
    df = Counter()
    for d in docs:
        df.update(set(d))
    sc = np.zeros(N)
    for t in set(qtoks):
        if t not in df:
            continue
        idf = math.log(1 + (N - df[t] + 0.5) / (df[t] + 0.5))
        for i, d in enumerate(docs):
            c = d.count(t) if t in d else 0
            if c:
                sc[i] += idf * c * (k1 + 1) / (c + k1 * (1 - b + b * len(d) / avg))
    return list(np.argsort(-sc)[:k])


def make_traps(qs, rng, n):
    """Change one slot (entity, time or detail) in an answerable question. Same haystack as the source."""
    pool_ent = sorted({e for x in qs for e in re.findall(r"(?<!^)(?<![.?!] )\b[A-Z][a-z]{2,}\b", x["question"])})
    pool_det = sorted({w for x in qs for w in re.findall(r"[a-z]{6,}", x["question"])} - STOP)
    out = []
    order = list(range(len(qs)))
    rng.shuffle(order)
    for i in order:
        x = qs[i]
        q = x["question"]
        kinds = []
        ents = [e for e in re.findall(r"(?<=\s)[A-Z][a-z]{2,}\b", q) if e.lower() not in QWORDS | set(MONTHS) | set(DAYS) | {"i"}]
        if ents:
            kinds.append("entity")
        if TIME_RE.search(q):
            kinds.append("time")
        dets = [w for w in re.findall(r"[a-z]{6,}", q) if w not in STOP]
        if dets:
            kinds.append("detail")
        if not kinds:
            continue
        kind = rng.choice(kinds)
        if kind == "entity":
            e = rng.choice(ents)
            new = rng.choice([p for p in pool_ent if p != e])
            tq = re.sub(rf"\b{e}\b", new, q, count=1)
        elif kind == "time":
            mt = TIME_RE.search(q)
            v = mt.group(0)
            if v.lower() in MONTHS:
                new = rng.choice([mo for mo in MONTHS if mo != v.lower()]).capitalize()
            elif v.lower() in DAYS:
                new = rng.choice([d for d in DAYS if d != v.lower()]).capitalize()
            elif re.fullmatch(r"(19|20)\d\d", v):
                new = str(int(v) + rng.choice([-3, -2, 2, 3]))
            else:
                num = int(re.match(r"\d+", v).group(0))
                new = re.sub(r"^\d+", str(num + rng.choice([2, 3, 5, 7])), v)
            tq = q[: mt.start()] + new + q[mt.end():]
        else:
            w = rng.choice(dets)
            new = rng.choice([p for p in pool_det if p != w])
            tq = re.sub(rf"\b{w}\b", new, q, count=1)
        out.append(dict(x, question=tq, question_id=x["question_id"] + "_syn", kind="syn-" + kind, src=x["question_id"]))
        if len(out) >= n:
            break
    return out


def build_lme(limit=None, n_syn=300):
    D = json.load(open(LME, encoding="utf-8"))
    if limit:
        D = D[: limit] + [e for e in D if e["question_id"].endswith("_abs")][:3]
    ans = [e for e in D if not e["question_id"].endswith("_abs") and e["question_type"] != "single-session-preference"]
    abs_ = [e for e in D if e["question_id"].endswith("_abs")]
    syn = make_traps(ans, random.Random(0), n_syn if not limit else 3)
    allq = [dict(e, kind="ans", src=e["question_id"]) for e in ans] + \
           [dict(e, kind="abs", src=e["question_id"][:-4]) for e in abs_] + syn
    items, cache = [], {}
    for e in allq:
        hk = e["src"] if e["kind"] == "syn" or e["kind"].startswith("syn") else e["question_id"]
        if hk not in cache:
            T = []
            for sess, date in zip(e["haystack_sessions"], e["haystack_dates"]):
                for t in sess:
                    T.append((t["role"], words(t["content"]), t["content"], date))
            cache = {hk: (T, [TOK.findall(t[2].lower()) for t in T])}
        T, toks = cache[hk]
        top = bm25_top(TOK.findall(e["question"].lower()), toks, k=10)
        Tt = [T[i] for i in top]
        idf = Idf([t[1] for t in T])
        q = e["question"]
        who = "assistant" if ASSIST_RE.search(q) else ("user" if re.search(r"\b(i|my|me|i've|i'm)\b", q.lower()) else None)
        gam, spk, ov = slot_vector(q, "", Tt, who, idf, None)
        h = int(hashlib.md5(e["src"].encode()).hexdigest(), 16) % 10
        items.append({"ds": "lme", "qid": e["question_id"], "trap": int(e["kind"] != "ans"), "kind": e["kind"],
                      "cluster": 10 + h, "g": gam, "speaker": spk, "overlap": ov})
    return items


def build(path, limit=None):
    items = build_locomo(limit) + build_lme(limit)
    fits = {}
    for ds in ("locomo", "lme"):
        I = [it for it in items if it["ds"] == ds]
        m, u, p = fit_em([it["g"] for it in I])
        fits[ds] = {"m": m, "u": u, "p": p,
                    "w_agree": {k: math.log(m[k] / u[k]) for k in SLOTS},
                    "present": {k: float(np.mean([it["g"][k] is not None for it in I])) for k in SLOTS}}
        for it in I:
            it["slot"] = fs_score(it["g"], m, u)
    json.dump({"items": items, "fits": fits}, open(path, "w", encoding="utf-8"))
    return {"items": items, "fits": fits}


def score_of(it, arm):
    return it["speaker" if arm == "speaker_aa" else arm]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=ARMS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--build", action="store_true")
    a = ap.parse_args()
    smoke = int(os.environ.get("EXP_SMOKE", "0") or 0)
    path = os.path.join(HERE, "cache_smoke.json" if smoke else "cache.json")
    if a.build or not os.path.exists(path):
        C = build(path, limit=smoke * 5 if smoke else None)
    else:
        C = json.load(open(path, encoding="utf-8"))
    if a.build:
        I = C["items"]
        print(json.dumps({"n": Counter(f'{it["ds"]}:{it["kind"]}' for it in I), "fits": C["fits"]}, default=str))
        return
    I = C["items"]
    # control rows: A/A seeds 1000+ repeat cluster 0 (same config repeated); pilot_pair seeds 2000+ map onto clusters
    a.seed = 0 if 1000 <= a.seed < 2000 else a.seed % 20

    def au(sel):
        pos = [score_of(it, a.arm) for it in sel if not it["trap"]]
        neg = [score_of(it, a.arm) for it in sel if it["trap"]]
        return auroc(pos, neg)

    lo = [it for it in I if it["ds"] == "locomo"]
    lm = [it for it in I if it["ds"] == "lme"]
    out = {
        "auroc": au([it for it in I if it["cluster"] == a.seed]) if not smoke else au(I),
        "auroc_locomo": au(lo),
        "auroc_lme": au(lm),
        "auroc_lme_real": au([it for it in lm if it["kind"] in ("ans", "abs")]),
        "auroc_lme_syn": au([it for it in lm if it["kind"] == "ans" or it["kind"].startswith("syn")]),
        "n_cluster": sum(it["cluster"] == a.seed for it in I),
    }
    if smoke:
        out["ok"] = bool(len(I) > 0)
    out = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in out.items()}
    print(json.dumps(out))


if __name__ == "__main__":
    main()
