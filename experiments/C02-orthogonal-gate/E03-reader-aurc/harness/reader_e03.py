"""E03 local reader: Qwen2.5-3B-Instruct, 4-bit nf4, greedy. Run with ~/.vreader python. Resumable.

  python -I harness/reader_e03.py [--limit N]        -> raw/reader.jsonl (one line per question and prompt)

Two prompts per question on the same top-5 turns:
  forced   : must answer with a short phrase (used by every gate arm; the gate decides abstention)
  abstain  : may reply exactly UNANSWERABLE (the prompt-only arm)
Recorded: answer text, mean token log-prob of the answer, and whether it abstained.
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "raw", os.environ.get("READER_FILE", "reader.jsonl"))
MODEL = os.environ.get("READER_MODEL", "Qwen/Qwen2.5-3B-Instruct")

SYS = "You answer questions about a long chat history between people. You see only the most relevant excerpts."
FORCED = ("Excerpts from the chat history:\n{ctx}\n\nQuestion: {q}\n"
          "Answer with a short phrase (a few words). Give your best answer even if you are unsure.\nAnswer:")
ABSTAIN = ("Excerpts from the chat history:\n{ctx}\n\nQuestion: {q}\n"
           "Answer with a short phrase (a few words). If the excerpts do not contain the information needed, "
           "or the question assumes something the excerpts do not support, reply exactly: UNANSWERABLE\nAnswer:")


def ctx_text(it):
    return "\n".join(f"[{i + 1}] ({c['date']}) {c['who']}: {c['text']}" for i, c in enumerate(it["ctx"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--main-only", action="store_true", help="skip BEAM (the 350-question main pool)")
    a = ap.parse_args()
    os.environ.setdefault("HF_HOME", os.path.join(sys.prefix, "hf"))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    S = json.load(open(os.path.join(HERE, "sample.json"), encoding="utf-8"))["items"]
    if a.main_only:
        S = [it for it in S if it["ds"] != "beam"]
    done = set()
    if os.path.exists(OUT):
        for line in open(OUT, encoding="utf-8"):
            r = json.loads(line)
            done.add((r["qid"], r["prompt"]))
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(MODEL)
    llm = AutoModelForCausalLM.from_pretrained(MODEL, device_map="cuda:0", quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
    llm.eval()
    print(f"loaded in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    jobs = [(it, p) for it in S for p in ("forced", "abstain") if (it["qid"], p) not in done]
    if a.limit:
        jobs = jobs[: a.limit]
    f = open(OUT, "a", encoding="utf-8")
    for n, (it, p) in enumerate(jobs):
        u = (FORCED if p == "forced" else ABSTAIN).format(ctx=ctx_text(it), q=it["q"])
        text = tok.apply_chat_template([{"role": "system", "content": SYS}, {"role": "user", "content": u}],
                                       tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            out = llm.generate(**enc, max_new_tokens=32, do_sample=False, output_scores=True, return_dict_in_generate=True,
                               pad_token_id=tok.eos_token_id)
        gen = out.sequences[0, enc["input_ids"].shape[1]:]
        lp = []
        for t, sc in zip(gen.tolist(), out.scores):
            if t == tok.eos_token_id:
                break
            lp.append(float(torch.log_softmax(sc[0].float(), -1)[t]))
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        f.write(json.dumps({"qid": it["qid"], "prompt": p, "answer": ans, "mean_lp": sum(lp) / max(len(lp), 1),
                            "n_tok": len(lp), "abstained": "UNANSWERABLE" in ans.upper(), "in_tokens": int(enc["input_ids"].shape[1])},
                           ensure_ascii=False) + "\n")
        f.flush()
        if n % 25 == 0:
            print(f"{n}/{len(jobs)} {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    print(json.dumps({"done": len(jobs), "seconds": round(time.time() - t0)}))


if __name__ == "__main__":
    main()
