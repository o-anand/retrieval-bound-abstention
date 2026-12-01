"""Rebuild the paper's pre-registered E03 result (Table 2) with the rba library alone.

  python examples/paper_table2.py            # both readers, B = 2000 (about a minute)
  python examples/paper_table2.py --B 200    # faster, CIs slightly different

Input is the released text-free score table (one row per question: reader outputs already scored, gate scores, the
leave-one-unit-out dense floor, cluster). The numbers equal the frozen analysis in
experiments/C02-orthogonal-gate/E03-reader-aurc/raw/aurc*.json.
"""
import argparse, json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import rba  # noqa: E402

TABLE = ROOT / "experiments/C02-orthogonal-gate/E03-reader-aurc/scores/e03_scored.json"
READERS = {"reader.jsonl": "Qwen2.5-3B", "reader_q7.jsonl": "Qwen2.5-7B"}


def load_policies(reader="reader.jsonl", f1_min=0.5, rec_min=0.8, main_only=True):
    """Per-question policies {name: (scores, errors)}, clusters and the shared tie-break key from the released table."""
    rows = json.load(open(TABLE, encoding="utf-8"))["readers"][reader][f"{f1_min}|{rec_min}"]
    if main_only:  # BEAM is reported separately (its traps are partly separable from the question wording alone)
        rows = [r for r in rows if r["ds"] != "beam"]
    col = lambda k: np.array([np.nan if r[k] is None else r[k] for r in rows], dtype=float)  # noqa: E731
    err = col("err_forced")
    policies = {
        "prompt-only": rba.reader_abstention(col("abstained"), col("lp_abstain"), col("lp_forced"),
                                             col("err_abstain_ans"), err),
        "dense floor": (col("dense"), err),
        "speaker": (col("spk"), err),
        "product": (rba.product(col("spk"), col("dense")), err),
        "cascade": (rba.cascade(col("dense"), col("spk"), col("tau")), err),
    }
    return policies, [r["cluster"] for r in rows], col("h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    for reader, name in READERS.items():
        P, clusters, h = load_policies(reader)
        res = rba.evaluate(P, clusters, candidate="cascade", baselines=["prompt-only", "dense floor", "speaker", "product"],
                           B=a.B, seed=0, tiebreak=h)
        print(f"\n{name} reader: {res['n']} questions, {res['clusters']} clusters. Cascade minus baseline (AURC):")
        for b, r in res["vs"].items():
            print(f"  {b:<12} AURC {res['aurc'][b]:.3f}   diff {r['diff']:+.3f} [{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}]"
                  f"   p_holm {'<.001' if r['p_holm'] < 0.001 else format(r['p_holm'], '.3f')}   {r['verdict']}")
        print(f"  {'cascade':<12} AURC {res['aurc']['cascade']:.3f}")


if __name__ == "__main__":
    main()
