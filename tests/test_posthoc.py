"""POST-HOC checks (paper, Section 5): point estimates in results/ must follow from the released tables.

The bootstrap CIs are re-checked end to end by reproduce/run_all.py; these tests only recompute the point estimates,
so they run in seconds.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
READERS = [("reader.jsonl", "qwen2.5-3b"), ("reader_q7.jsonl", "qwen2.5-7b")]


@pytest.fixture(scope="module")
def mods():
    sys.path.insert(0, str(ROOT / "reproduce"))
    import e03_replay  # noqa: F401
    import posthoc_lp_split
    import posthoc_robustness
    return e03_replay, posthoc_lp_split, posthoc_robustness


def _pool(e03_replay, reader):
    os.environ["READER_FILE"] = reader
    return [q for q in e03_replay.load() if q["ds"] != "beam"]


@pytest.mark.parametrize("reader,tag", READERS)
def test_answer_fixed_control(mods, reader, tag):
    e03_replay, split, _ = mods
    from score_e03 import aurc, order_and_err
    Q = _pool(e03_replay, reader)
    res = json.load(open(ROOT / "results/posthoc_lp_split.json", encoding="utf-8"))["readers"][tag]
    ctrl = aurc(split.order(Q, "prompt_order_forced_ans"))
    assert ctrl == pytest.approx(res["aurc"]["prompt_order_forced_ans"], abs=1e-12)
    # same ordering as the frozen prompt arm: with identical answers on non-refused questions the AURCs coincide
    nr = [q for q in Q if not q["abstained"]]
    if all(q["err_forced"] == q["err_abstain_ans"] for q in nr):
        assert ctrl == pytest.approx(aurc(order_and_err(Q, "prompt")), abs=1e-12)
    assert res["non_refused"]["n"] == len(nr)
    d = res["diff"]["prompt_order_forced_ans-cascade"]
    assert d["diff"] < 0 and d["ci"][1] < 0  # ordering alone beats the cascade on identical answers


@pytest.mark.parametrize("reader,tag", READERS)
def test_robustness_point_estimates(mods, reader, tag):
    e03_replay, _, rob = mods
    Q = _pool(e03_replay, reader)
    res = json.load(open(ROOT / "results/posthoc_robustness.json", encoding="utf-8"))["readers"][tag]
    r = rob.risks(Q)
    for c in rob.COVERAGES:
        f = res["fixed_coverage"][f"{c:.2f}"]
        for a in rob.ARMS:
            assert r[a][c] == pytest.approx(f["risk"][a], abs=1e-12)
        assert f["prompt-cascade"] <= f["ci"][1] + 1e-12 and f["ci"][0] <= f["prompt-cascade"] + 1e-12
    loco = res["leave_one_conversation_out"]
    assert loco["n_conversations"] == 10 and loco["sign_flips"] == 0


def test_risk_at():
    from posthoc_robustness import risk_at
    e = np.array([0, 0, 1, 1], float)
    assert risk_at(e, 0.5) == 0.0 and risk_at(e, 0.75) == pytest.approx(1 / 3) and risk_at(e, 0.01) == 0.0
