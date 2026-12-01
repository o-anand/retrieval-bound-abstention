"""The rba library must reproduce the frozen, pre-registered analysis code of the paper exactly."""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

import rba
from paper_table2 import load_policies

ROOT = Path(__file__).resolve().parents[1]
E03 = ROOT / "experiments/C02-orthogonal-gate/E03-reader-aurc"
E01 = ROOT / "experiments/C02-orthogonal-gate/E01-gate-regimes"
FROZEN_ARM = {"prompt-only": "prompt", "dense floor": "dense", "speaker": "speaker", "product": "product", "cascade": "cascade"}
READERS = [("reader.jsonl", "aurc.json"), ("reader_q7.jsonl", "aurc_q7.json")]


@pytest.fixture(scope="module")
def frozen():
    sys.path.insert(0, str(ROOT / "reproduce"))
    import e03_replay  # noqa: F401  (swaps the frozen loader for the released text-free table)
    import aurc_e03
    import score_e03
    return score_e03, aurc_e03


@pytest.mark.parametrize("reader,ref", READERS)
def test_point_aurc_matches_frozen(frozen, reader, ref):
    score_e03, _ = frozen
    os.environ["READER_FILE"] = reader
    Q = [q for q in score_e03.load() if q["ds"] != "beam"]
    P, _, h = load_policies(reader)
    published = json.load(open(E03 / "raw" / ref, encoding="utf-8"))["strata"]["main"]["aurc"]
    for name, arm in FROZEN_ARM.items():
        mine = rba.aurc(*P[name], tiebreak=h)
        assert mine == pytest.approx(score_e03.aurc(score_e03.order_and_err(Q, arm)), abs=1e-12)
        assert mine == pytest.approx(published[arm], abs=1e-12)


@pytest.mark.parametrize("reader", [r for r, _ in READERS])
def test_bootstrap_matches_frozen(frozen, reader):
    score_e03, aurc_e03 = frozen
    os.environ["READER_FILE"] = reader
    Q = [q for q in score_e03.load() if q["ds"] != "beam"]
    P, clusters, h = load_policies(reader)
    theirs, _ = aurc_e03.boot(Q, list(FROZEN_ARM.values()), np.random.default_rng(0), 100)
    mine = rba.bootstrap_aurc(P, clusters, B=100, seed=0, tiebreak=h)
    for name, arm in FROZEN_ARM.items():
        np.testing.assert_allclose(mine[name], theirs[arm], rtol=0, atol=1e-12)


def test_preregistered_verdicts_3b():
    """Full B = 2000 run: same CIs, Holm p-values and verdicts as the published E03 result."""
    P, clusters, h = load_policies("reader.jsonl")
    res = rba.evaluate(P, clusters, "cascade", ["prompt-only", "dense floor", "speaker", "product"], B=2000, seed=0, tiebreak=h)
    pub = json.load(open(E03 / "raw" / "aurc.json", encoding="utf-8"))
    for name, arm in FROZEN_ARM.items():
        if name == "cascade":
            continue
        d, r = pub["strata"]["main"]["diff"][f"cascade-{arm}"], res["vs"][name]
        assert r["diff"] == pytest.approx(d["diff"], abs=1e-12)
        assert r["ci"] == pytest.approx(d["ci"], abs=1e-12)
        assert r["p"] == pytest.approx(d["p"], abs=1e-12)
        assert r["p_holm"] == pytest.approx(pub["decision"]["holm_p"][arm], abs=1e-12)
        assert r["verdict"] == pub["decision"]["vs"][arm]
    assert res["vs"]["prompt-only"]["verdict"] == "LOSE"  # the paper's headline result


def test_auroc_matches_frozen():
    sys.path.insert(0, str(E01 / "harness"))
    import score_e01
    rng = np.random.default_rng(0)
    for _ in range(20):
        pos, neg = rng.normal(size=rng.integers(1, 50)).round(1), rng.normal(size=rng.integers(1, 50)).round(1)
        assert rba.auroc(pos, neg) == score_e01.auroc(pos, neg)
