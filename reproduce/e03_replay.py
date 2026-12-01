"""Run the frozen E03 scoring code without the benchmark text.

The frozen score_e03.load() joins harness/sample.json (questions, retrieved turns, gold answers) with the reader outputs
in raw/reader*.jsonl and scores correctness. Neither file is redistributed. Instead, scores/e03_scored.json holds the
exact output of that frozen load() for both readers and the three correctness thresholds the analysis uses. Importing
this module replaces score_e03.load with a lookup into that table; every other line of the frozen code runs unchanged.

  import e03_replay  # before importing aurc_e03 or any module that does `from score_e03 import load`
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E03 = ROOT / "experiments" / "C02-orthogonal-gate" / "E03-reader-aurc"
sys.path.insert(0, str(E03 / "harness"))
import score_e03  # noqa: E402  (frozen, unmodified)

_TABLE = json.load(open(E03 / "scores" / "e03_scored.json", encoding="utf-8"))["readers"]


def load(f1_min=0.5, rec_min=0.8):
    rows = _TABLE[os.environ.get("READER_FILE", "reader.jsonl")][f"{f1_min}|{rec_min}"]
    return [dict(r) for r in rows]


score_e03.load = load
