"""Write examples/toy_scores.csv: a small synthetic dataset in the format `python -m rba evaluate` reads.

  python examples/make_toy_data.py
  python -m rba evaluate examples/toy_scores.csv --error error --cluster conversation --trap trap --candidate gate

The toy mimics the paper's mechanism: retrieval often misses the gold turn, the gate only sees retrieval, and the
reader's confidence also reflects whether it can actually answer from what it was given. Synthetic data, not results.
"""
import csv
from pathlib import Path

import numpy as np

rng = np.random.default_rng(7)
rows = []
for conv in range(30):
    for j in range(12):
        trap = rng.random() < 0.3
        hit = (not trap) and rng.random() < 0.5                     # gold turn retrieved
        sim = np.clip(rng.normal(0.55 if hit else 0.45, 0.10), 0, 1)  # top-1 similarity: weakly tied to a hit
        correct = hit and rng.random() < 0.7
        conf = rng.normal(-0.3 if correct else -1.2, 0.5)            # reader log-prob: tied to being right
        rows.append({"question_id": f"c{conv}_q{j}", "conversation": f"c{conv}", "trap": int(trap),
                     "gate": round(float(sim), 4), "reader": round(float(conf), 4), "error": int(not correct)})
out = Path(__file__).with_name("toy_scores.csv")
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(f"wrote {out} ({len(rows)} rows)")
