# Abstain at the Reader, Not the Retriever

**Selective Prediction in Conversational-Memory QA Is Retrieval-Bound**
Om Anand · Preprint, December 2026

[![Paper](https://img.shields.io/badge/paper-PDF-8B2635)](paper/paper.pdf)
[![Code: MIT](https://img.shields.io/badge/code-MIT-4A5568)](LICENSE)
[![Paper & data: CC BY 4.0](https://img.shields.io/badge/paper%20%26%20data-CC%20BY%204.0-4A5568)](LICENSE-CC-BY-4.0.md)
[![Frozen: c02-freeze-2026-12-01](https://img.shields.io/badge/frozen-c02--freeze--2026--12--01-2D3748)](preregistration/README.md)

A memory-augmented assistant should decline questions its memory cannot answer. A common design scores the
retrieved context **before** the reader runs (top-1 similarity, a speaker check) and abstains when the score is low.
In a pre-registered study on LoCoMo, LongMemEval and BEAM, with a MiniLM retriever and Qwen2.5-3B/7B readers, that
design loses to simply letting the **reader** decline. Whether this holds with stronger retrievers or readers is open.

<p align="center">
  <img src="paper/figures/F3_risk_coverage.png" width="92%" alt="Risk-coverage curves for both readers: prompt-only reader abstention lies below every retrieval-side gate.">
</p>
<p align="center"><sub>Selective risk vs. coverage on 350 questions (150 traps); lower is better. The reader's own
abstention ordering (red) beats every retrieval-side gate with both readers (paper, Fig. 5).</sub></p>

## Reproducing the paper

Everything runs on a CPU. No GPU and no benchmark download are needed.

```bash
git clone https://github.com/o-anand/retrieval-bound-abstention
cd retrieval-bound-abstention
pip install -r requirements.txt -e ".[dev]"

python -I reproduce/run_all.py --figures   # all experiments + post-hoc checks + figures, ~15 min
sha256sum -c SHA256SUMS                    # file integrity
pytest                                     # unit tests + exact equality with the frozen analysis code
```

`run_all.py` runs the frozen experiment code unchanged and compares every output with the committed JSONs
(tolerance 1e-9). It ends with `ALL REPRODUCED` and exit code 0. Use `--quick` for the E03 verdicts and post-hoc
checks only (a few minutes). To rebuild the PDF: `cd paper && tectonic paper.tex`.

## Using `rba` on custom scores

`rba` is the evaluation used in the paper: risk-coverage, AURC, AUROC, a paired cluster bootstrap, Holm correction
and the pre-registered decision rule. Give it one score per question per policy (higher = answer first) and a 0/1
error per question:

```python
import numpy as np
import rba

d = np.genfromtxt("examples/toy_scores.csv", delimiter=",", names=True, dtype=None, encoding="utf-8")
policies = {"gate": (d["gate"], d["error"]), "reader": (d["reader"], d["error"])}

res = rba.evaluate(policies, clusters=d["conversation"], candidate="gate", B=2000, seed=0)
print(res["aurc"])                     # gate 0.587, reader 0.469: lower is better
print(res["vs"]["reader"]["verdict"])  # 'LOSE': the gate is the worse abstention policy
print(rba.auroc(d["gate"][d["trap"] == 0], d["gate"][d["trap"] == 1]))  # 0.709: yet it separates traps better
```

The same from the shell: `python -m rba evaluate examples/toy_scores.csv --error error --cluster conversation
--trap trap --candidate gate`. See [`examples/paper_table2.py`](examples/paper_table2.py) for the paper's Table 2
rebuilt with the library alone.

## Artifact map

| Paper | Frozen result (under `experiments/C02-orthogonal-gate/`) | Recomputed by |
|---|---|---|
| Table 1, Fig. 3: gate AUROC per trap regime | `E01-gate-regimes/raw/dominance.json`, `dominance_holdout.json` | `run_all.py` |
| Fig. 4: coverage artifact behind the .948 AUROC | `E02-artifact-table/raw/table.json` | `run_all.py` |
| Table 2, Figs. 5–6: pre-registered AURC verdicts | `E03-reader-aurc/raw/aurc.json`, `aurc_q7.json` | `run_all.py --quick` |
| Tables 3–4, 6: post-hoc controls | `results/posthoc_lp_split.json`, `results/posthoc_robustness.json` (repo root) | `run_all.py --quick` |

E01–E03 are pre-registered; everything in Section 5 of the paper is post hoc. The locks, sealed predictions and
hashes are explained in [`preregistration/README.md`](preregistration/README.md).

## Data

No benchmark text is redistributed (LoCoMo is CC BY-NC 4.0, BEAM is CC BY-SA, LongMemEval has its own terms). The
released score tables are text-free, and their SHA-256 hashes tie them to the locked inputs
([details](preregistration/README.md#text-free-substitutions)). Sources:
[LoCoMo](https://github.com/snap-research/locomo),
[LongMemEval](https://github.com/xiaowu0162/LongMemEval),
[BEAM](https://arxiv.org/abs/2510.27246).
Readers: `Qwen/Qwen2.5-3B-Instruct` and `Qwen/Qwen2.5-7B-Instruct`, 4-bit NF4, greedy, top-5 retrieved turns.

## Repository structure

```
paper/                 paper.pdf, paper.tex, refs.bib, figures/
src/rba/               evaluation library: metrics, policies, bootstrap + decision rule, CLI
reproduce/             run_all.py and the post-hoc scripts
experiments/
  C02-orthogonal-gate/ E01 (gate AUROC), E02 (coverage artifact), E03 (reader AURC): locked design,
                       sealed predictions, frozen harness, raw results
results/               post-hoc result JSONs
preregistration/       how the locks and hashes fit together
examples/  tests/
```

## Citation

```bibtex
@misc{anand2026abstain,
  title  = {Abstain at the Reader, Not the Retriever: Selective Prediction in Conversational-Memory {QA} Is Retrieval-Bound},
  author = {Anand, Om},
  year   = {2026},
  month  = dec,
  note   = {Preprint},
  url    = {https://github.com/o-anand/retrieval-bound-abstention}
}
```

## License

Code: [MIT](LICENSE). Paper, figures and result data: [CC BY 4.0](LICENSE-CC-BY-4.0.md). The benchmarks keep their
own licenses.
