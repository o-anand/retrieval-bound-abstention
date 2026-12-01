# Pre-registration

Experiments E01, E02 and E03 (paper, Sections 3–4) are pre-registered. The campaign was frozen at tag
`c02-freeze-2026-12-01` of the research repository; this repository contains its public part.

## What was locked, and when

For each experiment, the hypotheses, the metric, the minimum effect and the decision rule were fixed before any data
were scored, and each file was hashed at the step where it was locked:

- `problem.json` and `sealed/predictions.json` are locked first (step `UNDERSTAND`), before the design exists.
- `design.json` and `design_matrix.csv` hold the design (arms, metric, decision rule, minimum effect); in E01 and
  E02 they are locked before running, and `raw_results.csv` and `verdict.json` as they are produced.
- `raw/locks.json` records the SHA-256, the step and the timestamp of every locked file.
- `raw/manifest.json` records the hashes of the harness code and data, seeds, environment and the exact commands.

For E03, `locks.json` covers only the problem and the sealed predictions; its own `design.json` has no hash lock,
and its harness code is hashed in its manifest. To check every released file against both records:

```bash
cd experiments/C02-orthogonal-gate
python - E01-gate-regimes E02-artifact-table E03-reader-aurc <<'EOF'
import hashlib, json, sys
from pathlib import Path
for e in map(Path, sys.argv[1:]):
    rec = {k: v["sha256"] for k, v in json.load(open(e / "raw/locks.json")).items()}
    rec |= json.load(open(e / "raw/manifest.json")).get("sha256", {})
    for k, v in rec.items():
        p = e / k.replace("\\", "/")
        if p.exists():
            print("OK " if hashlib.sha256(p.read_bytes()).hexdigest() == v else "BAD", p)
EOF
```

All 28 released files listed there match. The other entries (benchmark samples, raw reader outputs) are not
shipped; see [Text-free substitutions](#text-free-substitutions).

Thresholds were fitted leave-one-unit-out on earlier data only. The 7B reader run reused the locked E03 rule, code
and sample after the 3B verdict was known, so the paper reports it as a replication. The R3 traps were generated
automatically (paper, Appendix A) and have not been audited by hand.

## What is post hoc

Everything in Section 5 of the paper: the answer-fixed control, the fixed-coverage and leave-one-conversation-out
checks, the gold-in-context diagnostic and the refusal / log-probability split. Their scripts are in `reproduce/`
and their outputs in `results/`.

## Experiment folder layout

```
problem.json                 question, hypotheses, predictions
design.json, design_matrix.* locked design
sealed/predictions.json      predictions sealed before scoring
harness/*.py                 frozen analysis code
raw/manifest.json            code and data hashes, seeds, environment, commands
raw/locks.json               SHA-256 and timestamp of each locked file
raw/*.json                   metric outputs: AUROC / AURC, bootstrap CIs, verdicts, sensitivity
results.md, verdict.*        written results and the mechanical verdict
```

`CAMPAIGN.md` and `envelope.json` in `experiments/C02-orthogonal-gate/` are the campaign ledger: goal, budget,
allowed moves, stopping rules and outcomes.

## Text-free substitutions

No benchmark text is shipped, so three kinds of input are replaced, and the replacement is verifiable:

- **E01/E02 score caches** are released with the question strings removed. The frozen code does not read them, so
  it runs unchanged.
- **E03** reads retrieved turns and gold answers. Its inputs are replaced by
  `E03-reader-aurc/scores/e03_scored.json`, the exact output of the frozen `score_e03.load()` for both readers and
  all three correctness thresholds. `reproduce/e03_replay.py` swaps that one function for a table lookup; all
  ordering, AURC and bootstrap code is the frozen code.
- `TEXT_FREE_SUBSTITUTIONS.json` lists the SHA-256 of each original file. These match the hashes in the
  experiments' own `manifest.json` and `locks.json`, which ties the released tables to the locked inputs.

The builders (`E01-gate-regimes/harness/build_e01.py`, `augment_e01.py`, `E03-reader-aurc/harness/build_e03.py`,
`reader_e03.py`) and the speaker rule and trap generator they import (`experiments/pilot-I9/harness/score_i9.py`)
are included for audit. They expect the original benchmark files and precomputed all-MiniLM-L6 embeddings, so
running them requires adapting paths.
