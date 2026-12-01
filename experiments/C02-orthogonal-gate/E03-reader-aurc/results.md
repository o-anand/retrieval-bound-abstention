# E03: Reader risk-coverage. Which abstention policy should the paper recommend?

**Answer.** None of the retrieval-side gates. Letting the reader abstain on its own ("prompt-only") gives the lowest selective risk with both readers. The pre-registered hypothesis (the cascade beats all four baselines) **fails with Qwen2.5-3B and fails again with Qwen2.5-7B**. The cascade is indistinguishable from the plain dense floor and from the product gate. It clearly beats only the speaker gate, and only with 3B. A post-hoc diagnostic explains why the forced-answer error is so high (~.80): the gold answer is in the 5 retrieved turns for only 40% of answerables. Below that ceiling, no gate can help.

![Figure](figures/fig_e03_risk_coverage.png)

`figures/fig_e03_risk_coverage.png` (copied to `research/paper-kit/figures/fig10_reader_risk_coverage.png`), made by `harness/fig_e03.py`.

---

## Part A. Pre-registered verdicts (rule locked in `harness/aurc_e03.py` before any reader output)

**Rule.** Primary stratum = main pool (all LoCoMo + LongMemEval questions: 350 Q, 150 traps, 191 clusters). Candidate = cascade, compared against 4 baselines (prompt, dense, speaker, product) with Holm correction. Paired cluster bootstrap, B=2000, seed 0, MDE .02 AURC. WIN means Holm p < .05 and diff ≤ −.02. LOSE means Holm p < .05 and diff > 0. NO_DIFFERENCE means the CI lies inside ±.02. Otherwise INCONCLUSIVE. H holds only if the cascade wins against all 4.

AURC = mean selective risk over all coverages (lower is better). An answered trap always counts as wrong. Gate arms rank the same forced answers, so arms differ only in the order in which questions are answered.

### A1. Qwen2.5-3B-Instruct, 4-bit, greedy (run as designed) — **H FAILS**

| Cascade vs | AURC cascade / baseline | Diff [95% CI] | Holm p | Verdict |
|---|---|---|---|---|
| prompt-only | .761 / .677 | +.084 [+.028, +.134] | .012 | **LOSE** |
| dense floor | .761 / .761 | −.001 [−.028, +.032] | 1.0 | INCONCLUSIVE (CI wider than ±.02) |
| speaker | .761 / .825 | −.065 [−.119, −.013] | .033 | **WIN** |
| product | .761 / .759 | +.002 [−.005, +.012] | 1.0 | NO_DIFFERENCE |

### A2. Qwen2.5-7B-Instruct, 4-bit, greedy (same locked rule and code, main pool only) — **H FAILS**

| Cascade vs | AURC cascade / baseline | Diff [95% CI] | Holm p | Verdict |
|---|---|---|---|---|
| prompt-only | .744 / .575 | +.168 [+.105, +.230] | <.001 | **LOSE** |
| dense floor | .744 / .735 | +.009 [−.020, +.048] | .586 | INCONCLUSIVE |
| speaker | .744 / .799 | −.056 [−.117, +.001] | .156 | INCONCLUSIVE |
| product | .744 / .737 | +.006 [−.001, +.018] | .278 | NO_DIFFERENCE |

**Status of the 7B run.** The design (`design.json`) rejected a 7B reader "for time" and listed it as a boundary. It was added after the 3B verdict was known. The analysis rule, code and sample did not change. The only code change was to read the reader file from an environment variable and skip BEAM (`--main-only`). So A2 is a **pre-registered rule applied to an unplanned replication**, not a blind confirmatory test. BEAM was not run with 7B.

### A3. Pre-declared secondaries and controls (both readers)

- **Controls pass.** The oracle ordering is far below every arm (.503 / .484). The random ordering is the worst (.845 / .822). The reader is greedy, so an A/A rerun gives the same output.
- **ALIEN provenance arm** (share of answer words found in the retrieved turns). It has lower AURC than the cascade with both readers (.708 vs .761, and .671 vs .744), but the difference is not significant before correction (p .135 and .052). Rival "provenance < cascade": right direction, not shown.
- **Rival "gates add nothing; the reader already abstains well": supported** with both readers.
- **Rival "the cascade is the dense floor in disguise": mostly supported.** On the main pool the difference is within ±.01 (−.001 and +.009). The cascade beats the dense floor only in the speaker stratum (−.021 [−.037, −.006] with 3B; −.029 [−.045, −.011] with 7B) and on near-miss traps with 3B (−.026 [−.056, −.001]).
- **Rival "metric noise: all arms within ±.02 of random": eliminated.** Every gate beats random by at least .02, except speaker with 3B (.825 vs .845).
- **Correctness-threshold sensitivity** (F1 ≥ .3/.5/.7). The ranking holds at every threshold: prompt-only is best, then provenance, then cascade ≈ dense ≈ product, then speaker. Under the lenient rule, cascade − prompt is +.078 [+.020, +.129] (3B) and +.168 [+.104, +.229] (7B). There is one fragile point: if forced answers that are refusals ("not mentioned") count as abstentions, the 3B gap shrinks to +.037 [−.020, +.094] (n.s.). The 7B gap stays: +.078 [+.014, +.144].
- **Strata, cascade − prompt.**
  - Speaker traps: +.057 (3B) and +.110 (7B).
  - Absence: +.073 (n.s.) and +.187.
  - Near-miss: +.012 (n.s.) and +.084 (n.s.).
  - Prompt-only is never worse than the cascade in any stratum.
- **BEAM (3B only, reported separately as designed).**
  - The dense floor is best (.821). The cascade scores .860 and prompt-only .849, close to random (.844).
  - No difference is significant (cascade − dense +.039 [−.015, +.114]).
  - On coherent haystacks, the 3B reader's own abstention is no better than chance.

---

## Part B. Post-hoc diagnostic: is the gold answer in the reader's context? (NOT pre-registered)

Written on 2026-12-01, after both verdicts were known, to explain the ~.80 forced-answer error. Code: `harness/diag_gold_e03.py`. Output: `raw/gold_diag.json`. A question counts as **gold in** when at least 80% of the gold answer's content words occur in the top-5 turns. A strict version also requires the whole normalized gold string to appear contiguously. Read every number here as exploratory.

| Answerables | n | Gold in top-5 (strict) | Forced acc. when gold in, 3B / 7B | Forced acc. when gold out, 3B / 7B | Abstain prompt refuses when gold in, 3B / 7B |
|---|---|---|---|---|---|
| LoCoMo cat 1-4 | 80 | 22% (15%) | .56 / .78 | .10 / .10 | 89% / 22% |
| LME knowledge-update + temporal | 60 | 42% (37%) | .64 / .68 | .14 / .09 | 88% / 36% |
| LME other | 60 | 60% (50%) | .67 / .69 | .17 / .17 | 94% / 31% |
| **All** | **200** | **40% (32%)** | **.63 / .71** | **.12 / .11** | **91% / 30%** |

What it shows:

1. **The pipeline is retrieval-bound.** For 60% of answerables the gold answer never reaches the reader, and accuracy there is ~.11 for either reader. That alone caps forced accuracy near .40 × .71 + .60 × .11 ≈ .35. The observed values are .33 (3B) and .35 (7B).
2. **A larger reader helps only when the gold is present.** Going from 3B to 7B raises accuracy from .63 to .71 with gold in context, and does nothing without it (.12 vs .11). The 7B gain on LoCoMo with gold present is large (.56 → .78, n=18).
3. **The 3B abstain prompt is a near-blanket refusal.** It refuses 91% of questions even when the gold answer is in context (95% of all answerables). Its winning curve with 3B is therefore mostly a log-probability ranking of the forced answers, not real abstention. The 7B reader refuses 30% with gold present and 72% without, which is real discrimination. This is why its advantage over the gates doubles (+.084 → +.168).
4. **Gates still lose when retrieval has worked.** On a pool of all traps plus only the gold-in answerables (229 Q, 150 traps, 145 clusters; this conditions on retrieval success, which correlates with the dense score):
   - Prompt-only stays best: .608 vs cascade .734 (3B), .486 vs .697 (7B).
   - The cascade still equals dense: +.001 [−.038, +.047] and −.003 [−.041, +.043].
   - Provenance now beats the cascade: −.103 [−.176, −.029] (3B) and −.133 [−.204, −.054] (7B).

   Reader-side signals (the reader's own confidence, answer provenance) carry the information that retrieval scores lack.

---

## What this means for the paper

- Recommend **reader-side abstention**, not a retrieval-side gate. The combined speaker × dense gate, and the cascade that was meant to rescue it, are rejected at the reader level, just as the E01 AUROC test rejected them.
- The cascade is not a constructive design. It is the dense floor plus a small speaker-stratum gain of about .02–.03 AURC.
- Report the retrieval ceiling (40% gold-in) as the bottleneck. A gate cannot recover answers that were never retrieved. The next lever is recall, not abstention.

## Caveats

- One sample of 350 questions. LoCoMo has only 10 conversations, so the speaker stratum has 10 clusters.
- Correctness uses token F1 / recall, not a judge. Sensitivity analysis covers thresholds and refusal handling.
- The 7B run was unplanned (see A2). BEAM was not run with 7B.
- The state tracker stopped at DESIGN. The pilot and run phases were done by hand: smoke runs `raw/reader_smoke.log` and `raw/reader_q7_smoke.jsonl`, with no `run_harness` ledger. So `registry.jsonl` holds no automatic record for E03 (see `learn.json`).
- Budget: E03 used about 4.3 h against a 2.5 h plan (3B pass 28 min, 7B download plus pass about 2 h). The campaign total of about 7.3 h is **over the 6 h envelope**.

## Retrospective (seal opened after both verdicts)

- **Prediction vs result.**
  - Organizer: P(H) = .25. H failed, so this was not a surprise.
  - The organizer expected "cascade ≈ dense floor, beats speaker clearly, beats prompt-only maybe". The first two held (beats speaker held with 3B only). "Beats prompt-only" was wrong: prompt-only won by .08–.17.
  - User: "cascade turns the negative result into a constructive payoff". Not supported.
- **Time.** Estimated 120 min. Actual about 4.3 h, almost all reader GPU time; the 7B pass alone took 1.9 h.
- **Biggest surprise.** The reader's own abstention ordering beat every retrieval gate, with both readers. Only 40% of answerables had their gold in context.
- **Process fix.** Before any reader run, measure gold-in-context recall of the retrieval stage. It is a 10-second CPU check. It would have shown the retrieval ceiling and how weak the 3B refusal behaviour is before 2 h of GPU time were spent.

## Files
- Verdicts: `raw/aurc.json` (3B), `raw/aurc_q7.json` (7B).
- Sensitivity: `raw/sens.json`, `raw/sens_q7.json`.
- Diagnostic: `raw/gold_diag.json`.
- Reader outputs: `raw/reader.jsonl`, `raw/reader_q7.jsonl`.
- Code: `harness/{build,reader,score,aurc,sens,diag_gold,fig}_e03.py`.
- Sealed predictions: `sealed/predictions.json`.
