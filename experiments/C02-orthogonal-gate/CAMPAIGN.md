# C02 Orthogonal gate (speaker attribution x dense floor): Campaign ledger

**Autonomy level:** L2   **Status:** DONE (2026-12-01; all three experiments run; over budget, see Budget)

## Envelope (approved 2026-11-30)
- **Goal / decision:** Should the paper use the combined gate `speaker x dense_top1` as its abstention method? Does it match or beat both single gates in each trap regime, with no threshold fit on test data? A reader-based risk-coverage figure decides the centerpiece.
- **Budget:** 6 h wall clock in total. E01 1.5 h CPU, E02 1 h CPU, E03 3 h on the local RTX 3050. No paid API. Downloads: BEAM (CC BY-SA, 105 MB, done) and Qwen2.5-3B-Instruct from Hugging Face.
- **Scope:**
  - Data: LoCoMo (1986 Q; 446 cat-5), LongMemEval-S (500 Q; 30 `_abs`), BEAM 100K/500K/1M (90 conversations; 180 abstention Q).
  - Retriever: MiniLM-L6 dense (the v1 caches; BEAM encoded fresh). Speaker score: the v1 rule (`score_i9.slot_vector`), question-only form over the dense top-10 turns.
  - Reader: Qwen2.5-3B-Instruct, 4-bit, greedy.
- **Regimes:** R1 speaker traps = LoCoMo cat-5 vs cat 1-4. R2 absence traps = LME `_abs` + BEAM abstention vs answerables. R3 near-miss = new same-haystack entity and time swaps on LME knowledge-update + temporal-reasoning questions, plus the I9 synthetic traps, vs those answerables.
- **Allowed moves:** add diagnostics. Add a pre-declared secondary arm. Change repeat counts. Raise the E03 sample from 300 to 400.
- **Forbidden moves:** change the primary metric or the dominance rule after scoring. Fit any threshold or weight on test clusters. Touch the BEAM-1M holdout before the confirmation. Paid or external model APIs. Go over budget.
- **Stopping rules:** all three experiments done, OR the budget is hit, OR E01 shows the combined gate below a baseline in 2+ regimes. In that last case, E03 still runs, because the figure is useful either way.
- **Milestones:** after E01 (a short report, no stop at L2).
- **Confirmation holdout (locked):** BEAM-1M (35 conversations, 70 abstention Q, 280 answerables). It is used once, for the R2 dominance claim.

## Rival hypotheses
| Hypothesis | Status |
|---|---|
| H1 Combined gate dominates in all 3 regimes | **eliminated** (E01: loses to dense in R2, LME and BEAM, holdout confirms) |
| H2 Combined wins R1 and R2, but no gate separates R3 (near-miss defeats dense) | partly: R3 all gates ~.59 holds; 'wins R2' eliminated |
| H5 (E03) The cascade (dense floor, then speaker) gives the lowest reader AURC | **eliminated** (3B and 7B: loses to prompt-only, ties dense and product) |
| H3 LME `_abs` dense separation (.948) is a filler artifact; it drops on coherent haystacks (BEAM) and near-miss traps | supported, new cause: mostly a coverage artifact (.948 -> .678 on full haystack); E02 splits coverage vs filler |
| H4 (ALIEN, forensic random-match probability) Dense top-1 minus the question's mean top-1 on 10 foreign haystacks separates traps better than raw top-1 | **eliminated** (rmp - dense -.044 LME, -.070 BEAM, -.002 R3) |

## Experiments
| ID | Question | Design | Verdict | Key number | Spend | What we learned |
|---|---|---|---|---|---|---|
| E01 | Does spk x dense dominate both single gates in R1-R3? | paired by cluster, AUROC, cluster bootstrap | DOES_NOT_DOMINATE (KILL) | product - dense: R1 +.062, LME -.067, BEAM -.152, BEAM-1M -.102 | ~2.6 h CPU | product helps only on speaker traps; dense .948 was a coverage artifact (.678); speaker inverts on BEAM (.319); near-miss caps all gates ~.59 |
| E02 | Why .948 on LME `_abs` vs ~.6 on near-miss traps? | descriptive + paired | ADOPT (coverage claim) | partial - full +.271 [.189,.352]; LME full .678 vs BEAM .555 (+.123 [.004,.245]); near-miss .633 ~ full (+.044 [-.074,.151]) | ~25 min CPU | 60% of .948's edge over chance was coverage; filler adds ~.12; fully embedded, absence ~ near-miss ~.63-.68 |
| E03 | Reader risk-coverage: prompt-only / dense floor / speaker / product / cascade (dense floor -> speaker) | paired by cluster, AURC, Holm over 4 baselines; 3B as designed + 7B replication (same locked rule, unplanned) | H FAILS (KILL), 3B and 7B | cascade - prompt +.084 [.028,.134] (3B), +.168 [.105,.230] (7B); cascade - dense -.001 / +.009; post hoc: gold in top-5 for 40% of answerables | ~4.3 h GPU (3B 28 min, 7B ~2 h) | reader-side abstention beats every retrieval gate; the cascade is the dense floor plus ~.02 on speaker traps; the pipeline is retrieval-bound (acc .63-.71 with gold in context, .11 without) |

## Budget
Spent: ~7.3 of 6 h (E01 2.6, E02 0.4, E03 4.3). **Over the envelope by ~1.3 h**, almost all from the 7B replication, which was added after the 3B verdict and was not in the E03 design.

## Current belief (plain words) and confidence
After E01 (confidence: high for R2, moderate for R1 with 10 clusters): the gates are rank-uncorrelated, but they are not complementary by multiplication. Speaker helps only where the trap is a speaker swap (LoCoMo); elsewhere it adds noise or inverts. Dense is weaker than v1 thought (.678 on LME _abs, .555 BEAM, ~.47 on BEAM-1M). A regime-routed gate (speaker only when the question names a speaker) is the natural next candidate.

## Final belief (2026-12-01, after E03) and confidence
High confidence: no retrieval-side gate (dense, speaker, product, cascade) should be the paper's abstention method. At the reader level the reader's own abstention ordering wins with both 3B and 7B, and the gap grows with reader size. The binding constraint is retrieval recall: the gold answer reaches the reader for 40% of answerables (post hoc, E03 results.md Part B). Recommended next work: raise recall, and test reader-side signals (answer provenance, P(True)) on a higher-recall retriever.

## Open questions -> next experiment
Stopping rule check: the product is below a baseline in one regime (R2, both datasets), not 2+, so the campaign continues. Om (2026-11-30): "Do not trigger the early stopping rule. Count LongMemEval _abs and BEAM as one logical regime (R2: Absence Traps), and finish E02 and E03." E02 capped at 20 min (clean table: partial-coverage artifact vs filler absence vs near-miss). E03 adds a 5th arm: two-stage cascade (dense absence floor, then speaker check only on queries that pass the floor). E02 next (cheap, CPU, mostly answered by the coverage finding), then E03 (reader AURC).
