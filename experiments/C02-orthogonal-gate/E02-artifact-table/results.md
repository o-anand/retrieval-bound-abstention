# E02 — Why .948 became .678: the Section 4 artifact table

**Answer.** Most of the old .948 (I3) was a coverage artifact. When every haystack turn is embedded, dense top-1 AUROC on LongMemEval `_abs` falls from .948 to .678 (paired diff .271, 95% CI [.189, .352], 30 traps; `verdict.py` ADOPT on the pre-set claim). That is 60% of the gap between .948 and chance. What is left (.678) is real but modest. It sits above BEAM's coherent haystacks (.555) and is not separable from same-haystack near-miss traps (.633).

Caveat: the A1/A2 point values were already known from E01 when these claims were written. So E02 is a confirmation table, not a blind test (logged in `design.json`).

## The table (dense = raw MiniLM top-1 cosine; answerable = positive class; 95% cluster bootstrap CI, B=2000, seed 0)

| Row | What it isolates | AUROC [95% CI] | n ans / trap | mean top-1 ans / trap |
|---|---|---|---|---|
| A1 LME `_abs`, v1 partial coverage | (a) the artifact: traps had ~32% of turns embedded | **.948** [.905, .980] | 440 / 30 | .539 / .272 |
| A2 LME `_abs`, full coverage | same items, all turns embedded | **.678** [.575, .774] | 440 / 30 | .539 / .451 |
| B1 BEAM 100K+500K abstention | (b) absence in a coherent, on-topic haystack (no ShareGPT filler) | .555 [.493, .617] | 440 / 110 | .651 / .628 |
| B2 BEAM-1M (holdout) | same, 1M tokens | .468 [.390, .545] | 280 / 70 | .684 / .691 |
| C1 LME nm-entity | (c) near-miss: right haystack, wrong entity | .585 [.528, .641] | 199 / 91 | .519 / .482 |
| C2 LME nm-time | (c) near-miss: right haystack, wrong time | .690 [.475, .859] | 199 / 8 | .519 / .449 |
| C3 LME I9 syn swaps | the old "~.61" family (cross-haystack swaps) | .622 [.584, .662] | 199 / 138 | .519 / .463 |
| C4 nm-entity+time vs R2 answerables | (c) on the same answerable pool as A2 | .633 [.584, .682] | 440 / 99 | .539 / .480 |

## Contrasts (pre-registered)

| Contrast | Diff [95% CI] | One-sided 95% lower | Claim | Result |
|---|---|---|---|---|
| a coverage: A1 − A2 (paired) | +.271 [.180, .369] | .193 | lower > .15 | **holds** |
| b filler: A2 − B1 | +.123 [.004, .245] | .024 | lower > 0 | **holds (barely)** |
| b′ A2 − B2 (BEAM-1M) | +.210 [.077, .335] | .098 | secondary | holds |
| c near-miss: A2 − C4 | +.044 [−.074, .151] | −.050 | rival wins if upper < 0 | neither: not separable |

## What this means for Section 4

1. **(a) Partial coverage.** In v1, `_abs` haystacks had about 32% of their turns embedded, while answerable haystacks had all of them. Fewer turns means a lower best match, so traps looked "absent" partly because they had fewer chances to match. With full coverage, the trap mean top-1 rises from .272 to .451 and the answerable mean does not move (.539). The paired per-trap test gives +.271 [.189, .352].
2. **(b) ShareGPT filler.** With the coverage fixed, LME absence is still easier than BEAM absence (.678 vs .555). On LME, a trap's best match is drawn from unrelated filler chat. On BEAM, the whole haystack is on topic (trap top-1 .628, close to answerable .651). So the filler does help raw cosine find absence, but by about .12 rather than .40, and the lower bound (.024) is thin.
3. **(c) Near-miss.** Same-haystack entity/time traps (.585–.690; .633 pooled) sit within noise of full-coverage `_abs` (.678). The "true boundary" for raw cosine is about .6–.68 whenever the haystack is fully embedded. Only the partial-coverage condition broke away.

## Diagnostics
- **The drop is concentrated.** 14 of 30 traps lose more than .3 and 18 lose more than .1. The median loss is .20, and the top 5 traps carry 44% of the total. `verdict.py` flagged the three largest (traps 24, 0, 7: .914, .884, .655) as seed outliers. These are traps whose missing turns contained a near-duplicate of the question topic. That fits the coverage explanation and does not argue against it.
- Controls: A/A spread 0 (deterministic), shuffled-label mean .541, oracle +.322 over full. Pilot PASS.
- Embedding parity: full re-encode vs v1 on shared turns |1−cos| ≤ 6e-5 (E01 `raw/build_checks.json`).

## Files
`raw/table.json` (all rows and contrasts), `raw_results.csv` (per-trap paired runs), `verdict.json`, `harness/table_e02.py`, `harness/score_e02.py`.
