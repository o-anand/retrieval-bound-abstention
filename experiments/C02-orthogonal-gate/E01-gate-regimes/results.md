# E01 results: does speaker x dense dominate both single gates?

## 1. Verdict
H1 verdict (harness/dominance.py): **DOES_NOT_DOMINATE**. Cluster bootstrap, B=5000. FAIL means "significantly worse; inferiority beyond the margin is not excluded".

| Component | vs dense, m=.05 | vs dense, m=.02 | vs speaker, m=.05 | vs speaker, m=.02 |
|---|---|---|---|---|
| R1-locomo | PASS | PASS | PASS | PASS |
| R2-lme | **FAIL** | **FAIL** | PASS | PASS |
| R2-beam | **FAIL** | **FAIL** | PASS | PASS |
| R3-lme (nm-entity + nm-time) | PASS | INCONCLUSIVE | PASS | PASS |

The product gains over both baselines somewhere (lower bound > 0 at 98.75%), but two components fail against dense. The result is regime-dependent: the product helps in R1 and loses to dense in R2.

## 2. Numbers per regime (AUROC)
| Regime | dense | speaker | product |
|---|---|---|---|
| R1-locomo | .551 [.513, .586] | .587 [.565, .604] | .613 [.588, .635] |
| R2-lme | .678 [.576, .771] | .475 [.391, .564] | .611 [.506, .710] |
| R2-beam | .555 [.492, .614] | .319 [.284, .354] | .403 [.345, .458] |
| R3-lme | .594 [.539, .646] | .527 [.481, .575] | .590 [.537, .644] |

Key paired differences (product minus baseline, 95% CI):
- R1 vs dense: +.062 [.035, .082]. R1 vs speaker: +.026 [-.001, .051].
- R2-lme vs dense: -.067 [-.118, -.012]. R2-lme vs speaker: +.136 [.047, .224].
- R2-beam vs dense: -.152 [-.187, -.115]. R2-beam vs speaker: +.084 [.036, .132].
- R3 vs dense: -.004 [-.042, .036]. R3 vs speaker: +.063 [.018, .107].

Speaker is below chance on both R2 sets. Product is pulled down by speaker there.

## 3. Holdout (BEAM-1M)
It confirms only R2-beam. Product vs dense: FAIL at both margins (-.102 [-.161, -.044]). Product vs speaker: INCONCLUSIVE (-.008 [-.053, .037]). AUROC: dense .468, speaker .374, product .366, qonly .735. Sham flag is on. The holdout verdict is DOES_NOT_DOMINATE, so BEAM replicates the failure against dense. The holdout does not speak for R1, R2-lme or R3.

## 4. Secondary arms and sham
Exploratory, no multiplicity claim.
- lex, rankmean, floor: R1 .613, .603, .601. R2-lme .555, .610, .600. R2-beam .333, .408, .389. R3 .578, .592, .574. None beats dense outside R1. Each loses to dense in R2.
- rmp (ALIEN H4): rmp minus dense is -.005 [-.027, .016] in R1, -.044 [-.090, .002] in R2-lme, -.070 [-.102, -.040] in R2-beam, -.002 [-.029, .026] in R3. The H4 criterion (lower bound > 0 in R2 and R3) is not met. H4 is not supported.
- Sham qonly (question text only): R1 .529, R2-lme .566, R2-beam .702, R3 .591. Only **R2-beam** is flagged (|.702 - .5| > .10). BEAM abstention questions can be told from answerables by their wording alone. Any BEAM AUROC is therefore partly surface-confounded. The holdout is flagged too (.735).
- Spearman(speaker, dense): R1 .018, R2-lme -.015, R2-beam -.020, R3 .055, holdout -.002. The two signals are close to orthogonal.
- Split-half A/A: mean difference near 0 in every component (R1 .0005, R2-lme .006, R2-beam -.001, R3 -.002). The ratio to 2x bootstrap SD is .94 to 1.03. The bootstrap widths look calibrated.

## 5. Diagnostics (EXPLORATORY)
- R3 strata (n traps; dense / speaker / product): nm-detail 99 (.604 / .563 / .625, non-primary), nm-entity 91 (.585 / .534 / .588), nm-time 8 (.690 / .452 / .607), syn-detail 94 (.606 / .489 / .582), syn-entity 38 (.656 / .514 / .631), syn-time 6 (.661 / .646 / .691). Strata are small and none separates cleanly.
- R2-beam by split: 100K (40 traps) dense .593, product .387. 500K (70 traps) dense .531, product .408. By type: missing_detail (93) dense .523, product .372. unavailable_information (17) dense .727, product .574. Product is below dense in every stratum.
- Speaker share, share of items with speaker match = 1 (answerable vs trap): R1 .906 vs .735. R2-lme .686 vs .767. R2-beam .461 vs **.818**. R3 .749 vs .697. Speaker = 1.0 means the rule did not fire (no speaker named, or no word overlap) or the named speaker owns the best turn. On BEAM most abstention questions get 1.0 (.818) while answerables, which often name the user ("I", "my") and partly match another role's turn, get 1.0 only .461 of the time. So the speaker score ranks traps above answerables and its AUROC falls below .5 (.319): the v1 LoCoMo rule does not transfer to user/assistant chats.
- Seed outliers in verdict.md (dense z 20.5 and 3.9, floor 4.3, product 6.3, qonly -3.6): no setting explains them. Each unit is a small set of traps, so one unit's AUROC can swing. The files do not give traps per unit, so I cannot confirm this. Treat it as a hypothesis, not a finding.

## 6. Rivals (problem.json)
- Rival 1, complementary signals, product >= both baselines in R1 and R2: **eliminated**. Product is below dense in R2-lme and R2-beam.
- Rival 4, product just tracks one baseline within .01: **eliminated** as a general claim. R1 gaps are .026 (speaker) and .062 (dense). R2-lme gaps are .067 (dense) and .136 (speaker). R2-beam gaps are .084 (speaker) and .152 (dense). It holds only in R3 (product .590 vs dense .594).
- Rival 2, near-miss defeats both gates in R3: **not eliminated**. All R3 AUROCs are .53 to .59.
- Rival 3, LME _abs dense separation is an artifact: **not eliminated**, supported. Lead check (raw/lme_items_v1cover.json): dense AUROC on LME _abs was .948 on v1's partial haystack (traps' haystacks about 32% embedded; trap mean top-1 cosine .272). It is .678 on the full haystack (trap mean .451; answerable mean .539 in both). Dense on BEAM is .555 [.49, .61], near chance. The product gains nothing from LME or BEAM in R2.

## 7. Caveats
- R1 has only 10 LoCoMo clusters. Its intervals rest on few clusters.
- Both reviews used the same model family (no OPENAI/GEMINI key). No outside reviewer.
- The near-miss audit (raw/nm_audit.json) had one rater. Only 2 of 11 nm-detail traps were valid, so nm-detail is excluded from R3 primary. nm-entity was 15/16 valid and nm-time 3/3.
- R3 compares 199 answerables against 99 primary traps. The pools are unequal.
- R2-lme has only 30 traps, so its intervals are wide. The R2-lme dense CI is [.576, .771].
- The descriptive MDE in verdict.py moved from .02 to .065 after the pilot (noise sd .137, 40 units). This does not touch the dominance rule or margins. verdict.py is descriptive only. Its "primary" line compares qonly to dense and is INCONCLUSIVE (+.014 [-.052, .080]). Its comparisons list labels speaker, product, floor, rmp, lex and rankmean as KILL against dense, with paired differences from -.037 to -.117. That agrees in direction with dominance.py in R2, but pools the regimes.
- Two pipeline bugs were found by the alignment check before any score was read, and fixed: LoCoMo rows were misaligned (v1 date order), and LME _abs haystacks were only 32% covered.
- BEAM results carry the qonly sham flag (see section 4).


## Retrospective
- **Prediction vs result.** Sealed organizer forecast: P(product dominates) = .20, P(rmp beats dense in R2 and R3) = .35. Both "no" outcomes happened, so there is no SURPRISE flag. The forecast's detail was wrong in two places. Speaker on R1 was predicted at about .70 and is .587. Speaker on BEAM was predicted at about .5 and is .319, below chance. The user framing favoured the product; it did not hold.
- **Time.** Planned 1.5 h. Actual about 2.6 h wall clock, of which 6.2 min was scoring (454 ledger rows). The overrun came from two pipeline bugs found by the review's alignment check, and from re-encoding 10,007 LME turns plus the 74,630-turn BEAM-1M holdout on CPU. Cost: 0 (local).
- **Biggest surprise.** I3's dense .948 on LongMemEval `_abs` was a coverage artifact. v1 had embedded only about 32% of each trap's haystack. On the full haystack it is .678.
- **Process fix.** Assert that every class has the same haystack coverage, and that cached vectors re-encode identically, BEFORE the first proxy reads a score. Both bugs had been in v1 vectors since v1.
