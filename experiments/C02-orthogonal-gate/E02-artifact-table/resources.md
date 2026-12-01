# E02 resources
- **Verdict:** GO.
- **Shortlist:**
  1. One descriptive table: dense AUROC + cluster-bootstrap CI + mean top-1 cosine per class for 8 conditions, all from E01 caches.
  2. Paired bootstrap of partial - full coverage on the same 470 LME items (claim a).
  3. Bootstrap difference LME-full vs BEAM and vs near-miss (claim b, rival c).
- **Pitfalls -> mitigation:**
  - 30 LME traps -> wide CI; report it, do not over-read the point estimate.
  - BEAM abstention is wording-separable (E01 sham .70) -> label BEAM row "coherent haystack, wording artifact present".
  - Near-miss uses KU/TR answerables (199) -> label the answerable pool per row; add a row with the R2 answerable pool for nm traps as sensitivity.
  - Controls: shuffle labels on the paired condition (expect diff ~0); oracle AUROC 1.
- **Asks:** none (envelope approved; Om capped E02 at 20 min).
