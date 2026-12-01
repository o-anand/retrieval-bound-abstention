# E01 resources
- **Verdict:** GO.
- **Shortlist:**
  1. Paired census: all arms score the same items, per regime; joint cluster bootstrap (B=5000, cluster = conversation / LME source haystack) of the paired AUROC difference; IUT dominance rule (all 6 bounds).
  2. LOCO cross-fitting for the one arm with a parameter (floor tau); product, dense, speaker and rmp have no parameters.
  3. Per-cluster paired sign test / jackknife as sensitivity (LoCoMo has 10 clusters only: label R1 CI optimistic).
- **Pitfalls -> mitigation:**
  - Pooling datasets mixes cosine scales -> R2 = mean of within-dataset AUROC (LME, BEAM); never pool across datasets.
  - Synthetic traps can stay answerable -> same-haystack swap only to entities absent from evidence sessions; hand audit of 30 traps; report validity rate.
  - LME _abs n=30 -> wide CI; mark non-inferiority "undecidable" when the bound width exceeds the margin. BEAM adds 110 abstention items.
  - An outside practitioner reports dense AUC .753 on LME _abs vs our .948 -> E02 examines it; here report both 440-answerable and all-470 answerable variants.
  - Speaker score near-binary -> mid-rank ties; report tie fraction; product = speaker gate with dense tie-break.
  - MiniLM truncates at 256 word pieces -> report BEAM turn length; accepted risk (same encoder as v1).
  - Controls: label shuffle within cluster (AUROC .5), oracle score (AUROC 1), dataset-id check.
- **Asks:** none (envelope approved).
