# E03 resources
- **Verdict:** GO.
- **Shortlist:**
  1. Stratified sample (~450): LoCoMo answerable 80 + cat5 speaker traps 60; LME answerable 120 (60 KU/TR) + all 30 _abs + 60 near-miss (nm-entity/time); BEAM 50 answerable + 50 abstention (separate).
  2. One reader pass (2 prompts per question), then all arms ranked on the same outputs; AURC + paired cluster bootstrap.
  3. Strata: pooled main; speaker (LoCoMo); absence (LME R2); near-miss (LME KU/TR); BEAM separate.
- **Pitfalls -> mitigation:** F1 threshold sensitivity; random-order control; floor tau from E01 (no tuning); BEAM separate.
- **Asks:** none (envelope approved; Om specified the 5 arms).
