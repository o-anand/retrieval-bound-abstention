VERDICT: ADOPT

WHAT WE TESTED:
We compared arm partial with the baseline full.
The main metric is auroc. A higher value is better.
The minimum useful gain is 0.05.

RESULT:
Arm partial is better than full. The gain is larger than the minimum useful gain.
Arm partial gives 0.271 more auroc than full.
The 90% range for this difference is 0.189 to 0.352.

WHAT TO DO:
Switch to partial.
Get approval from the user before the switch.

WARNINGS:
The check with other analysis methods gives: robust.

SURPRISES (OPPORTUNITY QUEUE):
seed_outlier: one run of full has robust z 5.4; no setting explains it.
seed_outlier: one run of partial has robust z -19.4; no setting explains it.
seed_outlier: one run of partial has robust z -9.4; no setting explains it.
seed_outlier: one run of partial has robust z -3.6; no setting explains it.
We did not explain these results. /research can examine them as new hypotheses.
