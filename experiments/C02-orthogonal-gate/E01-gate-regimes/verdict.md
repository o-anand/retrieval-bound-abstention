VERDICT: INCONCLUSIVE

WHAT WE TESTED:
We compared arm qonly with the baseline dense.
The main metric is auroc. A higher value is better.
The minimum useful gain is 0.065.

RESULT:
The data is not sufficient for a decision.
Arm qonly gives 0.0141 more auroc than dense.
The 95% range for this difference is -0.0516 to 0.0799.

WHAT TO DO:
Add more runs, or make the noise smaller.
Then do the test again.

WARNINGS:
The arms do not have the same haystack. Thus the effect includes this difference.
The arms do not have the same encoder. Thus the effect includes this difference.
The check with other analysis methods gives: robust.

SURPRISES (OPPORTUNITY QUEUE):
seed_outlier: one run of dense has robust z 20.5; no setting explains it.
seed_outlier: one run of dense has robust z 3.9; no setting explains it.
seed_outlier: one run of floor has robust z 4.3; no setting explains it.
seed_outlier: one run of product has robust z 6.3; no setting explains it.
seed_outlier: one run of qonly has robust z -3.6; no setting explains it.
We did not explain these results. /research can examine them as new hypotheses.
