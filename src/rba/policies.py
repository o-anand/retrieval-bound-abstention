"""The abstention policies compared in the paper, as plain score functions (higher = answer first).

Retrieval-side gates score the retrieved context before generation:
  dense_floor  top-1 similarity between the question and the retrieved turns
  speaker      1 if the person named in the question is the speaker of the best-matching turn, else lower
  product      speaker * max(dense, 0)
  cascade      dense floor first (pass / fail at a leave-one-unit-out threshold), then speaker, then dense

Reader-side abstention lets the reader decline ("prompt-only" in the paper): questions the reader answered come first,
ordered by the mean token log-probability of its answer; questions it refused come last, ordered by the log-probability
of a forced answer. When coverage passes the refusals, the forced answer is the one that is scored.
"""
from __future__ import annotations

import numpy as np

__all__ = ["product", "cascade", "leave_one_unit_out_floor", "reader_abstention", "REFUSAL_OFFSET"]

REFUSAL_OFFSET = 100.0  # any refusal ranks below any answer (log-probabilities are > -100 in practice)


def product(speaker, dense) -> np.ndarray:
    """Speaker check times dense similarity (dense clipped at 0)."""
    return np.asarray(speaker, float) * np.maximum(np.asarray(dense, float), 0.0)


def cascade(dense, speaker, tau) -> np.ndarray:
    """Two-stage cascade: questions whose dense score passes the floor `tau` first; within each stage, by speaker
    score, then by dense score. `tau` is a scalar or one threshold per question (see leave_one_unit_out_floor)."""
    d = np.asarray(dense, float)
    return 10.0 * (d >= np.asarray(tau, float)) + np.asarray(speaker, float) + 0.01 * d


def leave_one_unit_out_floor(dense, units, answerable, q: float = 0.10) -> np.ndarray:
    """Per-question dense floor: the q-quantile of dense scores over the answerable questions of all *other* units.

    A unit is an independent group (a conversation, a source haystack). Fitting the floor without the question's own
    unit keeps the threshold from seeing the questions it is evaluated on. Returns -1 where no other unit exists.
    """
    d, u, a = np.asarray(dense, float), np.asarray(units), np.asarray(answerable, bool)
    taus = {}
    for unit in np.unique(u):
        other = d[(u != unit) & a]
        taus[unit] = float(np.quantile(other, q)) if len(other) else -1.0
    return np.array([taus[x] for x in u])


def reader_abstention(abstained, answer_logprob, forced_logprob, answer_error, forced_error):
    """Score and error vectors for reader-side abstention ("prompt-only").

    abstained       bool per question: the reader declined under the abstain-allowed prompt
    answer_logprob  mean token log-probability of its answer under that prompt (ignored where abstained)
    forced_logprob  mean token log-probability of the answer under a prompt that forbids abstaining
    answer_error    1 if the abstain-prompt answer is wrong (ignored where abstained)
    forced_error    1 if the forced answer is wrong

    Returns (scores, errors) to pass to rba.aurc / rba.risk_coverage.
    """
    ab = np.asarray(abstained, bool)
    lp_a = np.nan_to_num(np.asarray(answer_logprob, float), nan=0.0)
    e_a = np.nan_to_num(np.asarray(answer_error, float), nan=0.0)
    scores = np.where(ab, -REFUSAL_OFFSET + np.asarray(forced_logprob, float), lp_a)
    errors = np.where(ab, np.asarray(forced_error, float), e_a)
    return scores, errors
