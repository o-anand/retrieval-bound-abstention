"""rba: evaluate abstention policies for retrieval-augmented QA with risk-coverage analysis.

Companion code for "Abstain at the Reader, Not the Retriever: Selective Prediction in Conversational-Memory QA Is
Retrieval-Bound".

    import rba
    s, e = rba.reader_abstention(abstained, lp_answer, lp_forced, err_answer, err_forced)
    rba.aurc(s, e)                                         # lower is better
    rba.evaluate({"reader": (s, e), "gate": (gate, err_forced)}, clusters, candidate="gate")
"""
from .metrics import answer_order, aurc, auroc, excess_aurc, risk_coverage, selective_risk
from .policies import cascade, leave_one_unit_out_floor, product, reader_abstention
from .stats import MDE, bootstrap_aurc, compare, decide, evaluate, holm

__version__ = "1.0.0"
__all__ = ["answer_order", "aurc", "auroc", "excess_aurc", "risk_coverage", "selective_risk", "cascade",
           "leave_one_unit_out_floor", "product", "reader_abstention", "MDE", "bootstrap_aurc", "compare", "decide",
           "evaluate", "holm"]
