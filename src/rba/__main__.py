"""Command line: compare abstention policies stored as columns of a CSV file.

  python -m rba evaluate scores.csv --error err --cluster conversation --candidate gate
  python -m rba evaluate scores.csv --error err --cluster conversation --policy reader:reader_conf:reader_err --trap trap

CSV: one row per question. Each policy is a score column (higher = answer first). Errors are 0/1 (an answered trap
is wrong). --policy NAME:SCORE_COL[:ERROR_COL] gives a policy its own error column (e.g. a reader that answers
differently when it may abstain); otherwise --error is used. Without --policy, every column not named by another
option is treated as a policy score.
"""
from __future__ import annotations

import argparse, csv, json, sys

import numpy as np

from . import auroc, evaluate, excess_aurc


def _read(path):
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit(f"{path}: no rows")
    return rows


def _col(rows, name, kind=float):
    if name not in rows[0]:
        raise SystemExit(f"column {name!r} not found; columns are {list(rows[0])}")
    return np.array([kind(r[name]) for r in rows])


def _fmt(x):
    return f"{x:+.3f}".replace("0.", ".") if x < 0 or x > 0 else " .000"


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rba", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("evaluate", help="AURC with paired cluster-bootstrap CIs and the pre-registered decision rule")
    ev.add_argument("csv")
    ev.add_argument("--error", help="default 0/1 error column")
    ev.add_argument("--cluster", help="cluster column (conversation / haystack); default: every row its own cluster")
    ev.add_argument("--policy", action="append", default=[], metavar="NAME:SCORE_COL[:ERROR_COL]")
    ev.add_argument("--candidate", help="policy tested against all others (default: the first policy)")
    ev.add_argument("--trap", help="0/1 trap column: also report AUROC (answerable vs. trap) per policy")
    ev.add_argument("--tiebreak", help="column used to break score ties (default: row order)")
    ev.add_argument("--B", type=int, default=2000, help="bootstrap resamples (default 2000)")
    ev.add_argument("--seed", type=int, default=0)
    ev.add_argument("--mde", type=float, default=0.02, help="minimum effect on AURC (default .02)")
    ev.add_argument("--json", help="also write the full result to this JSON file")
    a = ap.parse_args(argv)

    rows = _read(a.csv)
    specs = [p.split(":") for p in a.policy]
    if not specs:
        used = {a.error, a.cluster, a.trap, a.tiebreak}
        specs = [[c, c] for c in rows[0] if c not in used]
    policies = {}
    for sp in specs:
        if len(sp) not in (2, 3):
            raise SystemExit(f"--policy expects NAME:SCORE_COL[:ERROR_COL], got {':'.join(sp)!r}")
        err_col = sp[2] if len(sp) == 3 else a.error
        if not err_col:
            raise SystemExit(f"policy {sp[0]!r} has no error column: pass --error or NAME:SCORE_COL:ERROR_COL")
        policies[sp[0]] = (_col(rows, sp[1]), _col(rows, err_col))
    clusters = list(_col(rows, a.cluster, str)) if a.cluster else list(range(len(rows)))
    tiebreak = _col(rows, a.tiebreak) if a.tiebreak else None
    cand = a.candidate or next(iter(policies))
    if cand not in policies:
        raise SystemExit(f"candidate {cand!r} is not a policy: {list(policies)}")

    res = evaluate(policies, clusters, cand, B=a.B, seed=a.seed, tiebreak=tiebreak, mde=a.mde)
    res["e_aurc"] = {k: excess_aurc(s, e, tiebreak) for k, (s, e) in policies.items()}
    if a.trap:
        y = _col(rows, a.trap).astype(bool)
        res["auroc"] = {k: auroc(s[~y], s[y]) for k, (s, _) in policies.items()}

    print(f"{res['n']} questions in {res['clusters']} clusters, B = {a.B}, seed = {a.seed}\n")
    w = max(map(len, policies)) + 2
    head = f"{'policy':<{w}}{'AURC':>7}  {'95% CI':<16}{'E-AURC':>7}" + ("   AUROC" if a.trap else "")
    print(head + "\n" + "-" * len(head))
    for k in sorted(policies, key=res["aurc"].get):
        lo, hi = res["ci"][k]
        line = f"{k:<{w}}{res['aurc'][k]:7.3f}  [{lo:.3f}, {hi:.3f}]  {res['e_aurc'][k]:7.3f}"
        print(line + (f"   {res['auroc'][k]:.3f}" if a.trap else ""))
    print(f"\n{cand} minus baseline (negative = {cand} better), Holm over {len(res['vs'])} comparisons, mde = {a.mde}")
    for b, r in res["vs"].items():
        print(f"  vs {b:<{w}}{_fmt(r['diff'])} [{_fmt(r['ci'][0])}, {_fmt(r['ci'][1])}]  p_holm = {'<.001' if r['p_holm'] < 0.001 else format(r['p_holm'], '.3f')}  {r['verdict']}")
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
