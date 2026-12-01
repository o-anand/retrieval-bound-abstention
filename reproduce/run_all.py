"""Re-run every CPU analysis in the paper from the released score tables and check it against the frozen outputs.

  python -I reproduce/run_all.py            # E01, E02, E03 (both readers) and the post-hoc checks; about 10-20 min on CPU
  python -I reproduce/run_all.py --quick    # E03 and the post-hoc checks only (a few min)
  python -I reproduce/run_all.py --figures  # also redraw paper/figures/F1-F6

Each step runs the frozen harness code unchanged, writes to a temporary directory, and compares the result with the
committed JSON under experiments/.../raw/ (numbers must agree to 1e-9). Exit code 0 means everything reproduced.
"""
import argparse, json, os, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
C02 = ROOT / "experiments" / "C02-orthogonal-gate"
HERE = Path(__file__).resolve().parent
PY = [sys.executable, "-I"]


def same(a, b, path="", tol=1e-9, diffs=None):
    diffs = [] if diffs is None else diffs
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                diffs.append(f"{path}/{k}: missing on one side")
            else:
                same(a[k], b[k], f"{path}/{k}", tol, diffs)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            diffs.append(f"{path}: length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{path}[{i}]", tol, diffs)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if abs(a - b) > tol:
            diffs.append(f"{path}: {a} vs {b}")
    elif a != b:
        diffs.append(f"{path}: {a!r} vs {b!r}")
    return diffs


def check(name, produced, frozen):
    d = same(json.loads(Path(produced).read_text(encoding="utf-8")), json.loads(Path(frozen).read_text(encoding="utf-8")))
    print(f"[{'OK ' if not d else 'FAIL'}] {name}" + ("" if not d else f"  ({len(d)} differences, first: {d[0]})"))
    return not d


def run(cmd, cwd, env=None):
    r = subprocess.run(cmd, cwd=cwd, env={**os.environ, **(env or {})}, capture_output=True, text=True)
    if r.returncode:
        print(r.stdout[-2000:], r.stderr[-2000:])
        raise SystemExit(f"command failed: {' '.join(map(str, cmd))}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--figures", action="store_true")
    a = ap.parse_args()
    ok = True
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if not a.quick:
            e01 = C02 / "E01-gate-regimes"
            run(PY + ["harness/dominance.py", "--out", tmp / "dominance.json"], e01)
            ok &= check("E01 gate AUROC and dominance test (Table 1, Fig. 3)", tmp / "dominance.json", e01 / "raw" / "dominance.json")
            run(PY + ["harness/dominance.py", "--holdout", "--out", tmp / "dominance_holdout.json"], e01)
            ok &= check("E01 BEAM-1M holdout", tmp / "dominance_holdout.json", e01 / "raw" / "dominance_holdout.json")
            e02 = C02 / "E02-artifact-table"
            run(PY + ["harness/table_e02.py", "--out", tmp / "table.json"], e02)
            ok &= check("E02 coverage artifact (Fig. 4)", tmp / "table.json", e02 / "raw" / "table.json")
        e03 = C02 / "E03-reader-aurc"
        for reader, ref, name in (("reader.jsonl", "aurc.json", "Qwen2.5-3B"), ("reader_q7.jsonl", "aurc_q7.json", "Qwen2.5-7B")):
            code = ("import sys; sys.path.insert(0, sys.argv[1]); import e03_replay, aurc_e03; "
                    "sys.argv = ['aurc_e03.py', '--out', sys.argv[2]]; aurc_e03.main()")
            run(PY + ["-c", code, str(HERE), str(tmp / ref)], e03, {"READER_FILE": reader})
            ok &= check(f"E03 pre-registered AURC verdicts, {name} (Table 2, Figs. 5-6)", tmp / ref, e03 / "raw" / ref)
        run(PY + [str(HERE / "posthoc_lp_split.py"), "--out", str(tmp / "split.json")], ROOT)
        ok &= check("Post-hoc refusal / log-prob split and answer-fixed control (Tables 3 and 6, Fig. 8)", tmp / "split.json", ROOT / "results" / "posthoc_lp_split.json")
        run(PY + [str(HERE / "posthoc_robustness.py"), "--out", str(tmp / "robust.json")], ROOT)
        ok &= check("Post-hoc fixed-coverage risk and leave-one-conversation-out (Table 4)", tmp / "robust.json", ROOT / "results" / "posthoc_robustness.json")
    if a.figures:
        run(PY + [str(HERE / "make_wp_figs.py")], ROOT)
        print("[OK ] figures written to paper/figures/")
    print("ALL REPRODUCED" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
