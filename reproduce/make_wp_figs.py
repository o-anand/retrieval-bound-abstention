"""Data figures F1-F6 for the paper. Every plotted number is parsed from a frozen result file; nothing is typed
in by hand, and each value is printed so it can be checked against its source.

  python -I research/paper-kit/whitepaper/make_wp_figs.py

Writes figures/F<n>_<name>.pdf (vector, fonts embedded, for LaTeX) and .png (300 dpi preview).
Sources (all under research/queryshift-memory-v2/experiments/C02-orthogonal-gate/ unless noted):
  F1  E01-gate-regimes/results.md, "## 2. Numbers per regime"
  F2  E02-artifact-table/results.md, first table
  F3  E03-reader-aurc/raw/aurc.json, aurc_q7.json  (strata.main.curves / aurc)
  F4  same files (strata.main.diff, decision)
  F5  E03-reader-aurc/raw/gold_diag.json           (POST-HOC)
  F6  research/paper-kit/whitepaper/analysis/posthoc_lp_split.json + gold_diag.json  (POST-HOC)
Style: academic publication preset. Serif text (Times New Roman, falling back to STIX / DejaVu Serif) to match the
Times body of the paper; navy / crimson / charcoal / slate with distinct line styles and markers, so every series is
identifiable in grayscale; 0.5pt light horizontal gridlines; 0.7pt dark left and bottom axes only. Each figure is drawn
at its printed width (ACL column 7.7 cm, text width 16 cm), so 8pt in matplotlib is 8pt on the page.
"""
import json, re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
WP = ROOT / "paper"
C02 = ROOT / "experiments" / "C02-orthogonal-gate"
E03 = C02 / "E03-reader-aurc" / "raw"
OUT = WP / "figures"
OUT.mkdir(exist_ok=True)

COL, FULL = 3.03, 6.3  # inches: one ACL column, full text width
NAVY, CRIMSON, CHAR, SLATE = "#1B365D", "#8B2635", "#2D3748", "#64748B"
REF, LIGHT, INK, MUTED, GRID, AXIS = "#A3A3A3", "#C9CED6", "#1A1A1A", "#595959", "#E5E5E5", "#333333"
SURFACE = "#ffffff"
BLUE = NAVY  # bars and points that show a dense / retrieval quantity
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Nimbus Roman", "TeX Gyre Termes", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "axes.titlesize": 8.5, "axes.titleweight": "normal", "axes.titlelocation": "center",
    "axes.titlepad": 4, "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.7, "xtick.color": AXIS, "ytick.color": AXIS,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "xtick.major.size": 3, "ytick.major.size": 3, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42,
    "savefig.dpi": 300, "lines.solid_capstyle": "butt", "lines.dash_capstyle": "butt",
})
# entity -> (label, color, linestyle, marker, line width); fixed across every figure
ARM = {
    "prompt": ("Prompt-only (reader)", CRIMSON, "-", "o", 1.5),
    "cascade": ("Cascade (floor → speaker)", CHAR, "-", "s", 1.2),
    "dense": ("Dense floor", NAVY, "--", "^", 1.1),
    "product": ("Product (spk × dense)", SLATE, "-.", "D", 1.1),
    "speaker": ("Speaker check", CHAR, ":", "v", 1.3),
    "provenance": ("Provenance (reader, exploratory)", CRIMSON, "--", "P", 1.1),
}
NUM = r"[+-−]?\.?\d*\.\d+"
CI = re.compile(rf"({NUM}) \[({NUM}), ({NUM})\]")


def fnum(s):
    return float(s.replace("−", "-"))


def ci(cell):
    m = CI.search(cell.replace("*", ""))
    if not m:
        raise ValueError(f"no 'v [lo, hi]' in {cell!r}")
    return tuple(fnum(x) for x in m.groups())


def rows(path, heading=None):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith(heading)) if heading else 0
    while not lines[i].startswith("|"):
        i += 1
    out = []
    for l in lines[i + 2:]:
        if not l.startswith("|"):
            break
        out.append([c.strip() for c in l.strip().strip("|").split("|")])
    return out


def show(tag, v):
    print(f"  {tag}: {v}")


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {name}")


def err(ax, x, v, lo, hi, color, marker, horizontal=False, ms=4.5, mfc=None):
    kw = dict(fmt=marker, color=color, ms=ms, mec=color, mew=0.9, elinewidth=0.9, capsize=2, capthick=0.8,
              mfc=mfc or color, zorder=3)
    if horizontal:
        ax.errorbar(v, x, xerr=[[v - lo], [hi - v]], **kw)
    else:
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], **kw)


def legend_handles(keys, line=False, short=False):
    out = []
    for k in keys:
        lab, c, ls, mk, lw = ARM[k]
        out.append(Line2D([], [], color=c, ls=ls if line else "", lw=lw, marker=mk, ms=3.5 if line else 4.5,
                          label=lab.split(" (")[0] if short else lab))
    return out


# ---------- F1: no gate works across trap types (one column) ----------
def f1():
    print("F1")
    t = rows(C02 / "E01-gate-regimes/results.md", "## 2. Numbers per regime")
    names = {"R1-locomo": "R1 swap\nLoCoMo", "R2-lme": "R2 absence\nLME", "R2-beam": "R2 absence\nBEAM",
             "R3-lme": "R3 near-miss\nLME"}
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    for j, g in enumerate(("dense", "speaker", "product")):
        lab, c, ls, mk, _ = ARM[g]
        for i, r in enumerate(t):
            v, lo, hi = ci(r[1 + j])
            show(f"{r[0]} {g}", (v, lo, hi))
            err(ax, i + (j - 1) * 0.22, v, lo, hi, c, mk)
    ax.axhline(0.5, color=REF, lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.text(0.5, 0.493, "chance", color=MUTED, fontsize=7, va="top", ha="center")
    ax.set_xticks(range(len(t)), [names.get(r[0], r[0]) for r in t])
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("AUROC (answerable vs. trap)")
    ax.set_ylim(0.25, 0.85)
    ax.legend(handles=legend_handles(["dense", "speaker", "product"], short=True), loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=3, handletextpad=0.3, columnspacing=1.2, borderaxespad=0.2)
    save(fig, "F1_gate_auroc_by_regime")


# ---------- F2: the .948 coverage artifact (full width) ----------
def f2():
    print("F2")
    t = {r[0].split()[0]: r for r in rows(C02 / "E02-artifact-table/results.md")}
    pick = [("A1", "LME _abs, partial coverage\n(as previously reported)"), ("A2", "LME _abs, full coverage"),
            ("B1", "BEAM absence (coherent haystack)"), ("C4", "LME same-haystack near-miss")]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 2.1), gridspec_kw={"width_ratios": [1.45, 1]})
    for i, (k, lab) in enumerate(pick):
        v, lo, hi = ci(t[k][2])
        show(f"{k} auroc", (v, lo, hi))
        col = REF if k == "A1" else BLUE
        err(ax, len(pick) - 1 - i, v, lo, hi, col, "o", horizontal=True, mfc=SURFACE if k == "A1" else None)
        ax.text(hi + 0.012, len(pick) - 1 - i, f"{v:.3f}".lstrip("0"), va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(pick)), [p[1] for p in reversed(pick)])
    ax.tick_params(axis="y", length=0)
    ax.axvline(0.5, color=REF, lw=0.8, ls=(0, (4, 2)))
    ax.set_xlim(0.4, 1.05)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("dense top-1 AUROC [95% CI]")
    ax.set_title("(a) Absence AUROC by embedding coverage")
    for i, k in enumerate(("A1", "A2")):
        a, tr = (fnum(x) for x in t[k][4].split("/"))
        show(f"{k} mean top-1 ans/trap", (a, tr))
        y = 1 - i
        bx.plot([tr, a], [y, y], color=LIGHT, lw=1.2, zorder=1)
        bx.plot(tr, y, "s", color=CHAR, ms=4.5, zorder=3)
        bx.plot(a, y, "o", color=BLUE, ms=4.5, zorder=3)
        bx.text(tr, y + 0.2, f"trap {tr:.3f}".replace("0.", "."), ha="center", fontsize=7.5)
        bx.text(a, y - 0.34, f"answerable {a:.3f}".replace("0.", "."), ha="center", fontsize=7.5)
    bx.set_yticks([1, 0], ["partial", "full"])
    bx.tick_params(axis="y", length=0)
    bx.set_ylim(-0.6, 1.6)
    bx.set_xlim(0.2, 0.62)
    bx.grid(axis="y", visible=False)
    bx.set_xlabel("mean top-1 cosine similarity")
    bx.set_title("(b) Mean top-1 similarity")
    fig.tight_layout(w_pad=1.5)
    save(fig, "F2_coverage_artifact")


def load_aurc():
    return {"Qwen2.5-3B": json.load(open(E03 / "aurc.json", encoding="utf-8")),
            "Qwen2.5-7B": json.load(open(E03 / "aurc_q7.json", encoding="utf-8"))}


# ---------- F3: risk-coverage (full width) ----------
MIN_COV, MIN_N = 0.03, 10  # display only: hide the first points, where risk is a mean over < 10 answered questions


def trim(curve, n):
    return [(x, y) for x, y in curve if x >= MIN_COV or x * n >= MIN_N]


def f3():
    print("F3")
    A = load_aurc()
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.45), sharey=True)
    draw = ["speaker", "product", "dense", "cascade", "prompt"]  # back to front
    for p, (ax, (rd, res)) in enumerate(zip(axes, A.items())):
        m = res["strata"]["main"]
        n = m["n"]
        for ref, ls in (("random", ":"), ("oracle", "--")):
            xs, ys = zip(*trim(m["curves"][ref], n))
            ax.plot(xs, ys, color=REF, lw=0.8, ls=ls, zorder=1)
            ax.text(0.99, ys[-6] + (0.03 if ref == "random" else -0.065), ref, color=MUTED, fontsize=7, ha="right",
                    style="italic")
        for z, k in enumerate(draw):
            lab, c, ls, mk, lw = ARM[k]
            xs, ys = zip(*trim(m["curves"][k], n))
            ax.plot(xs, ys, color=c, ls=ls, lw=lw, marker=mk, ms=3, markevery=(z, 6), zorder=2 + z)
            show(f"{rd} {k} aurc", round(m["aurc"][k], 3))
        # one legend per panel: line + marker swatches with AURC, best to worst
        ranked = sorted(draw, key=lambda k: m["aurc"][k])
        hs = [Line2D([], [], color=ARM[k][1], ls=ARM[k][2], lw=ARM[k][4], marker=ARM[k][3], ms=3) for k in ranked]
        blank = [Line2D([], [], alpha=0) for _ in ranked]
        labels = [ARM[k][0].split(" (")[0] for k in ranked] + [f"{m['aurc'][k]:.3f}".lstrip("0") for k in ranked]
        leg = ax.legend(hs + blank, labels, ncol=2, loc="lower right", title="AURC (lower is better)", fontsize=7,
                        title_fontsize=7, frameon=True, fancybox=False, framealpha=1, facecolor=SURFACE,
                        edgecolor="#BFBFBF", handlelength=2.6, handletextpad=0.5, columnspacing=-1.6, borderpad=0.5,
                        labelspacing=0.25, borderaxespad=0.4)
        leg.get_frame().set_linewidth(0.5)
        leg.set_zorder(10)
        ax.set_title(f"({'ab'[p]}) {rd} reader")
        ax.set_xlabel("coverage (fraction of questions answered)")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("selective risk (errors / answered)")
    fig.tight_layout(w_pad=1.2)
    save(fig, "F3_risk_coverage")


# ---------- F4: pre-registered verdicts as a forest plot (full width) ----------
VERDICT = {"WIN": "Win", "LOSE": "Lose", "INCONCLUSIVE": "Inconclusive", "NO_DIFFERENCE": "No diff."}


def f4():
    print("F4")
    A = load_aurc()
    base = ["prompt", "dense", "speaker", "product"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 1.95), sharey=True)
    for p, (ax, (rd, res)) in enumerate(zip(axes, A.items())):
        d, dec = res["strata"]["main"]["diff"], res["decision"]["vs"]
        ax.axvspan(-0.02, 0.02, color="#EEEEEE", lw=0, zorder=0)
        ax.axvline(0, color=AXIS, lw=0.7, zorder=1)
        for i, b in enumerate(base):
            r = d[f"cascade-{b}"]
            v, (lo, hi) = r["diff"], r["ci"]
            show(f"{rd} cascade-{b}", (round(v, 3), round(lo, 3), round(hi, 3), dec[b]))
            y = len(base) - 1 - i
            err(ax, y, v, lo, hi, ARM[b][1], ARM[b][3], horizontal=True)
            strong = dec[b] in ("WIN", "LOSE")
            ax.annotate(VERDICT[dec[b]], xy=(1.02, (y + 1.2) / 4.7), xycoords="axes fraction", va="center", ha="left",
                        fontsize=6.5, color=INK if strong else MUTED)
        ax.set_title(f"({'ab'[p]}) {rd} reader")
        ax.set_xlim(-0.14, 0.27)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("ΔAURC, cascade − baseline")
    axes[0].set_yticks(range(len(base)), ["vs. " + ARM[b][0].split(" (")[0].lower() for b in reversed(base)])
    axes[0].tick_params(axis="y", length=0)
    for ax in axes:
        ax.text(-0.026, -0.85, "← better", fontsize=6.5, color=MUTED, ha="right")
        ax.text(0.026, -0.85, "worse →", fontsize=6.5, color=MUTED, ha="left")
    axes[0].set_ylim(-1.2, 3.5)
    fig.tight_layout(w_pad=4.5)
    save(fig, "F4_preregistered_verdicts")


# ---------- F5: retrieval ceiling (post hoc; one column, two stacked panels) ----------
def f5():
    print("F5")
    G = json.load(open(E03 / "gold_diag.json", encoding="utf-8"))["table"]
    strata = [("loc_ans", "LoCoMo\ncat. 1–4"), ("lme_ans_kutr", "LME update\n+ temporal"), ("lme_ans_other", "LME\nother"),
              ("all_answerable", "All\nanswerables")]
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(COL, 3.9))
    for i, (k, lab) in enumerate(strata):
        r = G["3B"][k]
        share = r["n_in"] / r["n"]
        show(f"{k} gold-in share", (r["n_in"], r["n"], round(share, 3)))
        ax.bar(i, share, width=0.6, color=BLUE if k != "all_answerable" else CHAR, zorder=2)
        ax.text(i, share + 0.025, f"{share:.0%}", ha="center", fontsize=7)
    ax.set_xticks(range(len(strata)), [s[1] for s in strata])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 1)
    ax.set_ylabel("fraction with gold in top-5")
    ax.set_title("(a) Gold answer in the retrieved context")
    x = 0
    ticks = []
    for rd in ("3B", "7B"):
        r = G[rd]["all_answerable"]
        for j, (key, lab, c) in enumerate((("acc_forced_in", "gold in", BLUE), ("acc_forced_out", "gold out", LIGHT))):
            v = r[key]
            show(f"{rd} {key}", round(v, 3))
            bx.bar(x + j * 0.42, v, width=0.38, color=c, zorder=2)
            bx.text(x + j * 0.42, v + 0.025, f"{v:.2f}".lstrip("0"), ha="center", fontsize=7)
        ticks.append((x + 0.21, f"Qwen2.5-{rd}"))
        x += 1.3
    bx.set_xticks([t[0] for t in ticks], [t[1] for t in ticks])
    bx.tick_params(axis="x", length=0)
    bx.set_ylabel("forced-answer accuracy")
    bx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="gold in context"),
                       plt.Rectangle((0, 0), 1, 1, color=LIGHT, label="gold not retrieved")],
              loc="upper left", handlelength=1.2)
    bx.set_ylim(0, 1.05)
    bx.set_title("(b) Accuracy with and without the gold answer")
    fig.tight_layout(h_pad=1.0)
    save(fig, "F5_retrieval_ceiling")


# ---------- F6: refusal vs log-probability (post hoc; full width) ----------
def f6():
    print("F6")
    P = json.load(open(ROOT / "results/posthoc_lp_split.json", encoding="utf-8"))["readers"]
    G = json.load(open(E03 / "gold_diag.json", encoding="utf-8"))["table"]
    arms = [("refusal_only", "Refusal only", CRIMSON, "o", SURFACE), ("lp_only", "Log-prob. only", CRIMSON, "s", SURFACE),
            ("prompt", "Refusal + log-prob.\n(prompt-only)", CRIMSON, "o", None), ("cascade", "Cascade", CHAR, "s", None)]
    fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.2), gridspec_kw={"width_ratios": [1, 0.8, 1.0]})
    for p, (ax, (rd, tag)) in enumerate(zip(axes[:2], (("qwen2.5-3b", "Qwen2.5-3B"), ("qwen2.5-7b", "Qwen2.5-7B")))):
        r = P[rd]
        for ref, ls in (("oracle", "--"), ("random", ":")):
            ax.axvline(r["aurc"][ref], color=REF, lw=0.8, ls=ls, zorder=1)
            ax.text(r["aurc"][ref] + (0.006 if ref == "oracle" else -0.006), len(arms) - 0.45, ref, color=MUTED, fontsize=6.5,
                    ha="left" if ref == "oracle" else "right", style="italic")
        for i, (k, lab, c, mk, mfc) in enumerate(arms):
            v, (lo, hi) = r["aurc"][k], r["ci"][k]
            show(f"{rd} {k}", (round(v, 3), round(lo, 3), round(hi, 3)))
            err(ax, len(arms) - 1 - i, v, lo, hi, c, mk, horizontal=True, mfc=mfc)
        ax.set_title(f"({'ab'[p]}) {tag}")
        ax.set_xlim(0.45, 0.9)
        ax.set_ylim(-0.6, len(arms) - 0.1)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("AURC (lower is better)")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(len(arms)), [a[1] for a in reversed(arms)])
    axes[1].set_yticks(range(len(arms)), [""] * len(arms))
    cx = axes[2]
    conds = [("gold in", lambda rd: G[rd]["all_answerable"]["refuse_in"]),
             ("gold out", lambda rd: G[rd]["all_answerable"]["refuse_out"]),
             ("trap", lambda rd: P["qwen2.5-" + rd.lower()]["refusal_rate_trap"])]
    for j, (lab, fn) in enumerate(conds):
        for k, (rd, c) in enumerate((("3B", LIGHT), ("7B", BLUE))):
            v = fn(rd)
            show(f"refusal {rd} {lab}", round(v, 3))
            cx.bar(j + (k - 0.5) * 0.38, v, width=0.34, color=c, zorder=2)
            cx.text(j + (k - 0.5) * 0.38, v + 0.02, f"{v:.0%}".replace("%", ""), ha="center", fontsize=6.5)
    cx.set_xticks(range(3), ["answerable,\ngold in", "answerable,\ngold out", "trap"])
    cx.tick_params(axis="x", length=0)
    cx.set_ylim(0, 1.25)
    cx.set_yticks([0, 0.5, 1], ["0", "50", "100"])
    cx.set_title("(c) Refusal rate (%)")
    cx.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=LIGHT, label="3B"),
                       plt.Rectangle((0, 0), 1, 1, color=BLUE, label="7B")], loc="upper left", ncol=2,
              bbox_to_anchor=(0, 1.02), handlelength=1, columnspacing=0.8)
    fig.tight_layout(w_pad=1.0)
    save(fig, "F6_refusal_vs_logprob")


if __name__ == "__main__":
    f1(); f2(); f3(); f4(); f5(); f6()
