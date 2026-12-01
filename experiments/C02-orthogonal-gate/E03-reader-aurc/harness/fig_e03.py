"""E03 figure: risk-coverage curves, Qwen2.5-3B vs Qwen2.5-7B (main pool, n=350), plus the post-hoc gold-in-context table.

Reads raw/aurc.json (3B), raw/aurc_q7.json (7B), raw/gold_diag.json. Prints every plotted number.
Writes figures/fig_e03_risk_coverage.{png,svg} and copies to research/paper-kit/figures/fig10_reader_risk_coverage.*

  python -I harness/fig_e03.py
"""
import json, shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

EXP = Path(__file__).resolve().parent.parent
KIT = EXP.parents[3] / "paper-kit" / "figures"
OUT = EXP / "figures"
OUT.mkdir(exist_ok=True)

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "legend.frameon": False, "svg.fonttype": "none",
})
# Fixed categorical order (reference palette slots 1-5, validated: CVD adj dE >= 9.1). Dash = secondary encoding.
ARMS = [("cascade", "Cascade (floor → speaker)", "#2a78d6", "-"),
        ("prompt", "Prompt-only abstention", "#eb6834", "-"),
        ("dense", "Dense floor", "#1baf7a", "--"),
        ("speaker", "Speaker gate", "#eda100", "-."),
        ("product", "Product (spk × dense)", "#e87ba4", ":")]
REFS = [("oracle", "oracle"), ("random", "random")]


def main():
    A = {"Qwen2.5-3B": json.load(open(EXP / "raw/aurc.json"))["strata"]["main"],
         "Qwen2.5-7B": json.load(open(EXP / "raw/aurc_q7.json"))["strata"]["main"]}
    G = json.load(open(EXP / "raw/gold_diag.json"))
    fig = plt.figure(figsize=(7.2, 5.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[3.0, 1.25], hspace=0.42, wspace=0.12)
    for j, (rd, m) in enumerate(A.items()):
        ax = fig.add_subplot(gs[0, j])
        print(rd, {k: round(v, 3) for k, v in m["aurc"].items()})
        for key, lab in REFS:
            x, y = zip(*m["curves"][key])
            ax.plot(x, y, color=MUTED, lw=1, ls=(0, (2, 2)), zorder=1)
            ax.text(x[-1] - 0.02, y[-1] + (0.035 if key == "random" else -0.06), lab, color=INK2, fontsize=7.5, ha="right")
        for key, lab, col, ls in ARMS[::-1]:
            x, y = zip(*m["curves"][key])
            ax.plot(x, y, color=col, lw=2, ls=ls, label=f"{lab}  {m['aurc'][key]:.3f}", zorder=3 if key == "cascade" else 2)
        ax.set_xlim(0, 1.0)
        ax.set_ylim(0.0, 1.02)
        ax.set_title(f"{rd} reader (prompt refuses {m['prompt_abstain_rate']:.0%})", fontsize=9.5)
        ax.set_xlabel("coverage (share of questions answered)")
        if j == 0:
            ax.set_ylabel("selective risk (wrong / answered)")
        else:
            ax.tick_params(labelleft=False)
        h, l = ax.get_legend_handles_labels()
        ax.legend(h[::-1], l[::-1], loc="lower right", fontsize=7, title="arm  AURC", title_fontsize=7,
                  handlelength=2.4, borderaxespad=0.2)
    # gold-in-context table (post hoc)
    tx = fig.add_subplot(gs[1, :])
    tx.axis("off")
    names = {"loc_ans": "LoCoMo cat 1-4", "lme_ans_kutr": "LME update+temporal", "lme_ans_other": "LME other",
             "all_answerable": "All answerables"}
    cells = []
    for st, nm in names.items():
        s = G["share_gold_in"][st]
        r3, r7 = G["table"]["3B"][st], G["table"]["7B"][st]
        cells.append([nm, str(s["n"]), f"{s['gold_in']:.0%}",
                      f"{r3['acc_forced_in']:.2f} / {r7['acc_forced_in']:.2f}",
                      f"{r3['acc_forced_out']:.2f} / {r7['acc_forced_out']:.2f}",
                      f"{r3['refuse_in']:.0%} / {r7['refuse_in']:.0%}"])
        print(nm, cells[-1])
    cols = ["Answerables", "n", "gold in top-5", "acc. | gold in (3B / 7B)", "acc. | gold out (3B / 7B)",
            "refuses | gold in (3B / 7B)"]
    t = tx.table(cellText=cells, colLabels=cols, loc="center", cellLoc="center", colLoc="center",
                 colWidths=[0.2, 0.06, 0.12, 0.2, 0.2, 0.22])
    t.auto_set_font_size(False)
    t.set_fontsize(7.5)
    t.scale(1, 1.25)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURFACE)
        cell.get_text().set_color(INK if r else INK2)
        if r == len(cells):
            cell.get_text().set_fontweight("bold")
    tx.set_title("Post-hoc diagnostic (not pre-registered): is the gold answer in the 5 turns the reader saw?",
                 fontsize=8.5, fontweight="normal", color=INK2, pad=2)
    fig.suptitle("Reader risk-coverage on the main pool (LoCoMo + LongMemEval, 350 Q, 150 traps)",
                 x=0.06, y=0.985, ha="left", fontsize=10.5, fontweight="bold", color=INK)
    for ext in ("png", "svg"):
        p = OUT / f"fig_e03_risk_coverage.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        if KIT.is_dir():
            shutil.copy(p, KIT / f"fig10_reader_risk_coverage.{ext}")
    print("wrote", OUT / "fig_e03_risk_coverage.png", "| kit copy:", KIT.is_dir())


if __name__ == "__main__":
    main()
