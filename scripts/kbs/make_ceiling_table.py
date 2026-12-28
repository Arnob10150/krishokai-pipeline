"""
Builds the ceiling-analysis table and figure: what each legitimate lever buys
on the dialect-identification headline number, and where the 97 % line sits.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CEIL = ROOT / "outputs" / "kbs" / "ceiling"
TAB = ROOT / "release" / "kbs_manuscript" / "tables"
FIG = ROOT / "release" / "kbs_manuscript" / "figures"
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
                     "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
                     "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": GRID, "grid.linewidth": 0.5})
DOUBLE = 7.1


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if Path(p).exists() else None


def main():
    tax = j(CEIL / "opt2_taxonomy.json")
    sub = j(CEIL / "opt3_subsets.json")
    mur = j(CEIL / "opt1_muril.json")
    cur = j(CEIL / "opt4_curve.json")
    comb = j(CEIL / "combined_verdict.json")
    dep = j(ROOT / "outputs/kbs/deployed_test_metrics.json")
    base = dep["deployed_ensemble"]["accuracy"]

    rows = [("Deployed ensemble (8 dialects, full coverage)", "reference", base, "--")]
    if mur:
        rows.append((f"MuRIL top-{mur['ensemble_size']} ensemble (8 dialects, full coverage)",
                     "stronger encoder", mur["test"]["accuracy"],
                     f"+{(mur['test']['accuracy']-base)*100:.2f}"))
    if tax:
        for r in tax[1:]:
            rows.append((f"Coarser taxonomy: {r['taxonomy']}", "fewer, broader classes",
                         r["accuracy"], f"+{(r['accuracy']-base)*100:.2f}"))
    if sub:
        for s in sub["selective"]:
            if s["coverage"] in (0.9, 0.8):
                rows.append((f"Selective prediction at {s['coverage']*100:.0f}\\,\\% coverage",
                             "defers hard queries", s["accuracy"],
                             f"+{(s['accuracy']-base)*100:.2f}"))
    push = ROOT / "outputs" / "kbs" / "push"
    if (push / "final_verdict.json").exists():
        fv = j(push / "final_verdict.json"); cn = j(push / "charngram.json")["test"]
        rows.append(("Character n-gram linear model (8 dialects, full coverage)", "no transformer",
                     cn["accuracy"], f"{(cn['accuracy']-base)*100:+.2f}"))
        rows.append(("Heterogeneous 8-model ensemble (8 dialects, full coverage)", "MuRIL + BanglaBERT-Agri + char n-gram",
                     fv["ensemble8_acc"], f"+{(fv['ensemble8_acc']-base)*100:.2f}"))
        import numpy as np
        g = np.load(ROOT / "outputs/kbs/ceiling/muril_ens.test_gold.npy")
        e = np.load(push / "mean_all.test_probs.npy"); o = np.argsort(-e.max(1)); pr = e.argmax(1)
        for cov in (0.9, 0.8):
            k = int(len(g) * cov); acc = float((pr[o[:k]] == g[o[:k]]).mean())
            rows.append((f"8-model ensemble, selective prediction at {cov*100:.0f}\,\% coverage",
                         "defers hard queries", acc, f"+{(acc-base)*100:.2f}"))
    # The taxonomy x coverage combination on the MuRIL ensemble (95.75 %) is superseded
    # by the heterogeneous-ensemble rows above; it remains visible in fig_ceiling(a).

    body = ["\\begin{table*}[width=\\textwidth,pos=h]",
            "\\caption{Ceiling analysis for dialect identification. Each row is a legitimate way of "
            "raising the headline number, measured on the same held-out split; none reaches 97\\,\\%. "
            "Coarser taxonomies answer an easier question and selective prediction answers fewer "
            "questions, so both trade scope for accuracy.}\\label{tab:ceiling}",
            "\\small",
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}llrr@{}}\\toprule",
            "Configuration & What it changes & Accuracy (\\%) & $\\Delta$ (pts) \\\\\\midrule"]
    for name, what, acc, d in rows:
        body.append(f"{name} & {what} & {acc*100:.2f} & {d} \\\\")
    body += ["\\midrule",
             "\\multicolumn{2}{@{}l}{\\emph{Target}} & 97.00 & \\\\",
             "\\bottomrule\\end{tabular*}\\end{table*}"]
    (TAB / "tab_ceiling.tex").write_text("\n".join(body) + "\n", encoding="utf-8")
    print("wrote tab_ceiling")

    # ── figure: accuracy vs coverage per taxonomy, plus the learning curve ──
    surf = CEIL / "combined_surface.csv"
    n_panels = 2 if cur else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(DOUBLE, 2.4), layout="constrained")
    axes = np.atleast_1d(axes)
    if surf.exists():
        d = pd.read_csv(surf)
        for i, t in enumerate(d.taxonomy.unique()):
            s = d[d.taxonomy == t].sort_values("coverage")
            axes[0].plot(s.coverage * 100, s.accuracy * 100, "-o", ms=3, lw=1.2,
                         color=PAL[i], label=t)
        axes[0].axhline(97, ls="--", lw=0.9, color=PAL[7], label="97 % target")
        axes[0].set_xlabel("Coverage (% of queries answered)")
        axes[0].set_ylabel("Accuracy (%)")
        axes[0].set_title("(a) Accuracy vs. coverage and taxonomy")
        axes[0].legend(frameon=False, fontsize=5.8)
        axes[0].grid(True); axes[0].set_axisbelow(True)
    if cur:
        pts = cur["points"]
        n = np.array([p["n_train"] for p in pts], float)
        a = np.array([p["test_acc"] for p in pts], float) * 100
        axes[1].plot(n, a, "o", ms=4, color=PAL[0], label="measured")
        f = cur.get("fit")
        xs = np.logspace(np.log10(n.min()), np.log10(n.max() * 100), 300)
        if f:
            ys = (f["ceiling_a"] - f["b"] * np.power(xs, -f["c"])) * 100
            axes[1].plot(xs, ys, "-", lw=1.2, color=PAL[1],
                         label=f"power-law fit (asymptote {f['ceiling_a']*100:.1f} %)")
            axes[1].axhline(f["ceiling_a"] * 100, ls=":", lw=0.9, color=PAL[1])
        o = cur.get("optimistic_fit")
        if o:
            ys2 = (1.0 - o["b"] * np.power(xs, -o["c"])) * 100
            axes[1].plot(xs, ys2, "--", lw=1.0, color=PAL[2],
                         label=f"optimistic bound (asymptote 100 %): 97 % at {o['multiple_of_current']:.0f}x data")
            axes[1].axvline(o["n_for_97pct"], ls=":", lw=0.8, color=PAL[2])
        axes[1].axhline(97, ls="--", lw=0.9, color=PAL[7], label="97 % target")
        axes[1].set_xscale("log")
        axes[1].set_xlabel("Training sentences (log)")
        axes[1].set_ylabel("Test accuracy (%)"); axes[1].set_ylim(70, 100)
        axes[1].set_title("(b) Learning curve and extrapolation")
        axes[1].legend(frameon=False, fontsize=5.8, loc="lower right")
        axes[1].grid(True); axes[1].set_axisbelow(True)
    fig.savefig(FIG / "fig_ceiling.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / "fig_ceiling.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote fig_ceiling")


if __name__ == "__main__":
    main()
