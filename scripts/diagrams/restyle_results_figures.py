"""
Rebuild four results figures from verified real data with consistent styling
(single-hue sequential color, fixed strategy colors, direct labels, per-metric
column scaling in the heatmap, N/A hatching for the quota-exhausted Gemini API
rows instead of misleading zeros).

  figure_04.png  BanglaT5 per-dialect BLEU + exact match (data:
                 scripts/evaluation/generate_model_metrics_docx.py constants)
  figure_07.png  LLM qualitative mean scores per model x strategy (was:
                 unreadable 15-box boxplots; per-query distributions live only
                 in the notebook runtime, means are the verified numbers)
  figure_08.png  Model x Strategy heatmap, color scaled PER METRIC so BERTScore
                 (0-1) and BLEU (0-31) are not visually crushed by the 0-5
                 qualitative columns; Gemini rows hatched as N/A
  figure_09.png  LLM generation speed, consistent color + sorted

Previous PNGs preserved in figures/_prev_matplotlib_style/.
"""
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

OUT = Path(__file__).resolve().parents[2] / "release" / "latex_project" / "figures"

INK = "#1A1A1A"
BAR_BLUE = "#5B84C4"      # single hue for magnitude bars
STRAT = {"zero-shot": "#5B84C4", "few-shot": "#E0A458", "chain-of-thought": "#7FAE72"}
NA_GRAY = "#E9E9E9"

MODELS = ["llama-3.2-3b", "deepseek-7b", "deepseek-1.3b", "qwen2.5-1.5b", "gemini-2.5-flash"]
STRATS = ["zero-shot", "few-shot", "chain-of-thought"]
METRICS = ["BERTScore", "BLEU Score", "Completeness", "Correctness", "Conciseness"]

# verified means (notebook benchmark run; identical to tab:llm_strategy_results_main)
DATA = {
    ("llama-3.2-3b", "zero-shot"):        [0.65, 1.82, 5.00, 5.00, 5.00],
    ("llama-3.2-3b", "few-shot"):         [0.55, 2.32, 5.00, 5.00, 5.00],
    ("llama-3.2-3b", "chain-of-thought"): [0.47, 1.70, 5.00, 5.00, 5.00],
    ("deepseek-7b", "zero-shot"):         [0.49, 0.37, 5.00, 4.55, 4.44],
    ("deepseek-7b", "few-shot"):          [0.44, 2.19, 4.85, 4.39, 5.00],
    ("deepseek-7b", "chain-of-thought"):  [0.47, 1.64, 5.00, 5.00, 5.00],
    ("deepseek-1.3b", "zero-shot"):       [0.33, 0.65, 4.28, 3.15, 5.00],
    ("deepseek-1.3b", "few-shot"):        [0.29, 0.55, 3.76, 2.75, 5.00],
    ("deepseek-1.3b", "chain-of-thought"):[0.26, 0.46, 2.93, 1.30, 5.00],
    ("qwen2.5-1.5b", "zero-shot"):        [0.34, 1.00, 3.91, 3.42, 4.40],
    ("qwen2.5-1.5b", "few-shot"):         [0.31, 0.40, 3.97, 3.86, 4.10],
    ("qwen2.5-1.5b", "chain-of-thought"): [0.47, 1.01, 5.00, 5.00, 4.40],
    # Gemini-2.5-Flash: API quota exhausted mid-run -> no valid generations.
    ("gemini-2.5-flash", "zero-shot"):        None,
    ("gemini-2.5-flash", "few-shot"):         None,
    ("gemini-2.5-flash", "chain-of-thought"): None,
}

DIALECTS = ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rakhine", "Rajshahi", "Sylhet"]
T5_BLEU = [18.70, 31.13, 12.86, 4.12, 2.75, 12.74, 26.49]
T5_EXACT = [1.5, 10.1, 1.5, 0.0, 0.0, 2.9, 8.9]
T5_FIDELITY = [79.4, 87.0, 0.0, 54.4, 100.0, 71.2, 62.2]

SPEED = {"deepseek-1.3b": 22.3, "llama-3.2-3b": 18.6, "qwen2.5-1.5b": 17.5,
         "gemini-2.5-flash": 7.5, "deepseek-7b": 0.9}


def style_ax(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#555555", labelsize=9)
    ax.yaxis.grid(True, color="#E3E3E3", lw=0.8)
    ax.set_axisbelow(True)


# ────────────────────────── figure_04: BanglaT5 per dialect ──────────────────
def fig04():
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200)
    panels = [("BLEU score", T5_BLEU, "%.1f", 34),
              ("Exact match (%)", T5_EXACT, "%.1f", 12),
              ("Dialect fidelity (%)", T5_FIDELITY, "%.0f", 112)]
    for ax, (title, vals, fmt, ymax) in zip(axes, panels):
        bars = ax.bar(DIALECTS, vals, color=BAR_BLUE, width=0.62)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + ymax * 0.015, fmt % v,
                    ha="center", va="bottom", fontsize=8.4, color=INK)
        ax.set_title(f"BanglaT5 — {title}", fontsize=11, color=INK, pad=10)
        ax.set_ylim(0, ymax)
        style_ax(ax)
        plt.setp(ax.get_xticklabels(), rotation=35, ha="right")
    fig.tight_layout()
    fig.savefig(OUT / "figure_04.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figure_04.png")


# ─────────────── figure_07: qualitative means per model x strategy ───────────
def fig07():
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=200)
    midx = {"Completeness": 2, "Correctness": 3, "Conciseness": 4}
    models4 = MODELS[:4]                      # gemini rows are N/A
    xs = np.arange(len(models4))
    w = 0.26
    for ax, (title, mi) in zip(axes, midx.items()):
        for si, st in enumerate(STRATS):
            vals = [DATA[(m, st)][mi] for m in models4]
            bars = ax.bar(xs + (si - 1) * w, vals, w * 0.92, color=STRAT[st],
                          label=st if title == "Completeness" else None)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}",
                        ha="center", va="bottom", fontsize=6.8, color="#444444")
        ax.set_title(f"{title} (mean, 0–5)", fontsize=11, color=INK, pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels(models4, fontsize=8.6)
        ax.set_ylim(0, 5.75)
        style_ax(ax)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.text(0.995, 0.02,
             "Gemini-2.5-Flash omitted: API quota exhausted during the run (no valid generations).",
             fontsize=7.6, color="#666666", ha="right", style="italic")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    fig.savefig(OUT / "figure_07.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figure_07.png")


# ───────────────────── figure_08: model x strategy heatmap ───────────────────
def fig08():
    rows = [(m, s) for m in MODELS for s in STRATS]
    vals = np.array([DATA[r] if DATA[r] is not None else [np.nan] * 5 for r in rows])

    # per-metric normalization for COLOR only (annotations show raw values)
    norm = np.full_like(vals, np.nan)
    for j in range(vals.shape[1]):
        col = vals[:, j]
        finite = col[~np.isnan(col)]
        vmax = finite.max() if finite.size else 1.0
        norm[:, j] = col / (vmax if vmax > 0 else 1.0)

    fig, ax = plt.subplots(figsize=(11.5, 8.2), dpi=200)
    cmap = plt.get_cmap("Blues").copy()
    im = ax.imshow(np.ma.masked_invalid(norm), cmap=cmap, vmin=0, vmax=1, aspect="auto")

    # N/A cells: light gray with hatch
    for i, r in enumerate(rows):
        if DATA[r] is None:
            for j in range(5):
                ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, fc=NA_GRAY,
                                           ec="white", hatch="///", lw=0))
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=8,
                        color="#777777")

    fmts = ["%.2f", "%.2f", "%.2f", "%.2f", "%.2f"]
    for i in range(len(rows)):
        for j in range(5):
            v = vals[i, j]
            if not np.isnan(v):
                dark = norm[i, j] > 0.62
                ax.text(j, i, fmts[j] % v, ha="center", va="center", fontsize=8.6,
                        color="white" if dark else INK)

    ax.set_xticks(range(5))
    ax.set_xticklabels(METRICS, fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{m}  /  {s}" for m, s in rows], fontsize=8.8)
    # separators between model groups
    for k in range(1, len(MODELS)):
        ax.axhline(k * 3 - 0.5, color="white", lw=2.5)
    ax.set_title("Model × Strategy Performance Heatmap\n"
                 "(cell color scaled per metric; annotations show raw values)",
                 fontsize=12.5, color=INK, pad=12)
    ax.tick_params(colors="#444444")
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("fraction of per-metric maximum", fontsize=9, color="#555555")
    cb.ax.tick_params(labelsize=8, colors="#555555")
    fig.text(0.01, 0.012,
             "Gemini-2.5-Flash: N/A — API quota exhausted during the benchmark run; "
             "no valid generations were produced.",
             fontsize=8, color="#666666", style="italic")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(OUT / "figure_08.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figure_08.png")


# ───────────────────────── figure_09: generation speed ───────────────────────
def fig09():
    items = sorted(SPEED.items(), key=lambda kv: kv[1])
    names = [k for k, _ in items]
    v = [x for _, x in items]
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=200)
    bars = ax.barh(names, v, color=BAR_BLUE, height=0.58)
    for b, val in zip(bars, v):
        ax.text(val + 0.35, b.get_y() + b.get_height() / 2, f"{val:.1f}",
                va="center", fontsize=9.4, color=INK)
    ax.set_xlabel("tokens per second", fontsize=10, color="#555555")
    ax.set_title("LLM Generation Speed (4-bit local models + Gemini API)",
                 fontsize=11.5, color=INK, pad=10)
    ax.set_xlim(0, 25.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#555555", labelsize=9.4)
    ax.xaxis.grid(True, color="#E3E3E3", lw=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "figure_09.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figure_09.png")


if __name__ == "__main__":
    fig04()
    fig07()
    fig08()
    fig09()
    print("done ->", OUT)
