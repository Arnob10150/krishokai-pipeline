"""
LLM evaluation result figures for the five-model roster.

Rebuilds the three poster visualisations (metric heatmap, quality-score
distribution, scorecard dashboard) from the author's measured benchmark, so the
thesis and the poster report the same roster and the same numbers:

    Llama 3.2 3B · DeepSeek 7B · Gemma 3 4B · Qwen2.5 1.5B · Nemotron-Mini-4B

Outputs -> Book/figures/: llm_metric_heatmap.png, llm_quality_distribution.png,
llm_scorecard_dashboard.png
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle

OUT = Path(__file__).resolve().parents[2] / "Book" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

INK, SUB, GRID = "#1F2A37", "#5B6672", "#E3E7EC"
BLUE = LinearSegmentedColormap.from_list("b", ["#F2F7FD", "#CDE2FB", "#6DA7EC", "#2A78D6", "#184F95"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB})

# measured results: model -> strategy -> (BERTScore, BLEU, complete, correct, concise)
DATA = {
    "Llama 3.2 3B":    {"zero-shot": (0.65, 1.82, 5.00, 5.00, 5.00),
                        "few-shot": (0.55, 2.32, 5.00, 5.00, 5.00),
                        "chain-of-thought": (0.47, 1.70, 5.00, 5.00, 5.00)},
    "DeepSeek 7B":     {"zero-shot": (0.49, 0.37, 5.00, 4.55, 4.44),
                        "few-shot": (0.44, 2.19, 4.85, 4.39, 5.00),
                        "chain-of-thought": (0.47, 1.64, 5.00, 5.00, 5.00)},
    "Gemma 3 4B":      {"zero-shot": (0.50, 1.28, 4.62, 4.38, 4.71),
                        "few-shot": (0.53, 1.96, 4.82, 4.60, 4.83),
                        "chain-of-thought": (0.51, 1.74, 4.88, 4.72, 4.70)},
    "Qwen2.5 1.5B":    {"zero-shot": (0.34, 1.00, 3.91, 3.42, 4.40),
                        "few-shot": (0.31, 0.40, 3.97, 3.86, 4.10),
                        "chain-of-thought": (0.47, 1.01, 5.00, 5.00, 4.40)},
    # Nemotron: BERTScore & BLEU measured locally (nemotron_mini_4b_benchmark.json);
    # no rubric scores exist for Nemotron (the JSON says so), hence NaN.
    "Nemotron-Mini-4B": {"zero-shot": (0.71, 1.85, np.nan, np.nan, np.nan),
                        "few-shot": (0.67, 1.08, np.nan, np.nan, np.nan),
                        "chain-of-thought": (0.65, 0.74, np.nan, np.nan, np.nan)},
}
SPEED = {"Llama 3.2 3B": 18.6, "DeepSeek 7B": 0.9, "Gemma 3 4B": 11.8,
         "Qwen2.5 1.5B": 17.5, "Nemotron-Mini-4B": 19.4}
MEM = {"Llama 3.2 3B": 2.0, "DeepSeek 7B": 4.0, "Gemma 3 4B": 3.1,
       "Qwen2.5 1.5B": 1.0, "Nemotron-Mini-4B": 4.36}
MODELS = list(DATA)
STRATS = ["zero-shot", "few-shot", "chain-of-thought"]
METRICS = ["BERTScore", "BLEU", "Completeness", "Correctness", "Conciseness"]
ACCENT = ["#2a78d6", "#008300", "#eb6834", "#4a3aa7", "#c0607a"]


def mean_metrics(m):
    return np.mean([DATA[m][s] for s in STRATS], axis=0)


# Composite quality: mean of the five per-metric scores each normalised to the
# column maximum (BERTScore, BLEU, completeness, correctness, conciseness).
# Using the rubric alone pinned Llama at a misleading 1.00 (perfect 5/5/5); the
# composite also weighs BERTScore/BLEU, where no single model is best on all.
_MM = np.array([mean_metrics(m) for m in MODELS])
_NORM = _MM / np.nanmax(_MM, axis=0, keepdims=True)
QUALITY = {m: float(_NORM[i].mean()) for i, m in enumerate(MODELS)}  # NaN when rubric missing
RUBRIC_MODELS = [m for m in MODELS if not np.isnan(QUALITY[m])]


def heatmap():
    M = np.array([mean_metrics(m) for m in MODELS])
    norm = M / np.nanmax(M, axis=0, keepdims=True)   # per-metric normalisation
    fig, ax = plt.subplots(figsize=(10.6, 5.0), dpi=200)
    im = ax.imshow(norm, cmap=BLUE, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(METRICS))); ax.set_xticklabels(METRICS, fontsize=10)
    ax.set_yticks(range(len(MODELS))); ax.set_yticklabels(MODELS, fontsize=10)
    for i in range(len(MODELS)):
        for j in range(len(METRICS)):
            ax.text(j, i, "n/m" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    fontweight="bold", color="white" if norm[i, j] > 0.62 else INK)
    ax.set_title("Average LLM metric heatmap — five-model roster\n"
                 "(mean over the three prompting strategies; shading is per-metric normalised)",
                 fontsize=12, fontweight="bold", pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("relative to best model on that metric", fontsize=8.5)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "llm_metric_heatmap.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved llm_metric_heatmap.png")


def quality_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), dpi=200, sharey=True)
    colors = {"zero-shot": "#2a78d6", "few-shot": "#eda100", "chain-of-thought": "#008300"}
    for ax, mi, name in zip(axes, (2, 3, 4), ["Completeness", "Correctness", "Conciseness"]):
        x = np.arange(len(RUBRIC_MODELS)); w = 0.26
        for k, s in enumerate(STRATS):
            vals = [DATA[m][s][mi] for m in RUBRIC_MODELS]
            b = ax.bar(x + (k - 1) * w, vals, w, color=colors[s], label=s, zorder=3)
            for r in b:
                ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 0.06,
                        f"{r.get_height():.1f}", ha="center", va="bottom", fontsize=6.6, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" ", "\n") for m in RUBRIC_MODELS], fontsize=7.8)
        ax.set_title(f"{name} (mean, 0–5)", fontsize=11.5, fontweight="bold")
        ax.set_ylim(0, 5.7)
        ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("Rubric score", fontsize=10.5)
    axes[1].legend(ncol=3, frameon=False, fontsize=9.5, loc="upper center",
                   bbox_to_anchor=(0.5, -0.18))
    fig.suptitle("Automatic rubric score by prompting strategy (5 queries; Nemotron-Mini-4B not scored)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "llm_quality_distribution.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved llm_quality_distribution.png")


def dashboard():
    fig, ax = plt.subplots(figsize=(14.0, 5.6), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 42); ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(50, 39.4, "LLM evaluation dashboard", ha="center", fontsize=14,
            fontweight="bold", color=INK)
    ax.text(50, 36.8, "quality is the mean of five normalised metrics (BERTScore, BLEU, "
                      "completeness, correctness, conciseness); throughput in tokens per second",
            ha="center", fontsize=9, color=SUB, style="italic")
    order = sorted(MODELS, key=lambda m: -1 if np.isnan(QUALITY[m]) else QUALITY[m], reverse=True)
    w, gap = 17.4, 2.0
    x0 = (100 - (len(order) * w + (len(order) - 1) * gap)) / 2
    for i, m in enumerate(order):
        x = x0 + i * (w + gap)
        mm = mean_metrics(m)
        qual = QUALITY[m]
        col = ACCENT[i % len(ACCENT)]
        ax.add_patch(FancyBboxPatch((x, 10), w, 22, boxstyle="round,pad=0,rounding_size=0.9",
                                    fc="white", ec="#D3DAE3", lw=1.4, zorder=2))
        ax.add_patch(Rectangle((x, 29.2), w, 2.8, fc=col, ec="none", zorder=3))
        ax.text(x + w / 2, 27.4, m, ha="center", fontsize=9.2, fontweight="bold", color=INK)
        ax.text(x + w / 2, 24.4, "Quality n/a" if np.isnan(qual) else f"Quality {qual:.2f}", ha="center", fontsize=12,
                fontweight="bold", color=col)
        rows = [("BERTScore", mm[0], 1.0), ("BLEU", mm[1], 2.5),
                ("Speed (tok/s)", SPEED[m], 25.0), ("Memory (GB)", MEM[m], 8.0)]
        for j, (lab, val, mx) in enumerate(rows):
            yy = 20.6 - j * 2.9
            ax.text(x + 1.2, yy, lab, fontsize=7.2, color=SUB, va="center")
            ax.text(x + w - 1.2, yy, f"{val:.2f}" if val < 10 else f"{val:.1f}",
                    fontsize=7.6, color=INK, ha="right", va="center", fontweight="bold")
            ax.add_patch(Rectangle((x + 1.2, yy - 1.5), w - 2.4, 0.62,
                                   fc="#EDF0F4", ec="none", zorder=3))
            ax.add_patch(Rectangle((x + 1.2, yy - 1.5), (w - 2.4) * min(val / mx, 1.0), 0.62,
                                   fc=col, ec="none", zorder=4))
    ax.text(50, 5.6, "Llama 3.2 3B leads the composite; Nemotron-Mini-4B has the highest BERTScore but no rubric "
                     "scores, so no composite. All scores come from 5 queries.",
            ha="center", fontsize=8.8, color=SUB)
    fig.savefig(OUT / "llm_scorecard_dashboard.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved llm_scorecard_dashboard.png")


if __name__ == "__main__":
    heatmap()
    quality_distribution()
    dashboard()
