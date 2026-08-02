from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "latex_project" / "figures" / "llm_full_five_model_evaluation" / "attractive"
OUT.mkdir(parents=True, exist_ok=True)

matplotlib.rcParams["font.family"] = "DejaVu Sans"
matplotlib.rcParams["mathtext.fontset"] = "dejavusans"

BG = "#F7FAFC"
INK = "#172033"
MUTED = "#607086"
BLUE = "#3E6FB6"
GREEN = "#2F9E73"
ORANGE = "#E39A38"
PURPLE = "#7A64B0"
LINE = "#CBD5E1"


def card(ax, xy, width, height, title, body, color):
    x, y = xy
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            width,
            height,
            boxstyle="round,pad=0.018,rounding_size=0.035",
            facecolor="white",
            edgecolor=LINE,
            linewidth=1.4,
        )
    )
    ax.add_patch(
        FancyBboxPatch(
            (x, y + height - 0.12),
            width,
            0.12,
            boxstyle="round,pad=0.018,rounding_size=0.035",
            facecolor=color,
            edgecolor=color,
            linewidth=0,
        )
    )
    ax.text(x + 0.035, y + height - 0.065, title, color="white", fontsize=13,
            fontweight="bold", va="center")
    ax.text(x + 0.035, y + height - 0.155, body, color=INK, fontsize=10.4,
            va="top", linespacing=1.35)


def build():
    fig, ax = plt.subplots(figsize=(13.5, 7.2), dpi=240, facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(0.5, 0.93, "LLM Dashboard Evaluation Equation",
             ha="center", va="center", fontsize=23, fontweight="bold", color=INK)
    fig.text(0.5, 0.875, "How the dashboard quality and prompt-strategy scores are measured",
             ha="center", va="center", fontsize=11, color=MUTED)

    ax.text(
        0.5,
        0.735,
        r"$Quality(m)=\frac{1}{5}\sum_{i=1}^{5}\frac{\overline{x}_{m,i}}{\max_{k}(\overline{x}_{k,i})}$",
        ha="center",
        va="center",
        fontsize=28,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.55", facecolor="white", edgecolor=LINE, linewidth=1.4),
    )

    card(
        ax,
        (0.07, 0.42),
        0.26,
        0.20,
        "1. Average Metrics",
        "For each model, average each metric\nover all prompt strategies:\nzero-shot, few-shot, CoT.",
        BLUE,
    )
    card(
        ax,
        (0.37, 0.42),
        0.26,
        0.20,
        "2. Normalize",
        "Each metric is divided by the\nbest model score for that metric,\nso all metrics become comparable.",
        GREEN,
    )
    card(
        ax,
        (0.67, 0.42),
        0.26,
        0.20,
        "3. Final Score",
        "The five normalized metrics are\naveraged into one dashboard\nquality score per LLM.",
        ORANGE,
    )

    ax.text(
        0.5,
        0.305,
        "Metrics used: BERTScore, BLEU, Completeness, Correctness, Conciseness",
        ha="center",
        va="center",
        fontsize=11,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=LINE),
    )

    ax.text(
        0.5,
        0.185,
        r"$PromptScore(m,s)=mean(BERT/0.65,\ BLEU/2.32,\ Completeness/5,\ Correctness/5,\ Conciseness/5)$",
        ha="center",
        va="center",
        fontsize=15,
        color=PURPLE,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor=LINE),
    )

    ax.text(
        0.5,
        0.075,
        "Shortly: higher score = stronger answer quality after normalizing all metrics to the best observed model.",
        ha="center",
        va="center",
        fontsize=10.5,
        color=MUTED,
    )

    for ext in ("png", "pdf", "svg"):
        fig.savefig(OUT / f"llm_dashboard_evaluation_equation.{ext}",
                    bbox_inches="tight", facecolor=BG, dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    build()
    print(f"generated LLM dashboard equation figure at {OUT}")
