from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "latex_project" / "figures"

DIALECTS = ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rakhine", "Rajshahi", "Sylhet"]
PRECISION = np.array([95.97, 83.33, 74.09, 82.18, 98.18, 80.71, 71.72]) / 100
RECALL = np.array([82.66, 69.62, 85.51, 84.69, 96.43, 84.64, 78.20]) / 100
F1_SCORE = np.array([88.82, 75.86, 79.39, 83.42, 97.30, 82.63, 74.82]) / 100

# Per-class accuracy is the diagonal correct rate for each dialect, i.e. TP / actual support.
ACCURACY = RECALL.copy()


def main():
    x = np.arange(len(DIALECTS))
    width = 0.19

    fig, ax = plt.subplots(figsize=(12.5, 5.8), dpi=220, facecolor="white")
    ax.set_facecolor("white")

    metrics = [
        ("Accuracy", ACCURACY, "#9467bd"),
        ("Precision", PRECISION, "#1f77b4"),
        ("Recall", RECALL, "#ff7f0e"),
        ("F1-Score", F1_SCORE, "#2ca02c"),
    ]

    for index, (label, values, color) in enumerate(metrics):
        offset = (index - 1.5) * width
        bars = ax.bar(x + offset, values, width, label=label, color=color)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + 0.012,
                f"{value:.2f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
                color="#333333",
            )

    ax.set_title(
        "Per-Dialect Accuracy, Precision, Recall, and F1-Score (BanglaBERT)",
        fontsize=14,
        fontweight="bold",
        pad=12,
        color="#1A1A1A",
    )
    ax.set_xlabel("Dialect", fontsize=11)
    ax.set_ylabel("Score", fontsize=11)
    ax.set_xticks(x)
    ax.set_xticklabels(DIALECTS, rotation=45, ha="right")
    ax.set_ylim(0, 1.08)
    ax.yaxis.grid(True, color="#E3E3E3", linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D7E2", framealpha=0.96)

    fig.tight_layout()
    fig.savefig(OUT / "figure_10_with_accuracy.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "figure_10.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
