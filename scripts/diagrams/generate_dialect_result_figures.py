"""
Dialect RESULT figures for the 8-class pooled benchmark, from the real
metrics.json + confusion_matrix.csv produced by retrain_banglabert_8class.py.

Outputs (Book/figures/ and release/latex_project/figures/):
  - dialect_confusion_matrix_8class.png   (poster Fig 3 / book)  row-normalized
  - dialect_per_class_metrics_8class.png  (poster Fig 2 / book)  P/R/F1 grouped
Palette: validated dataviz slots; sequential blue ramp for the matrix.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
# Defaults to the baseline 8-class model. Point at the tuned run explicitly with
# DIALECT_MODEL=models/agri_dialect_classifier_8class_tuned — only after the tuned
# result is confirmed better, so a losing sweep can never be adopted silently.
import os
MODEL = Path(os.environ.get("DIALECT_MODEL",
                            ROOT / "models" / "agri_dialect_classifier_8class"))
OUTS = [ROOT / "Book" / "figures",
        ROOT / "release" / "latex_project" / "figures" / "dialect_8class"]
for o in OUTS:
    o.mkdir(parents=True, exist_ok=True)

INK, SUB, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# sequential blue ramp (dataviz sequential hue, 100->700)
BLUE = LinearSegmentedColormap.from_list("bluramp", ["#f2f7fd", "#cde2fb", "#6da7ec",
                                                     "#2a78d6", "#184f95", "#0d366b"])
CAT = {"P": "#2a78d6", "R": "#eda100", "F1": "#008300"}
plt.rcParams.update({"font.family": "DejaVu Sans",
                     "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": SUB, "ytick.color": SUB})

M = json.loads((MODEL / "metrics.json").read_text(encoding="utf-8"))
CLASSES = M["classes"]
per = M["per_dialect"]
cm = np.array(M["confusion_matrix"], dtype=float)


def save(fig, name):
    for o in OUTS:
        fig.savefig(o / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def confusion():
    n = len(CLASSES)
    row = cm.sum(1, keepdims=True)
    norm = np.divide(cm, row, out=np.zeros_like(cm), where=row > 0)
    fig, ax = plt.subplots(figsize=(8.6, 7.4), dpi=200)
    im = ax.imshow(norm, cmap=BLUE, vmin=0, vmax=1)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=9.5)
    ax.set_yticklabels(CLASSES, fontsize=9.5)
    ax.set_xlabel("Predicted dialect", fontsize=11, labelpad=8)
    ax.set_ylabel("True dialect", fontsize=11, labelpad=8)
    for i in range(n):
        for j in range(n):
            c = int(cm[i, j])
            if c == 0:
                continue
            ax.text(j, i, f"{c}\n{norm[i,j]*100:.0f}%", ha="center", va="center",
                    fontsize=7.6, fontweight="bold" if i == j else "normal",
                    color="white" if norm[i, j] > 0.5 else INK, linespacing=1.0)
    acc = M["test_accuracy"] * 100
    ax.set_title(f"BanglaBERT-Agri dialect classification — confusion matrix\n"
                 f"8 dialects · pooled held-out test · {acc:.1f}% overall accuracy",
                 fontsize=12, fontweight="bold", pad=12)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Row-normalized (recall)", fontsize=9)
    cb.ax.tick_params(labelsize=8)
    fig.tight_layout()
    save(fig, "dialect_confusion_matrix_8class.png")


def per_class():
    order = sorted(CLASSES, key=lambda c: per[c]["f1"], reverse=True)
    P = [per[c]["precision"] for c in order]
    R = [per[c]["recall"] for c in order]
    F = [per[c]["f1"] for c in order]
    x = np.arange(len(order)); w = 0.26
    fig, ax = plt.subplots(figsize=(11.0, 5.4), dpi=200)
    b1 = ax.bar(x - w, P, w, color=CAT["P"], label="Precision", zorder=3)
    b2 = ax.bar(x, R, w, color=CAT["R"], label="Recall", zorder=3)
    b3 = ax.bar(x + w, F, w, color=CAT["F1"], label="F1-score", zorder=3)
    for bars in (b1, b2, b3):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
                    f"{b.get_height()*100:.0f}", ha="center", va="bottom",
                    fontsize=7.4, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={per[c]['support']})" for c in order], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score", fontsize=11)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    macro = M["test_macro_f1"] * 100
    ax.set_title(f"Per-dialect precision, recall, and F1 (8-class pooled benchmark) "
                 f"— macro-F1 {macro:.1f}%", fontsize=12, fontweight="bold", pad=10)
    ax.legend(ncol=3, frameon=False, fontsize=9.5, loc="upper center",
              bbox_to_anchor=(0.5, -0.14))
    fig.tight_layout()
    save(fig, "dialect_per_class_metrics_8class.png")


if __name__ == "__main__":
    confusion()
    per_class()
