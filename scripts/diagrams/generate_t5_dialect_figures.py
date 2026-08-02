"""
BanglaT5 8-class dialect result figures, from the real
models/fine_tuned_banglat5_dialect_8class/metrics.json + training log.

Outputs (Book/figures/ + release figures):
  - t5_per_dialect_8class.png        (Fig 9: per-dialect SacreBLEU + fidelity)
  - t5_output_confusion_8class.png   (Fig 4: BanglaBERT classifying T5 outputs)
  - t5_training_curves_8class.png    (Fig: loss + BLEU/epoch, from the log)
"""
from __future__ import annotations
import json
import re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[2]
# Defaults to the original 8-class run. Point at a tuned run explicitly, e.g.
#   T5_MODEL=models/fine_tuned_banglat5_dialect_8class_tuned  (stage 1)
#   T5_MODEL=models/fine_tuned_banglat5_dialect_8class_tuned2 (stage 2)
# Explicit-by-default so a losing sweep can never be adopted silently.
import os
MODEL = Path(os.environ.get("T5_MODEL",
                            ROOT / "models" / "fine_tuned_banglat5_dialect_8class"))
LOG = Path(os.environ.get("T5_LOG", ROOT / "logs" / "t5_8class.log"))
OUTS = [ROOT / "Book" / "figures", ROOT / "release" / "latex_project" / "figures" / "dialect_8class"]
for o in OUTS:
    o.mkdir(parents=True, exist_ok=True)

INK, SUB, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
BLEU_C, FID_C = "#2a78d6", "#eb6834"
YLORRD = LinearSegmentedColormap.from_list("ylorrd", ["#fffde7", "#fed976", "#fd8d3c",
                                                     "#e31a1c", "#800026"])
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK,
                     "axes.labelcolor": INK, "xtick.color": SUB, "ytick.color": SUB})

M = json.loads((MODEL / "metrics.json").read_text(encoding="utf-8"))
CLASSES = M["classes"]
per = M["per_dialect"]


def save(fig, name):
    for o in OUTS:
        fig.savefig(o / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def per_dialect():
    order = sorted([c for c in CLASSES if c in per], key=lambda c: per[c]["fidelity_pct"], reverse=True)
    bleu = [per[c]["bleu"] for c in order]
    fid = [per[c]["fidelity_pct"] for c in order]
    x = np.arange(len(order)); w = 0.4
    fig, ax = plt.subplots(figsize=(11.0, 5.2), dpi=200)
    ax2 = ax.twinx()  # BLEU (0-100 scale differs) — plot both as bars on shared 0-100
    b1 = ax.bar(x - w / 2, bleu, w, color=BLEU_C, label="SacreBLEU", zorder=3)
    b2 = ax.bar(x + w / 2, fid, w, color=FID_C, label="Dialect fidelity (%)", zorder=3)
    ax2.axis("off")
    for bars, fmt in ((b1, "{:.1f}"), (b2, "{:.0f}")):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1,
                    fmt.format(b.get_height()), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{c}\n(n={per[c]['n']})" for c in order], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("SacreBLEU  /  Fidelity (%)", fontsize=11)
    ax.yaxis.grid(True, color=GRID, zorder=0); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title(f"BanglaT5 per-dialect conversion — SacreBLEU and dialect fidelity "
                 f"(8-class; overall BLEU {M['final_bleu']:.1f}, fidelity {M['dialect_fidelity_pct']:.1f}%)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(ncol=2, frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    save(fig, "t5_per_dialect_8class.png")


def output_confusion():
    cm = np.array(M["output_confusion_matrix"], dtype=float)
    n = len(CLASSES)
    fig, ax = plt.subplots(figsize=(8.6, 7.4), dpi=200)
    im = ax.imshow(cm, cmap=YLORRD)
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(CLASSES, rotation=40, ha="right", fontsize=9.5)
    ax.set_yticklabels(CLASSES, fontsize=9.5)
    ax.set_xlabel("Predicted dialect (by BanglaBERT)", fontsize=11, labelpad=8)
    ax.set_ylabel("Target dialect", fontsize=11, labelpad=8)
    vmax = cm.max()
    for i in range(n):
        for j in range(n):
            c = int(cm[i, j])
            if c == 0:
                continue
            ax.text(j, i, str(c), ha="center", va="center", fontsize=8.5,
                    fontweight="bold" if i == j else "normal",
                    color="white" if cm[i, j] > vmax * 0.55 else INK)
    ax.set_title("BanglaT5 output dialect — confusion matrix\n"
                 "(BanglaBERT classifying T5's converted outputs, 8-class)",
                 fontsize=12, fontweight="bold", pad=12)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.tight_layout()
    save(fig, "t5_output_confusion_8class.png")


def training_curves():
    if not LOG.exists():
        print("no log; skip curves"); return
    txt = LOG.read_text(encoding="utf-8", errors="replace")
    eps, losses, bleus = [], [], []
    # handles both log dialects: "eval BLEU=" (original run) and "valBLEU=" (tuned runs)
    for m in re.finditer(r"ep(\d+)\]\s+loss=([0-9.]+)\s+(?:eval BLEU|valBLEU)=([0-9.]+)", txt):
        eps.append(int(m.group(1))); losses.append(float(m.group(2))); bleus.append(float(m.group(3)))
    pre = re.search(r"pre-finetune eval BLEU=([0-9.]+)", txt)
    if not eps:
        print("no epoch lines; skip curves"); return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12.0, 4.4), dpi=200)
    a1.plot(eps, losses, "-o", color="#2a78d6", lw=2, label="Train loss")
    a1.set_xlabel("Epoch"); a1.set_ylabel("Training loss"); a1.set_title(
        "BanglaT5 training loss (8-class)", fontsize=12, fontweight="bold")
    x0 = [0] + eps if pre else eps
    y0 = ([float(pre.group(1))] + bleus) if pre else bleus
    a2.plot(x0, y0, "-^", color="#008300", lw=2)
    a2.set_xlabel("Epoch"); a2.set_ylabel("Eval SacreBLEU"); a2.set_title(
        "BanglaT5 eval BLEU per epoch (8-class)", fontsize=12, fontweight="bold")
    for a in (a1, a2):
        a.grid(True, color=GRID); a.set_axisbelow(True)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, "t5_training_curves_8class.png")


if __name__ == "__main__":
    per_dialect()
    output_confusion()
    training_curves()
