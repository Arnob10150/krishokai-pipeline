"""Methodology / pipeline diagram for the manuscript (imported by make_figures.py)."""
from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def draw_pipeline(save, PAL, INK, INK2, DOUBLE):
    fig, ax = plt.subplots(figsize=(DOUBLE, 4.6)); ax.set_xlim(0, 102); ax.set_ylim(0, 64); ax.axis("off")

    def box(x, y, w, h, title, body="", fc="#eef3fb", ec=PAL[0], ts=6.6, bs=5.2):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0",
                                    fc=fc, ec=ec, lw=0.9))
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=ts, weight="bold", color=INK)
        if body:
            ax.text(x + w / 2, y + h - 5.4, body, ha="center", va="top", fontsize=bs, color=INK2, linespacing=1.3)

    def arrow(x1, y1, x2, y2, c=INK2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=c, shrinkA=1, shrinkB=1))

    nl = chr(10)
    box(1, 50, 31, 13, "Data foundation", nl.join(["6 dialect corpora, 36,708 sentences, 8 dialects",
        "3,330 agricultural QA passages (knowledge base)", "28,677 leaf images, 41 disease classes"]),
        fc="#fbf3ea", ec=PAL[1])
    box(34.5, 50, 31, 13, "Pre-processing", nl.join(["NFC normalisation, Bengali-script filter",
        "global dedup, label-ambiguity removal", "stratified splits (seed 42), 2,819-entry lexicon"]),
        fc="#fbf3ea", ec=PAL[1])
    box(68, 50, 31, 13, "Optimisation and selection", nl.join(["manual grid, Optuna-TPE, PSO (bio-inspired)",
        "optimizer, backbone and ablation studies", "validation-only selection, test decoded once"]),
        fc="#fbf3ea", ec=PAL[1])
    stages = [("1. Dialect ID", ["BanglaBERT-Agri", "attention-pooled head", "8 dialects"]),
              ("2. Normalise", ["lexicon lookup", "dialect to standard", "Bengali"]),
              ("3. Retrieve", ["MPNet embeddings", "cached matrix, top-k", "hybrid + MMR rerank"]),
              ("4. Ground", ["evidence-only answer", "NLLB-200 en-bn", "(local LLM optional)"]),
              ("5. Localise", ["BanglaT5 converter", "prefix-conditioned", "acceptance gate"])]
    w, gap = 18.2, 2.25
    xs = [1 + i * (w + gap) for i in range(5)]
    for i, (t, b) in enumerate(stages):
        box(xs[i], 27, w, 15, t, nl.join(b))
        if i < 4:
            arrow(xs[i] + w, 34.5, xs[i + 1], 34.5)
    ax.text(50, 23.3, "Five-stage local inference pipeline (no network dependency, one 12 GB consumer GPU)",
            ha="center", fontsize=6, color=INK2, style="italic")
    box(1, 3, 22, 16, "Farmer input", nl.join(["dialect text", "speech (STT)", "leaf photograph"]), fc="#f4f4f2", ec=INK2)
    box(26, 3, 24, 16, "Vision branch", nl.join(["ResNet-50, EfficientNet-B0,", "MobileNetV3-L (41 classes)", "Grad-CAM / Grad-CAM++"]),
        fc="#eaf7f1", ec=PAL[2])
    box(53, 3, 22, 16, "Evaluation suite", nl.join(["kappa, MCC, F2, CSI, FMI, ECE,", "AUC, lift and calibration curves", "McNemar, Friedman, Nemenyi"]),
        fc="#f4f4f2", ec=INK2)
    box(78, 3, 21, 16, "Localised advice", nl.join(["grounded answer + sources", "in the farmer's own dialect", "(FastAPI + Next.js)"]),
        fc="#f4f4f2", ec=INK2)
    arrow(12, 19, 12, 27)
    arrow(23, 11, 26, 11)
    arrow(50, 11, 53, 11); arrow(75, 11, 78, 11)
    arrow(xs[4] + w / 2, 27, 88.5, 19)
    for x in (16.5, 50, 83.5):
        arrow(x, 50, x, 42.4)
    save(fig, "fig_pipeline")
