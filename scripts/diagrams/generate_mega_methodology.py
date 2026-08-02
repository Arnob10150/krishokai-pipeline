"""
MEGA methodology overview — one huge, detailed network-blueprint diagram
covering the full thesis workflow in five phases (improves Media.jfif ASCII
prototype):

  1. Dataset Acquisition & Curation
  2. Preprocessing & Feature Engineering
  3. Model Architecture & 5-Stage Inference Pipeline
  4. Training Configuration
  5. Evaluation Framework

Output: release/latex_project/figures/methodology_overview_mega.png
All numbers are thesis-verified (methods.tex / results.tex / code).
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent))
from blueprint_kit import *  # noqa: F401,F403
from blueprint_kit import (INK, SUBINK, PALETTES, blueprint_bg, block3d, slab_stack,
                           big_arrow, logo_node, place_logo, person_speaking,
                           layer_slices, chip_row, plt, FancyBboxPatch, Circle,
                           ic_database, ic_neural, ic_chip, ic_docs,
                           ic_filter, ic_gauge, ic_cloud, ic_split, ic_tag, ic_bubble)

OUT = _P(__file__).resolve().parents[2] / "release" / "latex_project" / "figures"
PROMPTS = json.load(open(_P(__file__).resolve().parents[1] / "evaluation" /
                         "llm_benchmark_prompts.json", encoding="utf-8"))
_Q0 = PROMPTS["eval_queries"][0]
QUERY_BN = "\n".join(textwrap.wrap(_Q0["query"], width=16))
REF_BN = "\n".join(textwrap.wrap(_Q0["reference"][:40].rsplit(" ", 1)[0] + "…", width=14))

W, H = 100, 152
fig, ax = plt.subplots(figsize=(18, 27.4), dpi=140)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor("white")
blueprint_bg(ax, W, H)


def phase_header(y, num, text, color):
    _, mid, dark = PALETTES[color]
    ax.add_patch(Circle((5.2, y), 2.0, fc=mid, ec=dark, lw=1.8, zorder=20))
    ax.text(5.2, y - 0.08, str(num), fontsize=13, fontweight="bold", color=INK,
            ha="center", va="center", zorder=21)
    ax.text(8.6, y, text, fontsize=13.5, fontweight="bold", color=INK,
            ha="left", va="center", zorder=21)


def band(y0, y1, color="#F7FAFE", ec="#C4D4E8"):
    ax.add_patch(FancyBboxPatch((1.2, y0), 97.6, y1 - y0,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc=color, ec=ec, lw=1.3, zorder=0.5))


def down_arrow(y_from, y_to, x=50):
    big_arrow(ax, x, y_from, x, y_to, width=1.5, head=2.6, color="#33415C")


# ═════════════════════════════ TITLE ═════════════════════════════
ax.text(50, 149.4, "KrishokAI — Complete Methodology Overview", fontsize=19,
        fontweight="bold", color=INK, ha="center", va="center", zorder=30)
ax.text(50, 146.6, "dialect-aware multimodal agricultural advisory for Bangladeshi smallholder farmers",
        fontsize=9.5, color=SUBINK, style="italic", ha="center", va="center", zorder=30)

# ═════════════════ PHASE 1 — DATASETS (y 121.5–144) ═════════════════
band(121.5, 144.2)
phase_header(141.6, 1, "Dataset Acquisition & Curation", "slate")

block3d(ax, 4, 128.5, 28, 9.5, "purple", title="Dialect Corpus", icon=ic_docs,
        body="Local Language Dataset (CC BY 4.0)\nStandard Bengali + 7 regional dialects\nwide format → long triplets", body_fs=7.4, title_fs=10)
block3d(ax, 36, 128.5, 28, 9.5, "purple", title="Agricultural KB", icon=ic_database,
        body="krishibot Q&A — 3,330 pairs\n+ climate/environment CSVs\n+ 16 bilingual manual entries", body_fs=7.4, title_fs=10)
block3d(ax, 68, 128.5, 28, 9.5, "purple", title="Image Dataset", icon=ic_docs,
        body="10 crops · 41 classes\n28,677 images\n3 public sources merged", body_fs=7.4, title_fs=10)

block3d(ax, 4, 122.6, 62, 4.4, "slate", depth=0.7, title="",
        body="Supplementary lexicon corpora:  Vashantor 11,250 · ONUBAD 980 · BanglaRegionalTextCorpus 2,586 used ·\nBD-Dialect 950+950 · BanglaDial 63,303 (marker ratios) · Bengali NER 101K tokens (blocklist)",
        body_fs=6.8)
block3d(ax, 69, 122.6, 27, 4.4, "rose", depth=0.7, title="",
        body="KCC evaluation set: 1,500 real queries × 7 dialects\n= 10,500 instances — fully HELD OUT",
        body_fs=6.8)

down_arrow(121.0, 118.4)

# ═══════════ PHASE 2 — PREPROCESSING (y 92–118) ═══════════
band(92, 118)
phase_header(115.4, 2, "Preprocessing & Feature Engineering", "teal")

# Row A: corpus → embeddings
block3d(ax, 4, 104.5, 16, 8, "teal", title="Unicode Filter", icon=ic_filter,
        body="keep U+0980–U+09FF\nlength ≥ 3 chars", body_fs=6.9, title_fs=8.6)
block3d(ax, 23.4, 104.5, 15, 8, "teal", title="Deduplicate", icon=ic_filter,
        body="exact set()\nremoval", body_fs=6.9, title_fs=8.6)
block3d(ax, 41.8, 104.5, 16, 8, "teal", title="melt + Encode", icon=ic_tag,
        body="wide → long triplet\nLabelEncoder ids", body_fs=6.9, title_fs=8.6)
logo_node(ax, 65.5, 108.5, "huggingface", caption="MPNet 768-d", sub="multilingual",
          logo_h=5.2, cap_fs=8.0, sub_fs=6.6)
slab_stack(ax, 74, 104.5, 21, 7.5, "blue", n=4, title="Cached Matrix E",
           body="E ∈ R^(N×768) · L2-normalized\nknowledge_embeddings.npy", body_fs=6.8)
big_arrow(ax, 20, 108.5, 23.2, 108.5, width=0.8, head=1.6)
big_arrow(ax, 38.4, 108.5, 41.6, 108.5, width=0.8, head=1.6)
big_arrow(ax, 57.8, 108.5, 61.3, 108.5, width=0.8, head=1.6)
big_arrow(ax, 69.8, 108.5, 73.8, 108.5, width=0.8, head=1.6)

# Row B: lexicon construction
block3d(ax, 4, 93.6, 20, 8, "teal", title="Word-Align", icon=ic_split,
        body="same-length parallel\nsentences → word pairs", body_fs=6.9, title_fs=8.6)
block3d(ax, 27.4, 93.6, 24, 8, "amber", title="Acceptance Filter", icon=ic_filter,
        body="count ≥ 3  OR  BanglaDial\nratio ≥ 3.0 · NER blocklist", body_fs=6.9, title_fs=8.6)
chip_row(ax, 55, 95.6, 19, 4.2, ["ধান", "গাছ", "পাতা", "…"], color="teal", fs=8)
block3d(ax, 78, 93.6, 18, 8, "green", title="Lexicon Table", icon=ic_database,
        body="13,916 raw pairs\n→ 2,819 final entries", body_fs=6.9, title_fs=8.6)
big_arrow(ax, 24, 97.6, 27.2, 97.6, width=0.8, head=1.6)
big_arrow(ax, 51.4, 97.6, 54.8, 97.6, width=0.8, head=1.6)
big_arrow(ax, 74.2, 97.6, 77.8, 97.6, width=0.8, head=1.6)

down_arrow(91.5, 88.4)

# ═══════ PHASE 3 — 5-STAGE INFERENCE PIPELINE (y 56–88) ═══════
band(56, 88, color="#F3F8FE", ec="#B8CCE6")
phase_header(85.4, 3, "Model Architecture & Inference Pipeline (5 stages)", "blue")

person_speaking(ax, 6.5, 71, s=1.2, bubble_text=QUERY_BN, bubble_side="right", fs=6.2)
stages = [
    ("Stage 1 — Dialect ID", "BanglaBERT-Agri\n110M · 7 classes", ic_neural, "blue"),
    ("Stage 2 — Normalize", "lexicon lookup\n2,819 entries", ic_tag, "teal"),
    ("Stage 3 — Retrieve", "E·q cosine + MMR\n768-d · top-3", ic_database, "green"),
    ("Stage 4 — Answer", "evidence concat\n+ NLLB-200 600M", ic_docs, "amber"),
    ("Stage 5 — Convert", "BanglaT5 247M\n+ dialect memory", ic_bubble, "purple"),
]
sx0, sw, sgap = 19.5, 13.4, 2.0
prevx = None
for i, (ttl, body, icon, col) in enumerate(stages):
    sx = sx0 + i * (sw + sgap)
    block3d(ax, sx, 61.0, sw, 11, col, depth=1.1, title=ttl.split(" — ")[1],
            icon=icon, body=f"{ttl.split(' — ')[0]}\n{body}", title_fs=8.4, body_fs=6.7)
    if prevx is not None:
        big_arrow(ax, prevx, 66.3, sx, 66.3, width=0.85, head=1.7)
    prevx = sx + sw
big_arrow(ax, 10.8, 68.4, 19.2, 66.8, width=0.7, head=1.5)
big_arrow(ax, prevx, 66.3, 95.2, 68.9, width=0.6, head=1.3)
person_speaking(ax, 95.3, 71.5, s=1.2, body="#4E9A45", bubble_text=REF_BN, bubble_side="left", fs=5.8)

# feeds from phase 2 artifacts into stages 2/3
ax.text(30, 58.4, "lexicon table → Stage 2", fontsize=7.2, color=SUBINK, style="italic",
        ha="center", va="center", zorder=30)
ax.text(55, 58.4, "cached matrix E → Stage 3", fontsize=7.2, color=SUBINK, style="italic",
        ha="center", va="center", zorder=30)

down_arrow(55.5, 52.4)

# ═══════ PHASE 4 — TRAINING CONFIGURATION (y 30–52) ═══════
band(30, 52)
phase_header(49.4, 4, "Training Configuration", "amber")

block3d(ax, 4, 36.5, 29, 10, "amber", title="BanglaBERT-Agri", icon=ic_neural,
        body="70 / 30 stratified split\n3 epochs · batch 16 · LR 5e-5\nAdamW · warmup 500 · FP16\nbest = highest weighted F1", body_fs=7.0, title_fs=9.4)
block3d(ax, 36.5, 36.5, 29, 10, "amber", title="BanglaT5", icon=ic_bubble,
        body="90 / 10 train/eval split\n5 epochs · batch 8 · warmup 200\nSacreBLEU checkpoint selection\n(generation keeps max train data)", body_fs=7.0, title_fs=9.4)
block3d(ax, 69, 36.5, 27, 10, "amber", title="ResNet-50 (41-class)", icon=ic_chip,
        body="70 / 15 / 15 stratified split\n6 epochs · batch 32 · LR 3e-5\nbest-validation-F1 checkpoint", body_fs=7.0, title_fs=9.4)

for cx, txt in [(15, "Seed = 42"), (33, "AdamW"), (50, "FP16 mixed precision"),
                (70, "stratified sampling"), (88, "HF Trainer API")]:
    ax.add_patch(FancyBboxPatch((cx - 7.5, 31.2), 15, 3.2,
                                boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#FFFFFF", ec="#C88A24", lw=1.2, zorder=8))
    ax.text(cx, 32.8, txt, fontsize=7.4, fontweight="bold", color="#8a5f14",
            ha="center", va="center", zorder=9)

down_arrow(29.5, 28.3)

# ═══════ PHASE 5 — EVALUATION FRAMEWORK (y 3–27.5) ═══════
band(3, 27.5)
phase_header(25.2, 5, "Evaluation Framework", "green")

r1y, r2y = 15.6, 5.8
block3d(ax, 4, r1y, 29, 7.5, "green", title="Classification", icon=ic_gauge,
        body="81.58% accuracy · macro-F1 83.2\nper-dialect P/R/F1 · 7×7 CM", body_fs=6.9, title_fs=8.8)
block3d(ax, 36.5, r1y, 29, 7.5, "green", title="Dialect Conversion", icon=ic_gauge,
        body="SacreBLEU 17.26 · 73.1% fidelity\n424 eval samples · per-dialect", body_fs=6.9, title_fs=8.8)
block3d(ax, 69, r1y, 27, 7.5, "green", title="Retrieval (RAG)", icon=ic_database,
        body="99.4% context precision\n666 held-out samples · k=5", body_fs=6.9, title_fs=8.8)

block3d(ax, 4, r2y, 29, 7.5, "teal", title="LLM Benchmark", icon=ic_chip,
        body="tokens/sec · BERTScore · BLEU\ncompleteness / correctness / concision", body_fs=6.9, title_fs=8.8)
block3d(ax, 36.5, r2y, 29, 7.5, "teal", title="End-to-End Dialect", icon=ic_gauge,
        body="KCC 10,500 held-out instances\nnormalization +0.13 cosine gain", body_fs=6.9, title_fs=8.8)
block3d(ax, 69, r2y, 27, 7.5, "teal", title="Image Classification", icon=ic_gauge,
        body="96.16% test accuracy\n4,302 held-out images · 41 classes", body_fs=6.9, title_fs=8.8)

# benchmarked model logos directly under the LLM Benchmark block
for logo, x in [("meta-color", 10), ("deepseek-color", 15), ("qwen-color", 20), ("gemini-color", 25)]:
    place_logo(ax, x, 4.4, logo, 2.5)

fig.savefig(OUT / "methodology_overview_mega.png", dpi=140, bbox_inches="tight",
            facecolor="white")
plt.close(fig)
print("saved", OUT / "methodology_overview_mega.png")
