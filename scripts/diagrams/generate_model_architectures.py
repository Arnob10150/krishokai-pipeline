"""
Draw.io-style fine-tuning architecture diagrams for the two models this thesis
actually fine-tunes: BanglaBERT-Agri (dialect identification) and BanglaT5
(dialect conversion). Clean rounded boxes, soft fills, explicit tensor shapes
and the real hyperparameters, so a reader can follow the data path end to end.

Outputs: Book/figures/arch_banglabert.png, Book/figures/arch_banglat5.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Book" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
CLS = json.loads((ROOT / "models/agri_dialect_classifier_8class_tuned/metrics.json").read_text(encoding="utf-8"))
T5 = json.loads((ROOT / "models/fine_tuned_banglat5_dialect_8class_tuned2/metrics.json").read_text(encoding="utf-8"))
NC = len(CLS["classes"])

INK = "#1F2A37"
SUB = "#5B6672"
PAL = {
    "in":     ("#E8F1FC", "#3A78C2"),
    "tok":    ("#EAF6EE", "#3E8E5A"),
    "enc":    ("#E7EEFA", "#2F5FA8"),
    "dec":    ("#F1EAF8", "#7A4FA8"),
    "pool":   ("#FDF3E3", "#C58322"),
    "head":   ("#FDEAEA", "#C0453F"),
    "out":    ("#E9F7F2", "#2E8B70"),
    "note":   ("#F5F6F8", "#98A2AE"),
}
plt.rcParams.update({"font.family": "DejaVu Sans"})

# DejaVu Sans has no Bengali coverage, so the sample query renders as tofu boxes.
# Nirmala UI ships with Windows and covers the Bengali block; register it and use
# it only for the Bengali run. NFD-decompose so two-part vowel signs position
# correctly, matching how the other diagram scripts handle Bengali.
import unicodedata  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BN_FONT = None
for _cand in (r"C:\Windows\Fonts\Nirmala.ttf", r"C:\Windows\Fonts\NirmalaS.ttf"):
    if Path(_cand).exists():
        font_manager.fontManager.addfont(_cand)
        BN_FONT = font_manager.FontProperties(fname=_cand)
        break


def bn(text):
    return unicodedata.normalize("NFD", text)


def box(ax, x, y, w, h, kind, title, sub=None, tfs=10.5, sfs=8.4):
    fc, ec = PAL[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0,rounding_size=1.0",
                                fc=fc, ec=ec, lw=1.7, zorder=3))
    # a three-line body centred just under the title grows upward into it, so
    # tall bodies push the title up and themselves down to keep a clear gap
    extra = 0.9 if sub and sub.count("\n") >= 2 else 0.0
    ty = y + h / 2 + (1.05 if sub else 0) + extra
    ax.text(x + w / 2, ty, title, ha="center", va="center", fontsize=tfs,
            fontweight="bold", color=INK, zorder=4)
    if sub:
        ax.text(x + w / 2, y + h / 2 - 1.25 - extra, sub, ha="center", va="center",
                fontsize=sfs, color=SUB, zorder=4, linespacing=1.35)


def arrow(ax, x1, y1, x2, y2, label=None, color="#4B5563", rad=0.0, fs=8.0, ldy=1.3):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>", mutation_scale=17,
                                 lw=1.9, color=color, zorder=2,
                                 connectionstyle=f"arc3,rad={rad}"))
    if label:
        # sit the label above the arrow rather than on it; inline labels were
        # colliding with the box the arrow points into
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + ldy, label, fontsize=fs,
                color=SUB, ha="center", va="center", style="italic", zorder=6,
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.9))


def stack(ax, x, y, w, h, n, kind, title, sub):
    """Layered slab stack for a transformer block tower."""
    fc, ec = PAL[kind]
    off = 0.42
    for i in range(n - 1, -1, -1):
        ax.add_patch(FancyBboxPatch((x + i * off, y + i * off), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.6",
                                    fc=fc, ec=ec, lw=1.2, alpha=0.96, zorder=3 + i))
    ax.text(x + w / 2 + off, y + h / 2 + 0.9 + off, title, ha="center", va="center",
            fontsize=10.5, fontweight="bold", color=INK, zorder=20)
    ax.text(x + w / 2 + off, y + h / 2 - 1.1 + off, sub, ha="center", va="center",
            fontsize=8.4, color=SUB, zorder=20, linespacing=1.35)


def panel(ax, x, y, w, h, label):
    ax.add_patch(Rectangle((x, y), w, h, fc="none", ec="#C9D2DD",
                           lw=1.2, ls=(0, (5, 3)), zorder=1))
    ax.text(x + 0.6, y + h - 1.1, label, fontsize=9, color="#7A8695",
            fontweight="bold", zorder=2)


# ═══════════════════ BanglaBERT-Agri ═══════════════════
def banglabert():
    fig, ax = plt.subplots(figsize=(13.4, 8.6), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 64); ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(50, 61.5, "BanglaBERT-Agri — Dialect Identification Fine-Tuning Architecture",
            ha="center", fontsize=14.5, fontweight="bold", color=INK)
    ax.text(50, 58.6, f"ELECTRA encoder with attention pooling, gated fusion and multi-sample "
                      f"dropout · {NC}-class output",
            ha="center", fontsize=9.6, color=SUB, style="italic")

    panel(ax, 2, 33, 96, 22, "FROZEN-INITIALISED BACKBONE (Hugging Face: csebuetnlp/banglabert)")
    box(ax, 4, 36.5, 15, 13, "in", "Dialect Sentence", "raw Bengali input")
    ax.text(11.5, 39.4, bn("আঁর ধান গাছর\nপাতা অলদ অই যার"), ha="center", va="center",
            fontsize=8.4, color=SUB, zorder=5, linespacing=1.45,
            fontproperties=BN_FONT)
    arrow(ax, 19, 43.5, 24, 43.5)
    box(ax, 24, 38, 15, 11, "tok", "WordPiece Tokenizer",
        f"max_len = {CLS['max_len']}\n(p99 = 32 → no truncation)")
    arrow(ax, 39, 43.5, 44, 43.5)
    stack(ax, 44, 37, 20, 11, 5, "enc", "ELECTRA Encoder",
          "12 layers · d = 768\n12 heads · 110 M params")
    arrow(ax, 66, 43.5, 71, 43.5)
    box(ax, 71, 38, 25, 11, "enc", "Contextual States  H",
        "H ∈ ℝ^(L×768)\n[CLS] state h₀ + token states hᵢ")

    panel(ax, 2, 8, 96, 23, "TASK HEAD (trained)")
    box(ax, 4, 19, 19, 9.5, "pool", "Attention Pooling",
        "learnable query q\nαᵢ = softmax(qᵀtanh(Whᵢ+b))\np = Σ αᵢhᵢ", sfs=7.9)
    box(ax, 4, 10, 19, 7, "enc", "[CLS] State", "sentence-level vector", sfs=7.9)
    arrow(ax, 23, 23.5, 29, 20.5, rad=-0.12)
    arrow(ax, 23, 13.5, 29, 17.0, rad=0.12)
    box(ax, 29, 14, 20, 10, "pool", "Gated Fusion",
        "concat(h₀ ‖ p)\nLinear → GELU → LayerNorm\n+ residual connection", sfs=7.9)
    arrow(ax, 49, 19, 55, 19)
    box(ax, 55, 14, 21, 10, "head", "Multi-Sample Dropout",
        "5 masks · p = 0.3\nlogits averaged\n(implicit ensemble)", sfs=7.9)
    arrow(ax, 76, 19, 81, 19)
    box(ax, 81, 14, 15, 10, "out", f"{NC} Dialect Logits",
        "softmax →\nChittagong … Khulna", sfs=7.9)

    ax.text(50, 5.4, f"Training  ·  class-weighted cross-entropy  ·  AdamW  ·  FP16  ·  12–14 epochs  ·  "
                     f"best validation weighted-F1  ·  top-3 checkpoint ensemble",
            ha="center", fontsize=9.0, color=INK)
    ax.text(50, 2.6, f"Held-out test result:  {CLS['test_accuracy']*100:.2f}% accuracy  ·  "
                     f"macro-F1 {CLS['test_macro_f1']*100:.2f}%  ·  "
                     f"{sum(v['support'] for v in CLS['per_dialect'].values()):,} test sentences",
            ha="center", fontsize=9.6, fontweight="bold", color="#2E7D5B")
    fig.savefig(OUT / "arch_banglabert.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved arch_banglabert.png")


# ═══════════════════ BanglaT5 ═══════════════════
def banglat5():
    fig, ax = plt.subplots(figsize=(13.4, 8.8), dpi=200)
    ax.set_xlim(0, 100); ax.set_ylim(0, 66); ax.axis("off")
    fig.patch.set_facecolor("white")
    ax.text(50, 63.5, "BanglaT5 — Dialect Conversion Fine-Tuning Architecture",
            ha="center", fontsize=14.5, fontweight="bold", color=INK)
    ax.text(50, 60.6, f"Single encoder–decoder checkpoint serving all {NC} dialects through prefix "
                      f"conditioning",
            ha="center", fontsize=9.6, color=SUB, style="italic")

    panel(ax, 2, 36, 96, 21, "SEQUENCE-TO-SEQUENCE BACKBONE (Hugging Face: csebuetnlp/banglat5 · 247 M)")
    box(ax, 4, 41, 21, 11, "in", "Prefix-Conditioned Input",
        "“translate to {dialect}:\n{standard Bengali text}”\ndialect name is part of input", sfs=7.9)
    arrow(ax, 25, 46.5, 29.5, 46.5)
    box(ax, 29.5, 41, 14, 11, "tok", "SentencePiece",
        f"max_len = {T5['max_len']}\n(p99 = 23 tokens)")
    arrow(ax, 43.5, 46.5, 48, 46.5)
    stack(ax, 48, 40, 17, 11, 4, "enc", "T5 Encoder", "bidirectional\nself-attention")
    arrow(ax, 66.5, 46.5, 71, 46.5, label="memory")
    stack(ax, 71, 40, 17, 11, 4, "dec", "T5 Decoder", "masked self-attn\n+ cross-attention")

    panel(ax, 2, 11, 96, 22, "DECODING & OUTPUT GATE")
    box(ax, 4, 19, 20, 10, "dec", "Beam Search",
        f"{T5['decoding']['num_beams']} beams · length penalty "
        f"{T5['decoding']['length_penalty']}\nlength-normalised log-likelihood", sfs=7.9)
    arrow(ax, 24, 24, 30, 24)
    box(ax, 30, 19, 21, 10, "pool", "Acceptance Gate",
        "lexical overlap with input\n≥ 0.98  →  reject as no-op", sfs=7.9)
    arrow(ax, 51, 26.5, 58, 30.5, label="pass", rad=0.10)
    arrow(ax, 51, 21.5, 58, 16.5, label="reject", rad=-0.10)
    box(ax, 58, 27, 21, 8, "out", "Dialectal Output", "returned to the farmer", sfs=7.9)
    box(ax, 58, 12.5, 21, 8, "note", "ParallelDialectMemory",
        "attested rendering\nretrieved as fallback", sfs=7.9)
    arrow(ax, 79, 16.5, 86, 22, rad=0.16)
    arrow(ax, 79, 31, 86, 26, rad=-0.16)
    box(ax, 86, 20, 11, 9, "out", "Answer", "in user's\ndialect", sfs=7.9)

    ax.text(50, 8.0, f"Training  ·  cross-entropy over target tokens  ·  AdamW  ·  lr 3×10⁻⁴  ·  "
                     f"batch 32  ·  18 epochs (best at 15)  ·  best validation SacreBLEU",
            ha="center", fontsize=9.0, color=INK)
    ax.text(50, 5.0, f"Held-out test result:  SacreBLEU {T5['final_bleu']:.2f}  ·  "
                     f"chrF {T5['chrf']:.2f}  ·  dialect fidelity {T5['dialect_fidelity_pct']:.1f}%  ·  "
                     f"{T5['eval_pairs']:,} pairs",
            ha="center", fontsize=9.6, fontweight="bold", color="#2E7D5B")
    fig.savefig(OUT / "arch_banglat5.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved arch_banglat5.png")


if __name__ == "__main__":
    banglabert()
    banglat5()
