"""
Regenerate all 10 methodology figures (Sections/methods.tex) as "network
blueprint" architecture diagrams: 3D isometric blocks with depth + drop
shadows on a faint engineering grid, transformer-layer slice stacks for deep
models, real vendor logos for named LLMs (Meta/Llama, DeepSeek, Qwen, Gemini,
Gemma, HuggingFace — PNGs in scripts/diagrams/logos/, from the LobeHub icon
set), people-speaking-Bengali endpoints, technical icons, and bold tapered
arrows. Style kit: blueprint_kit.py.

  methods_1.png -> Fig. 1  full pipeline overview
  method_1.png  -> Fig. 2  BanglaBERT-Agri fine-tuning
  method_2.png  -> Fig. 3  RAG knowledge-base construction
  method_3.png  -> Fig. 4  BanglaT5 dialect-conversion fine-tuning
  method_4.png  -> Fig. 5  candidate LLM benchmark (4-bit NF4)
  method_5.png  -> Fig. 6  dialect recognition at inference
  method_6.png  -> Fig. 7  dialect lexical normalization
  method_7.png  -> Fig. 8  hybrid RAG retrieval
  method_8.png  -> Fig. 9  evidence-grounded answer construction + NLLB
  method_9.png  -> Fig. 10 dialect-conversion output at inference

Content (models, shapes, thresholds, formulas) matches src/krishokai/*.py.
Sample-style predecessor kept at generate_methodology_diagrams_SAMPLESTYLE.py.bak;
older PNGs at figures/_prev_matplotlib_style/.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path as _P

sys.path.insert(0, str(_P(__file__).resolve().parent))
from blueprint_kit import *  # noqa: F401,F403
from blueprint_kit import (INK, SUBINK, PALETTES, blueprint_bg, block3d, slab_stack,
                           big_arrow, label, logo_node, place_logo, person_speaking,
                           layer_slices, chip_row, plt, FancyBboxPatch, Circle,
                           Polygon, Rectangle,
                           ic_database, ic_neural, ic_chip, ic_docs, ic_funnel,
                           ic_filter, ic_gauge, ic_cloud, ic_split, ic_tag, ic_bubble)

OUT_DIR = _P(__file__).resolve().parents[2] / "release" / "latex_project" / "figures"
PROMPTS = json.load(open(_P(__file__).resolve().parents[1] / "evaluation" /
                         "llm_benchmark_prompts.json", encoding="utf-8"))
_Q0 = PROMPTS["eval_queries"][0]
QUERY_BN = "\n".join(textwrap.wrap(_Q0["query"], width=16))
REF_BN = "\n".join(textwrap.wrap(_Q0["reference"][:40].rsplit(" ", 1)[0] + "…", width=14))

_ROOT = _P(__file__).resolve().parents[2]
_C8 = json.load(open(_ROOT / "models/agri_dialect_classifier_8class_tuned/metrics.json", encoding="utf-8"))
try:
    _T58 = json.load(open(_ROOT / "models/fine_tuned_banglat5_dialect_8class_tuned2/metrics.json", encoding="utf-8"))
except FileNotFoundError:
    _T58 = None
CLS_STR = f"BanglaBERT {_C8['test_accuracy']*100:.1f}% acc\n8-class per-dialect P/R/F1"
T5_STR = (f"BanglaT5 BLEU {_T58['final_bleu']:.1f}\n{_T58['dialect_fidelity_pct']:.1f}% dialect fidelity"
          if _T58 else "BanglaT5 (8-class)\ndialect fidelity")


def new_fig(w, h, xmax, ymax, grid=True, dpi=150):
    fig, ax = plt.subplots(figsize=(w, h), dpi=dpi)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, ymax)
    ax.axis("off")
    fig.patch.set_facecolor("white")
    if grid:
        blueprint_bg(ax, xmax, ymax)
    return fig, ax


def save(fig, name, dpi=150):
    fig.savefig(OUT_DIR / name, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", name)


def title(ax, x, y, text, fs=15, sub=None, sub_c="#B0405A"):
    ax.text(x, y, text, fontsize=fs, fontweight="bold", color=INK, ha="center",
            va="center", zorder=30)
    if sub:
        ax.text(x, y - 2.6, sub, fontsize=8.6, color=sub_c, style="italic",
                ha="center", va="center", zorder=30)


# ============================================================================
# Fig. 1 (methods_1): full system overview
# ============================================================================
def make_methods_1():
    fig, ax = new_fig(16.5, 11.0, 100, 69)
    title(ax, 50, 67, "KrishokAI — Dialect-Aware Agricultural Advisory Pipeline")

    # Training & KB row (top)
    ax.text(3, 62.5, "Model Training & Knowledge Base", fontsize=10.5,
            fontweight="bold", color=INK, ha="left", va="center", zorder=30)
    layer_slices(ax, 14, 50, n=6, w=13, color="blue", depth=2.0, title="BanglaBERT (110M)")
    layer_slices(ax, 37, 50, n=6, w=13, color="purple", depth=2.0, title="BanglaT5 (247M)")
    logo_node(ax, 61, 50.5, "huggingface", caption="MPNet Embeddings",
              sub="768-d cached matrix", logo_h=6.2, cap_fs=8.0)
    for logo, x in [("meta-color", 78), ("deepseek-color", 85.5), ("qwen-color", 93)]:
        place_logo(ax, x, 51.5, logo, 4.4)
    ax.text(85.5, 47.2, "benchmarked LLMs (offline)", fontsize=7.4, color=SUBINK,
            style="italic", ha="center", va="center", zorder=30)

    # Inference band (middle)
    ax.add_patch(FancyBboxPatch((2, 21.5), 96, 20.5, boxstyle="round,pad=0,rounding_size=1.2",
                                fc="#F3F8FE", ec="#B8CCE6", lw=1.5, zorder=1))
    ax.text(50, 40.4, "5-Stage Inference Pipeline", fontsize=11, fontweight="bold",
            color="#2F6FB5", ha="center", va="center", zorder=6)
    person_speaking(ax, 6.5, 30, s=1.15, bubble_text=QUERY_BN, bubble_side="right", fs=6.2)
    stages = [
        ("Stage 1", "Dialect ID", "BanglaBERT", ic_neural, "blue"),
        ("Stage 2", "Normalize", "2,819 lexicon", ic_tag, "teal"),
        ("Stage 3", "Retrieve", "embed + MMR", ic_database, "green"),
        ("Stage 4", "Answer+NLLB", "concat evidence", ic_docs, "amber"),
        ("Stage 5", "Convert", "BanglaT5", ic_bubble, "purple"),
    ]
    sx0, sw, sgap = 20.5, 12.6, 2.2
    prevx = 13.0
    for i, (stg, ttl, body, icon, col) in enumerate(stages):
        sx = sx0 + i * (sw + sgap)
        block3d(ax, sx, 25.0, sw, 10.5, col, depth=1.1, title=ttl, icon=icon,
                body=f"{stg}\n{body}", title_fs=8.6, body_fs=6.8)
        big_arrow(ax, prevx, 30.2, sx, 30.2, width=0.85, head=1.7)
        prevx = sx + sw
    big_arrow(ax, prevx, 30.2, 90.0, 30.2, width=0.85, head=1.7)
    person_speaking(ax, 95, 30, s=1.15, body="#4E9A45", bubble_text=REF_BN,
                    bubble_side="left", fs=5.8)

    # Evaluation row (bottom)
    ax.text(3, 18.0, "Evaluation", fontsize=10.5, fontweight="bold", color=INK,
            ha="left", va="center", zorder=30)
    block3d(ax, 8, 5, 25, 10.5, "green", title="Classification", icon=ic_gauge,
            body=CLS_STR, body_fs=7.4)
    block3d(ax, 38, 5, 25, 10.5, "teal", title="Conversion", icon=ic_gauge,
            body=T5_STR, body_fs=7.4)
    block3d(ax, 68, 5, 25, 10.5, "amber", title="LLM Benchmark", icon=ic_chip,
            body="6 models: speed/quality\nBERTScore, BLEU", body_fs=7.4)
    save(fig, "methods_1.png")


# ============================================================================
# Fig. 2 (method_1): BanglaBERT-Agri fine-tuning
# ============================================================================
def make_method_1():
    fig, ax = new_fig(16, 9.2, 100, 58)
    title(ax, 50, 55.5, "BanglaBERT-Agri — Dialect Classifier Fine-Tuning")

    block3d(ax, 3, 43, 20, 8.5, "slate", title="Raw Dataset", icon=ic_docs,
            body="Local Language Dataset\nwide (1 col/dialect)", body_fs=7.2)
    block3d(ax, 3, 31, 20, 8.5, "teal", title="Bengali Filter", icon=ic_filter,
            body="keep U+0980–U+09FF\nmin length ≥ 3", body_fs=7.2)
    block3d(ax, 3, 19, 20, 8.5, "teal", title="melt + Encode", icon=ic_tag,
            body="wide → long triplet\nLabelEncoder → ids", body_fs=7.2)
    big_arrow(ax, 13, 43, 13, 39.7, width=0.9, head=1.9)
    big_arrow(ax, 13, 31, 13, 27.7, width=0.9, head=1.9)

    block3d(ax, 29, 31, 18, 8.5, "blue", title="Tokenizer", icon=ic_chip,
            body="WordPiece max_len=128\ninput_ids, attn_mask", body_fs=7.2)
    big_arrow(ax, 23, 23.2, 29, 33.0, width=0.9, head=1.9)

    # backbone as layer slices
    layer_slices(ax, 60, 40, n=7, w=17, color="amber", depth=2.4,
                 title="BanglaBERT Backbone (110M)",
                 body="H ∈ R^(L×D)\n+ attention pooling\n+ gated projector",
                 label_side="right")
    big_arrow(ax, 47, 35.2, 52, 40.0, width=0.9, head=1.9)

    slab_stack(ax, 82, 30, 15, 9, "purple", n=5, title="Multi-Sample\nDropout",
               body="5× passes, p=0.3\nlogits averaged", body_fs=7.0)
    big_arrow(ax, 72, 36, 82, 34.5, width=0.9, head=1.9)

    block3d(ax, 60, 16, 20, 9, "green", title="Evaluation", icon=ic_gauge,
            body="accuracy · weighted F1\nper-dialect P/R/F1\n8×8 confusion matrix", body_fs=7.2)
    block3d(ax, 83, 16, 14, 9, "rose", title="Head", icon=ic_split,
            body="Linear → z∈R⁷\n7-class logits", body_fs=7.2)
    big_arrow(ax, 89.5, 30, 89.5, 25.2, width=0.9, head=1.9)
    big_arrow(ax, 83, 20.5, 80, 20.5, width=0.9, head=1.9)

    block3d(ax, 3, 4, 77, 6.5, "slate", depth=0.9, title="",
            body="Training:  epochs 3  |  batch 16  |  LR 5e-5 (AdamW)  |  warmup 500  |  weight decay 0.01  |  FP16  |  best = highest weighted F1",
            body_fs=7.6)
    save(fig, "method_1.png")


# ============================================================================
# Fig. 3 (method_2): RAG knowledge-base construction
# ============================================================================
def make_method_2():
    fig, ax = new_fig(16, 8.6, 100, 54)
    title(ax, 50, 51.5, "Retrieval Knowledge-Base Construction")

    # sources
    ax.text(3, 46.5, "Data Sources", fontsize=10, fontweight="bold", color=INK, ha="left", va="center", zorder=30)
    block3d(ax, 3, 35, 27, 8.5, "slate", title="KrishiBot QA", icon=ic_docs,
            body="krishibot_dataset.csv\nCategory/Crop/Q/A", body_fs=7.0)
    block3d(ax, 35, 35, 27, 8.5, "slate", title="Supplementary CSVs", icon=ic_docs,
            body="agriculture + climate\nimpact data", body_fs=7.0)
    block3d(ax, 67, 35, 28, 8.5, "slate", title="Manual Entries", icon=ic_docs,
            body="16 bilingual entries\n(N-deficiency, blight…)", body_fs=7.0)

    block3d(ax, 8, 22, 19, 8, "teal", title="Deduplicate", icon=ic_filter,
            body="exact removal\n→ N unique docs", body_fs=7.0)
    block3d(ax, 31, 22, 19, 8, "teal", title="Doc Format", icon=ic_tag,
            body="[Category – Crop]\nQ: … A: …", body_fs=7.0)
    logo_node(ax, 60, 26, "huggingface", caption="MPNet Encoder",
              sub="mpnet-base-v2, 768-d", logo_h=6.0, cap_fs=8.0)
    block3d(ax, 77, 22, 18, 8, "green", title="L2 Normalize", icon=ic_chip,
            body="E / ‖E‖₂ per row\nfloat32", body_fs=7.0)
    for x in (25, 50):
        big_arrow(ax, x + 4.8, 34.8, x + 6.8, 30.2, width=0.8, head=1.7)
    big_arrow(ax, 27, 26, 31, 26, width=0.85, head=1.7)
    big_arrow(ax, 68, 26, 77, 26, width=0.85, head=1.7)

    # artifacts
    slab_stack(ax, 8, 6, 24, 9, "blue", n=4, title="Cached Embedding Matrix",
               body="E ∈ R^(N×768)\nknowledge_embeddings.npy", body_fs=7.0)
    block3d(ax, 38, 6, 24, 9, "blue", title="Retriever Metadata", icon=ic_tag,
            body="crop/category index\ntoken_df (rarity)", body_fs=7.0)
    block3d(ax, 68, 6, 27, 9, "amber", title="Ready for Stage 3", icon=ic_database,
            body="GraphAwareHybridRetriever\nbuilt from docs + E", body_fs=7.0)
    big_arrow(ax, 86, 22, 82, 15.4, width=0.85, head=1.7)
    big_arrow(ax, 32, 10.5, 38, 10.5, width=0.85, head=1.7)
    big_arrow(ax, 62, 10.5, 68, 10.5, width=0.85, head=1.7)
    save(fig, "method_2.png")


# ============================================================================
# Fig. 4 (method_3): BanglaT5 fine-tuning
# ============================================================================
def make_method_3():
    fig, ax = new_fig(16, 8.4, 100, 52)
    title(ax, 50, 49.5, "BanglaT5 — Dialect-Conversion Fine-Tuning")

    row = [("Dialect Dataset", ic_docs, "slate", "(std, dialect, label)\nstd ≠ dialect"),
           ("Prefix Format", ic_tag, "teal", "“translate to {dialect}:\n{standard_text}”"),
           ("SentencePiece", ic_chip, "blue", "max_src=128\nmax_tgt=128"),
           ("Train/Eval Split", ic_filter, "teal", "90% / 10%\nseed 42")]
    x = 3
    for ttl, icon, col, body in row:
        block3d(ax, x, 39, 21, 8.5, col, title=ttl, icon=icon, body=body, body_fs=7.0, title_fs=9.0)
        if x < 70:
            big_arrow(ax, x + 21, 43, x + 24, 43, width=0.85, head=1.7)
        x += 24

    # T5 encoder-decoder slices
    layer_slices(ax, 30, 27, n=6, w=15, color="purple", depth=2.2,
                 title="BanglaT5 Encoder–Decoder (247M)",
                 body="csebuetnlp/banglat5\n1 model → 8 dialects", label_side="right")
    big_arrow(ax, 13, 39, 22.5, 33.0, width=0.9, head=1.9)

    block3d(ax, 8, 5, 26, 9, "green", title="SacreBLEU Eval", icon=ic_gauge,
            body="BLEU = BP·exp(Σ wₙ log pₙ)\non 10% eval split", body_fs=7.0)
    block3d(ax, 38, 5, 26, 9, "amber", title="Best Checkpoint", icon=ic_split,
            body="argmax per-epoch BLEU\n(final 15.50 / best 15.61)", body_fs=7.0)
    block3d(ax, 68, 5, 27, 9, "blue", title="Saved Weights", icon=ic_chip,
            body="fine_tuned_banglat5_dialect/\n→ Stage 5 inference", body_fs=7.0)
    big_arrow(ax, 30, 22, 21, 14.4, width=0.9, head=1.9)
    big_arrow(ax, 34, 9.5, 38, 9.5, width=0.85, head=1.7)
    big_arrow(ax, 64, 9.5, 68, 9.5, width=0.85, head=1.7)
    ax.text(84, 20, "Training: epochs 5 | batch 8 | warmup 200 | FP16",
            fontsize=7.6, color=SUBINK, style="italic", ha="center", va="center", zorder=30)
    save(fig, "method_3.png")


# ============================================================================
# Fig. 5 (method_4): candidate LLM benchmark with real logos
# ============================================================================
def make_method_4():
    fig, ax = new_fig(16, 9.0, 100, 56)
    title(ax, 50, 53.5, "Candidate LLM Benchmark — 4-bit NF4 Quantization",
          sub="standalone offline study — not the live per-request answer path (see Fig. 9)")

    block3d(ax, 3, 40, 20, 8, "slate", title="Download", icon=ic_cloud,
            body="HuggingFace Hub /\ncloud API", body_fs=7.4)
    block3d(ax, 27, 40, 21, 8, "teal", title="Quantize", icon=ic_chip,
            body="BitsAndBytes 4-bit NF4\nfp16, double-quant", body_fs=7.2)
    block3d(ax, 52, 40, 21, 8, "blue", title="GPU Load", icon=ic_gauge,
            body="RTX 3060 (12 GB)\nmax_new=512, T=0.7", body_fs=7.2)
    block3d(ax, 77, 40, 20, 8, "green", title="Benchmark", icon=ic_gauge,
            body="~70% VRAM saved\nspeed + quality", body_fs=7.2)
    for x in (23, 48, 73):
        big_arrow(ax, x, 44, x + 4, 44, width=0.85, head=1.7)

    ax.text(4, 33.5, "Evaluated candidates", fontsize=10, fontweight="bold",
            color=INK, ha="left", va="center", zorder=30)
    models = [("meta-color", "Llama 3.2 3B", "67% saved"),
              ("meta-color", "Llama 3.1 8B", "72% saved"),
              ("deepseek-color", "DeepSeek 7B", "71% saved"),
              ("deepseek-color", "DeepSeek 1.3B", "62% saved"),
              ("qwen-color", "Qwen2.5 1.5B", "67% saved"),
              ("gemini-color", "Gemini 2.5 Flash", "cloud API")]
    xs = [11, 26.5, 42, 57.5, 73, 89]
    for (logo, cap, sub), x in zip(models, xs):
        logo_node(ax, x, 24, logo, caption=cap, sub=sub, logo_h=5.4, cap_fs=8.2, sub_fs=6.8)

    ax.text(4, 12.5, "Downloaded but could not run on this hardware",
            fontsize=9.4, fontweight="bold", color="#8A3A3A", ha="left", va="center", zorder=30)
    fails = [("qwen-color", "Qwen3.5-4B", "needs causal-conv1d (Windows)"),
             ("gemma-color2", "gemma-4-E4B-it", "16 GB > 12 GB VRAM")]
    for (logo, cap, sub), x in zip(fails, [26, 68]):
        logo_node(ax, x, 5.5, logo, caption=cap, sub=sub, logo_h=4.4, cap_fs=8.0,
                  sub_fs=6.8, disc_edge="#D8B0B0")
    save(fig, "method_4.png")


# ============================================================================
# Fig. 6 (method_5): dialect recognition at inference
# ============================================================================
def make_method_5():
    fig, ax = new_fig(16, 7.6, 100, 46)
    title(ax, 50, 43.5, "Dialect Recognition at Inference")

    person_speaking(ax, 6.5, 26, s=1.15, bubble_text=QUERY_BN, bubble_side="right", fs=6.0)
    steps = [("Bengali Filter", ic_filter, "teal", "keep U+0980–U+09FF"),
             ("WordPiece", ic_chip, "blue", "max_len=128")]
    x = 20
    prev = 13
    for ttl, icon, col, body in steps:
        block3d(ax, x, 22, 15, 8.5, col, title=ttl, icon=icon, body=body, body_fs=7.0, title_fs=8.6)
        big_arrow(ax, prev, 26.2, x, 26.2, width=0.85, head=1.7)
        prev = x + 15
        x += 18

    layer_slices(ax, 62, 30, n=6, w=15, color="amber", depth=2.0,
                 title="BanglaBERT (110M)",
                 body="attention pooling\ngated projector\n5× dropout", label_side="right")
    big_arrow(ax, 53, 26.2, 56, 28.5, width=0.85, head=1.7)

    block3d(ax, 55, 6, 20, 9, "rose", title="Classifier Head", icon=ic_split,
            body="Linear → 7-class logits\nŷ = argmaxᵢ zᵢ", body_fs=7.2)
    block3d(ax, 80, 6, 17, 9, "green", title="Detected", icon=ic_tag,
            body="1 of 8 dialects\n→ Stage 2", body_fs=7.2)
    big_arrow(ax, 64, 22, 64, 15.4, width=0.9, head=1.9)
    big_arrow(ax, 75, 10.5, 80, 10.5, width=0.85, head=1.7)
    save(fig, "method_5.png")


# ============================================================================
# Fig. 7 (method_6): dialect lexical normalization
# ============================================================================
def make_method_6():
    fig, ax = new_fig(16, 7.4, 100, 45)
    title(ax, 50, 42.5, "Dialect Lexical Normalization (token-level lookup)")

    block3d(ax, 3, 30, 19, 8.5, "blue", title="Dialect Query", icon=ic_bubble,
            body="Bengali text\n(Stage 1 output)", body_fs=7.0)
    # token row
    ax.text(50, 38.5, "whitespace split → per-token lookup", fontsize=8.4,
            color=SUBINK, style="italic", ha="center", zorder=30)
    chip_row(ax, 28, 31, 40, 5.5, ["ধান", "গাছ", "পাতা", "হলদ", "…"], color="teal", fs=9)
    big_arrow(ax, 22, 34, 27, 34, width=0.85, head=1.7)

    block3d(ax, 30, 17, 40, 9, "amber", title="2,819-Entry Lookup Table", icon=ic_database,
            body="13,916 raw pairs → 2,819 final dialect→standard mappings\n(count ≥ 3 or BanglaDial ratio ≥ 3.0; NER blocklist excluded)\nO(1) dict lookup · 6-corpus merge", body_fs=7.2)
    big_arrow(ax, 50, 30.8, 50, 26.2, width=0.9, head=1.9)

    block3d(ax, 12, 4, 24, 8.5, "teal", title="Substitute / Pass", icon=ic_tag,
            body="match → repl + suffix\nno match → unchanged", body_fs=7.0)
    block3d(ax, 42, 4, 22, 8.5, "teal", title="Reassemble", icon=ic_docs,
            body="“ ”.join(out)\nstill Bengali", body_fs=7.0)
    block3d(ax, 70, 4, 24, 8.5, "green", title="Normalized Query", icon=ic_bubble,
            body="standard Bengali\n→ Stage 3 (Retrieval)", body_fs=7.0)
    big_arrow(ax, 40, 17, 26, 12.9, width=0.9, head=1.9)
    big_arrow(ax, 36, 8.2, 42, 8.2, width=0.85, head=1.7)
    big_arrow(ax, 64, 8.2, 70, 8.2, width=0.85, head=1.7)
    ax.text(50, 14.5, "no translation — output stays Bengali", fontsize=7.4,
            color="#B0405A", style="italic", ha="center", zorder=30)
    save(fig, "method_6.png")


# ============================================================================
# Fig. 8 (method_7): hybrid RAG retrieval
# ============================================================================
def make_method_7():
    fig, ax = new_fig(16, 8.0, 100, 50)
    title(ax, 50, 47.5, "Hybrid RAG Retrieval (semantic + lexical + MMR)")

    block3d(ax, 3, 37, 19, 8, "green", title="Normalized Query", icon=ic_bubble,
            body="standard Bengali\n(Stage 2)", body_fs=7.0)
    logo_node(ax, 34, 41, "huggingface", caption="MPNet Encode",
              sub="q ∈ R⁷⁶⁸ (L2-norm)", logo_h=5.4, cap_fs=8.0)
    block3d(ax, 47, 37, 20, 8, "blue", title="Dot Product", icon=ic_chip,
            body="sims = E · q\n(cosine)", body_fs=7.0)
    block3d(ax, 71, 37, 24, 8, "blue", title="Top search_k", icon=ic_filter,
            body="argsort(−sims)[:48]", body_fs=7.0)
    big_arrow(ax, 22, 41, 27, 41, width=0.85, head=1.7)
    big_arrow(ax, 41, 41, 47, 41, width=0.85, head=1.7)
    big_arrow(ax, 67, 41, 71, 41, width=0.85, head=1.7)

    slab_stack(ax, 6, 22, 22, 8.5, "blue", n=4, title="Cached Matrix E",
               body="E ∈ R^(N×768)\nbrute-force NumPy", body_fs=7.0)
    big_arrow(ax, 28, 27, 55, 37, width=0.8, head=1.7)

    block3d(ax, 34, 20, 30, 9.5, "amber", title="Hybrid Re-Score", icon=ic_gauge,
            body="0.90·sim + 0.05·lex\n+ crop(0.10) + cat(0.07)\n+ 0.01·rarity", body_fs=7.0)
    block3d(ax, 70, 20, 25, 9.5, "purple", title="MMR Diversify", icon=ic_split,
            body="λ·score − (1−λ)·sim_sel\nλ=0.80, k=3", body_fs=7.0)
    big_arrow(ax, 83, 37, 82, 29.7, width=0.85, head=1.7)
    big_arrow(ax, 70, 24.7, 64, 24.7, width=0.85, head=1.7)

    block3d(ax, 30, 4, 40, 9, "green", title="Top-3 Diverse Documents", icon=ic_docs,
            body="final grounding context → Stage 4 (Fig. 9)", body_fs=7.4)
    big_arrow(ax, 49, 20, 49, 13.2, width=0.9, head=1.9)
    save(fig, "method_7.png")


# ============================================================================
# Fig. 9 (method_8): evidence-grounded answer + NLLB
# ============================================================================
def make_method_8():
    fig, ax = new_fig(16, 7.6, 100, 46)
    title(ax, 50, 43.5, "Evidence-Grounded Answer Construction + NLLB Surfacing",
          sub="no generative LLM on this path — answer built directly from retrieved evidence")

    block3d(ax, 3, 30, 21, 8.5, "green", title="Top-3 Docs", icon=ic_docs,
            body="CorpusDoc.answer\n(English)", body_fs=7.0)
    block3d(ax, 28, 30, 21, 8.5, "teal", title="Dedupe + Concat", icon=ic_filter,
            body="≤ 2 unique answers\n(+ image/OCR hint)", body_fs=7.0)
    block3d(ax, 53, 30, 20, 8.5, "blue", title="answer_english", icon=ic_bubble,
            body="composed English\n(not user-facing)", body_fs=7.0)
    place_logo(ax, 87, 35.5, "meta-color", 4.6)   # NLLB is a Meta model
    ax.text(87, 32.4, "NLLB-200 (600M)", fontsize=8.0, fontweight="bold", color=INK, ha="center", zorder=30)
    ax.text(87, 30.6, "eng_Latn → ben_Beng", fontsize=6.8, color=SUBINK, ha="center", zorder=30)
    for x in (24, 49):
        big_arrow(ax, x, 34.2, x + 4, 34.2, width=0.85, head=1.7)
    big_arrow(ax, 73, 34.2, 82.5, 35.0, width=0.85, head=1.7)

    block3d(ax, 8, 15, 26, 8.5, "teal", title="translate_batch()", icon=ic_chip,
            body="num_beams=4\nmax_new_tokens=256", body_fs=7.0)
    block3d(ax, 38, 15, 26, 8.5, "amber", title="answer_standard", icon=ic_bubble,
            body="standard Bengali\n→ Stage 5 (Fig. 10)", body_fs=7.0)
    block3d(ax, 68, 15, 27, 8.5, "slate", title="Evidence Surfacing", icon=ic_docs,
            body="doc titles + snippets\nalso EN→BN for display", body_fs=7.0)
    big_arrow(ax, 85, 33, 21, 23.7, width=0.9, head=1.9)
    big_arrow(ax, 34, 19.2, 38, 19.2, width=0.85, head=1.7)
    big_arrow(ax, 64, 19.2, 68, 19.2, width=0.85, head=1.7)

    ax.text(50, 6.5, "Contrast with Fig. 5: the quantized Llama/DeepSeek/Qwen candidates are an offline speed/quality\nbenchmark, decoupled from this live evidence-surfacing path.",
            fontsize=7.6, color=SUBINK, style="italic", ha="center", va="center", zorder=30)
    save(fig, "method_8.png")


# ============================================================================
# Fig. 10 (method_9): dialect-conversion output at inference
# ============================================================================
def make_method_9():
    fig, ax = new_fig(16, 7.4, 100, 45)
    title(ax, 50, 42.5, "Dialect-Conversion Output at Inference")

    block3d(ax, 3, 31, 19, 8.5, "amber", title="Std Answer", icon=ic_bubble,
            body="answer_standard\n+ dialect label", body_fs=7.0)
    block3d(ax, 26, 31, 17, 8.5, "teal", title="Prefix Format", icon=ic_tag,
            body="“translate to\n{dialect}: {text}”", body_fs=7.0)
    big_arrow(ax, 22, 35.2, 26, 35.2, width=0.85, head=1.7)

    layer_slices(ax, 60, 33, n=5, w=14, color="purple", depth=1.9,
                 title="BanglaT5 (247M)",
                 body="beam search\nnum_beams=4", label_side="right")
    big_arrow(ax, 43, 35.2, 52, 34.5, width=0.85, head=1.7)

    block3d(ax, 40, 17, 26, 8.5, "rose", title="Acceptance Gate", icon=ic_filter,
            body="lexical overlap ≥ 0.98\n→ reject (near no-op)", body_fs=7.0)
    big_arrow(ax, 60, 28, 55, 25.7, width=0.85, head=1.7)

    block3d(ax, 6, 4, 34, 9, "purple", title="ParallelDialectMemory Fallback", icon=ic_database,
            body="nearest exemplar (cosine) OR phrase-map\nthresholds 0.998 / 0.992+0.40 / 0.965+0.65", body_fs=6.8)
    big_arrow(ax, 45, 17, 30, 13.4, width=0.9, head=1.9)

    person_speaking(ax, 78, 8, s=1.2, body="#4E9A45", bubble_text=REF_BN, bubble_side="left", fs=6.0)
    ax.text(78, 2.5, "localized response to farmer", fontsize=7.8, fontweight="bold",
            color=INK, ha="center", va="center", zorder=30)
    big_arrow(ax, 40, 8.5, 66, 8.5, width=0.9, head=1.9)
    save(fig, "method_9.png")


if __name__ == "__main__":
    make_methods_1()
    make_method_1()
    make_method_2()
    make_method_3()
    make_method_4()
    make_method_5()
    make_method_6()
    make_method_7()
    make_method_8()
    make_method_9()
    print("done ->", OUT_DIR)
