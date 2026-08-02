from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "latex_project" / "figures" / "rag_pipeline_diagram"
OUT.mkdir(parents=True, exist_ok=True)

NIRMALA = Path("C:/Windows/Fonts/Nirmala.ttf")
if NIRMALA.exists():
    font_manager.fontManager.addfont(str(NIRMALA))
    matplotlib.rcParams["font.family"] = "Nirmala UI"
else:
    matplotlib.rcParams["font.family"] = "sans-serif"

INK = "#172033"
MUTED = "#607086"
BG = "#F7FAFC"
GREEN = "#2F9E73"
BLUE = "#3E6FB6"
ORANGE = "#E39A38"
PURPLE = "#7A64B0"
RED = "#C25563"
CARD = "#FFFFFF"
LINE = "#CBD5E1"


def rounded_box(ax, xy, width, height, title, body, color, title_size=12.5, body_size=9.2):
    x, y = xy
    box = FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.035",
        linewidth=1.4,
        edgecolor=LINE,
        facecolor=CARD,
        zorder=2,
    )
    ax.add_patch(box)
    ax.add_patch(
        FancyBboxPatch(
            (x, y + height - 0.12),
            width,
            0.12,
            boxstyle="round,pad=0.018,rounding_size=0.035",
            linewidth=0,
            facecolor=color,
            zorder=3,
        )
    )
    ax.text(x + 0.035, y + height - 0.065, title, color="white", fontsize=title_size,
            fontweight="bold", va="center", zorder=4)
    ax.text(x + 0.035, y + height - 0.165, body, color=INK, fontsize=body_size,
            va="top", linespacing=1.35, zorder=4)


def arrow(ax, start, end, color=INK, rad=0.0, label=None, label_offset=(0, 0)):
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=15,
        linewidth=1.8,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
        zorder=1,
    )
    ax.add_patch(patch)
    if label:
        lx = (start[0] + end[0]) / 2 + label_offset[0]
        ly = (start[1] + end[1]) / 2 + label_offset[1]
        ax.text(
            lx,
            ly,
            label,
            fontsize=8.5,
            color=MUTED,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor=LINE, alpha=0.96),
            zorder=5,
        )


def build():
    fig, ax = plt.subplots(figsize=(16, 10.6), dpi=240, facecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.text(0.5, 0.955, "KrishokAI Dual-RAG Retrieval Pipeline",
             ha="center", va="center", fontsize=23, fontweight="bold", color=INK)
    fig.text(
        0.5,
        0.912,
        "Dialect-normalized farmer query -> GraphRAG first -> Semantic NaiveRAG fallback -> Lexical fallback -> grounded answer",
        ha="center",
        va="center",
        fontsize=10.8,
        color=MUTED,
    )

    rounded_box(
        ax,
        (0.045, 0.66),
        0.22,
        0.20,
        "1. Farmer Query",
        "Regional dialect input\nExample: টমেটাত ফুকা ধরছে\nOptional image / OCR text",
        GREEN,
    )
    rounded_box(
        ax,
        (0.335, 0.66),
        0.25,
        0.20,
        "2. Dialect Normalization",
        "BanglaBERT dialect signal\nVashantor / ONUBAD-style\nquery normalization",
        BLUE,
    )
    rounded_box(
        ax,
        (0.665, 0.66),
        0.27,
        0.20,
        "3. Query Bridge",
        "Crop + symptom expansion\nফুকা -> hole / borer / pest\nটমেটাত -> tomato",
        PURPLE,
    )

    rounded_box(
        ax,
        (0.075, 0.37),
        0.24,
        0.20,
        "A. GraphRAG",
        "networkx entity graph\ncrop–symptom–practice links\ntraversal top-k evidence",
        BLUE,
    )
    rounded_box(
        ax,
        (0.38, 0.37),
        0.24,
        0.20,
        "B. Semantic NaiveRAG",
        "Multilingual-MPNet embeddings\ncosine similarity retrieval\nsemantic top-k documents",
        ORANGE,
    )
    rounded_box(
        ax,
        (0.685, 0.37),
        0.24,
        0.20,
        "C. Lexical RAG",
        "Keyword overlap fallback\ncrop-preferred scoring\nintent-aware boosting",
        RED,
    )

    rounded_box(
        ax,
        (0.18, 0.105),
        0.27,
        0.19,
        "4. Evidence Guard",
        "Reject weak / off-topic matches\nAsk clarification if confidence is low",
        PURPLE,
        title_size=12,
    )
    rounded_box(
        ax,
        (0.56, 0.105),
        0.27,
        0.19,
        "5. Answer Generator",
        "Grounded advisory response\nLLM composer + dialect surface\nmodel label + metrics",
        GREEN,
        title_size=12,
    )

    arrow(ax, (0.265, 0.76), (0.335, 0.76), GREEN)
    arrow(ax, (0.585, 0.76), (0.665, 0.76), BLUE)
    arrow(ax, (0.80, 0.66), (0.205, 0.57), PURPLE, rad=0.10)

    arrow(ax, (0.315, 0.47), (0.38, 0.47), ORANGE, label="if no graph hit")
    arrow(ax, (0.62, 0.47), (0.685, 0.47), RED, label="if semantic weak")

    arrow(ax, (0.195, 0.37), (0.285, 0.295), BLUE)
    arrow(ax, (0.50, 0.37), (0.335, 0.295), ORANGE)
    arrow(ax, (0.805, 0.37), (0.39, 0.295), RED)
    arrow(ax, (0.45, 0.20), (0.56, 0.20), GREEN, label="supported evidence")

    ax.text(
        0.50,
        0.615,
        "Retrieval order controlled by KRISHOKAI_RAG_MODE=auto",
        ha="center",
        va="center",
        fontsize=9.5,
        color=MUTED,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="white", edgecolor=LINE, alpha=0.98),
    )
    ax.text(
        0.50,
        0.035,
        "Code path: serving_pipeline.py -> retrieve_graph() -> _retrieve_docs_semantic() -> _retrieve_docs()",
        ha="center",
        va="center",
        fontsize=8.8,
        color=MUTED,
    )

    for extension in ("png", "pdf", "svg"):
        fig.savefig(
            OUT / f"krishokai_dual_rag_pipeline.{extension}",
            bbox_inches="tight",
            facecolor=BG,
            dpi=240,
        )
    plt.close(fig)


if __name__ == "__main__":
    build()
    print(f"generated RAG pipeline diagram at {OUT}")
