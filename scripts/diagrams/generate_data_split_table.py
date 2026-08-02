"""Data Split Summary table image for the poster (updated for the 8-class
pooled dialect benchmark). Matplotlib table -> PNG, blue-accent header to match
the poster's existing table styling."""
from __future__ import annotations
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUTS = [ROOT / "Book" / "figures", ROOT / "release" / "latex_project" / "figures" / "dialect_8class"]
for o in OUTS:
    o.mkdir(parents=True, exist_ok=True)
M = json.loads((ROOT / "models/agri_dialect_classifier_8class/metrics.json").read_text(encoding="utf-8"))
tot = M["pooled_total"]

HEAD = "#2a78d6"
rows = [
    ["Model / Task", "Dataset", "Split", "Seed"],
    ["BanglaBERT dialect\nclassifier (8-class)", "6 pooled dialect corpora\n(globally deduplicated)",
     "70 / 30 stratified\n(train/test)", "42"],
    ["BanglaT5 dialect\nconversion (8-class)", "Pooled parallel pairs\n(standard ↔ dialect)",
     "90 / 10 (train/eval)", "42"],
    ["ResNet-50 crop-disease", "Merged image manifest", "70 / 15 / 15 stratified", "42"],
    ["Hybrid RAG retrieval", "Agricultural KB", "666 held-out test\nsamples (k=5)", "—"],
    ["End-to-end dialect eval", "KCC augmented set", "Fully held out\n(10,500 instances)", "—"],
]

# Wider canvas + explicit column widths so the long first two columns are not
# clipped (matplotlib table cells do not auto-fit or wrap; the neighbouring cell
# fill was painting over the overflow text).
COL_W = [0.30, 0.30, 0.27, 0.13]
fig, ax = plt.subplots(figsize=(13.0, 3.6), dpi=200)
ax.axis("off")
t = ax.table(cellText=rows[1:], colLabels=rows[0], colWidths=COL_W,
             loc="center", cellLoc="left")
t.auto_set_font_size(False)
t.set_fontsize(11)
t.scale(1, 2.1)
# generous horizontal padding inside every cell
for cell in t.get_celld().values():
    cell.PAD = 0.04
    cell.set_text_props(wrap=True)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("#c9d6e5")
    cell.set_linewidth(0.8)
    if r == 0:
        cell.set_facecolor(HEAD)
        cell.get_text().set_color("white")
        cell.get_text().set_fontweight("bold")
    else:
        cell.set_facecolor("#eef4fb" if r % 2 else "white")
        if c == 0:
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color("#16233A")
fig.text(0.5, 0.94, f"Data Split Summary  ·  8-dialect pooled benchmark "
         f"({tot:,} unique sentences)", ha="center", fontsize=12,
         fontweight="bold", color="#16233A")
for o in OUTS:
    fig.savefig(o / "data_split_summary_8class.png", dpi=200, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("saved data_split_summary_8class.png")
