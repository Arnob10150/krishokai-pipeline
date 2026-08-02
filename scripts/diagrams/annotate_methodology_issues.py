"""
Mark up the methodology diagram with the factual issues found when its numbers
were checked against the repository's data and metrics files.

Red  = wrong value (contradicts measured data, or contradicts the diagram itself)
Amber = worth updating (not wrong, but now imprecise or incomplete)

Output: Book/figures/methodology_main_ISSUES.png
"""
from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "Book" / "figures" / "methodology_main.png"
OUT = ROOT / "Book" / "figures" / "methodology_main_ISSUES.png"

RED, AMBER, INK, SUB = "#D0342C", "#C57A00", "#1F2A37", "#5B6672"
PANEL_W = 700

# (n, colour, box, says, should_be, why)
ISSUES = [
    (1, RED, (378, 114, 566, 144), "Krishok QAs = 4,300 pairs", "3,330 pairs",
     "krishibot_dataset.csv has exactly 3,330 rows"),
    (2, RED, (952, 562, 1084, 604), "13,036 raw / 2,810 final", "13,916 raw / 2,819 final",
     "contradicts Stage 02, which correctly says 2,819"),
    (3, RED, (93, 1123, 224, 1174), "BanglaBERT (7 Dialects)", "8 Dialects",
     "contradicts the top box, which says 8 regional dialects"),
    (4, RED, (484, 1426, 650, 1470), "5 epochs, batch 8, warmup 200", "18 epochs, batch 32, LR 3e-4",
     "current tuned BanglaT5 config (best checkpoint at epoch 15)"),
    (5, RED, (236, 1800, 338, 1850), "SacreBLEU 17.26 / 73.1% fidelity", "24.91 / 83.8%",
     "current tuned BanglaT5 results"),
    (6, RED, (474, 1845, 574, 1882), "96.4% context precision", "99.40%",
     "measured SimpleFAISS = 0.993994 on 666 held-out queries"),
    (7, RED, (956, 1836, 1044, 1872), "96.15% test accuracy", "96.16%",
     "rounding: measured value is 96.16%"),
    (8, AMBER, (256, 1416, 350, 1460), "70/30 Train/Test Split", "70/30 stratified, 6 pooled corpora",
     "the split is now over the pooled corpus, not one dataset"),
    (9, AMBER, (68, 1812, 162, 1842), "Classification (no metric shown)", "add 87.28% acc / 84.14% macro-F1",
     "every other evaluation box carries its headline number"),
]


def font(sz, bold=False):
    for name in (("arialbd.ttf", "arial.ttf") if not bold else ("arialbd.ttf",)):
        try:
            return ImageFont.truetype(name if bold else name, sz)
        except OSError:
            continue
    for name in ("DejaVuSans-Bold.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, sz)
        except OSError:
            continue
    return ImageFont.load_default()


src = Image.open(SRC).convert("RGB")
W, H = src.size
canvas = Image.new("RGB", (W + PANEL_W, H), "white")
canvas.paste(src, (0, 0))
d = ImageDraw.Draw(canvas)

f_title = font(26, True)
f_num = font(17, True)
f_lbl = font(15, True)
f_body = font(14)

# ── markers on the diagram ──
for n, col, (x1, y1, x2, y2), *_ in ISSUES:
    for w in range(3):                      # thick rounded highlight
        d.rounded_rectangle((x1 - w, y1 - w, x2 + w, y2 + w), radius=7, outline=col)
    cx, cy = x1 - 13, y1 - 11               # numbered badge at top-left of the box
    if cx < 14:
        cx = x2 + 13
    d.ellipse((cx - 13, cy - 13, cx + 13, cy + 13), fill=col, outline="white", width=2)
    tw = d.textlength(str(n), font=f_num)
    d.text((cx - tw / 2, cy - 9), str(n), font=f_num, fill="white")

# ── legend panel ──
px = W + 26
d.line((W + 6, 0, W + 6, H), fill="#D6DBE1", width=2)
d.text((px, 30), "Issues found in this diagram", font=f_title, fill=INK)
d.text((px, 66), "checked against the repository's data and metrics files",
       font=f_body, fill=SUB)
d.rounded_rectangle((px, 96, px + 16, 112), radius=3, outline=RED, width=3)
d.text((px + 26, 94), "wrong value", font=f_lbl, fill=RED)
d.rounded_rectangle((px + 150, 96, px + 166, 112), radius=3, outline=AMBER, width=3)
d.text((px + 176, 94), "worth updating", font=f_lbl, fill=AMBER)

y = 136
for n, col, _box, says, should, why in ISSUES:
    d.ellipse((px, y + 2, px + 24, y + 26), fill=col, outline="white", width=2)
    tw = d.textlength(str(n), font=f_num)
    d.text((px + 12 - tw / 2, y + 6), str(n), font=f_num, fill="white")
    tx = px + 36
    for line in textwrap.wrap(f"says:  {says}", 48):
        d.text((tx, y), line, font=f_lbl, fill=INK)
        y += 19
    for line in textwrap.wrap(f"should be:  {should}", 48):
        d.text((tx, y), line, font=f_lbl, fill=col)
        y += 19
    for line in textwrap.wrap(why, 54):
        d.text((tx, y), line, font=f_body, fill=SUB)
        y += 17
    y += 16

d.text((px, y + 6), "Two of these contradict the diagram itself:", font=f_lbl, fill=INK)
d.text((px, y + 26), "7 vs 8 dialects, and 2,810 vs 2,819 lexicon entries.",
       font=f_body, fill=SUB)

canvas.save(OUT)
print("saved ->", OUT, canvas.size)
