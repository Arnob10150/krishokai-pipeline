"""
"Network blueprint" architecture-diagram kit: 3D isometric blocks with depth
and drop shadows, flat technical icons (database, neural net, chip, document
stack, funnel, gauge, cloud, gears), and bold tapered arrows. Designed for
methodology/architecture figures that should read like an engineering blueprint
rather than flat boxes.
"""
import unicodedata
from pathlib import Path as _Path

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from matplotlib.patches import (FancyBboxPatch, Circle, Ellipse, Arc, Polygon,
                                PathPatch, Rectangle)
from matplotlib.path import Path
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
import matplotlib.image as mpimg
import matplotlib.colors as mcolors

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

LOGO_DIR = _Path(__file__).resolve().parent / "logos"
_LOGO_CACHE = {}


def _load_logo(name):
    if name not in _LOGO_CACHE:
        p = LOGO_DIR / f"{name}.png"
        _LOGO_CACHE[name] = mpimg.imread(str(p)) if p.exists() else None
    return _LOGO_CACHE[name]


def _bn(text):
    """NFD-decompose Bengali so precomposed two-part vowels render in matplotlib."""
    return unicodedata.normalize("NFD", text)

# ---- blueprint palette: deep-ink text, cool technical fills, accent hues ----
INK = "#16233A"
SUBINK = "#54637A"
PALETTES = {
    "blue":   ("#EAF2FD", "#BcD6F5", "#2F6FB5"),
    "teal":   ("#E6F6F4", "#BFE8E0", "#1F8A80"),
    "green":  ("#EAF6E7", "#C7E7BE", "#4E9A45"),
    "amber":  ("#FDF3E0", "#F6DCA9", "#C88A24"),
    "purple": ("#F0EBFA", "#D6C7EF", "#6E4CB0"),
    "rose":   ("#FCEAEC", "#F4C6CC", "#C0405A"),
    "slate":  ("#EEF1F6", "#D2D9E6", "#5B6B85"),
}
GRID = "#DCE6F2"


def _darken(hex_c, f=0.72):
    r, g, b = mcolors.to_rgb(hex_c)
    return (r * f, g * f, b * f)


def blueprint_bg(ax, xmax, ymax, step=5):
    """Faint blueprint grid."""
    for x in np.arange(0, xmax + 1, step):
        ax.plot([x, x], [0, ymax], color=GRID, lw=0.6, zorder=0)
    for y in np.arange(0, ymax + 1, step):
        ax.plot([0, xmax], [y, y], color=GRID, lw=0.6, zorder=0)


def block3d(ax, x, y, w, h, color="blue", depth=1.6, title="", body="",
            icon=None, title_fs=10.5, body_fs=8.0, z=3):
    """Isometric 3D block: front face + top face + right face, drop shadow."""
    light, mid, dark = PALETTES[color]
    dcol = _darken(mid, 0.82)
    scol = _darken(mid, 0.62)
    # drop shadow
    ax.add_patch(FancyBboxPatch((x + 0.5, y - 0.7), w, h,
                                boxstyle="round,pad=0,rounding_size=0.5",
                                fc="#c3ccd8", ec="none", alpha=0.55, zorder=z - 1))
    # top face (parallelogram)
    ax.add_patch(Polygon([(x, y + h), (x + depth, y + h + depth),
                          (x + w + depth, y + h + depth), (x + w, y + h)],
                         closed=True, fc=dcol, ec=_darken(dark, 0.9), lw=1.0, zorder=z))
    # right face
    ax.add_patch(Polygon([(x + w, y + h), (x + w + depth, y + h + depth),
                          (x + w + depth, y + depth), (x + w, y)],
                         closed=True, fc=scol, ec=_darken(dark, 0.9), lw=1.0, zorder=z))
    # front face
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=light, ec=dark, lw=1.6, zorder=z + 1))
    # accent header bar
    ax.add_patch(FancyBboxPatch((x, y + h - 2.6), w, 2.6,
                                boxstyle="round,pad=0,rounding_size=0.4",
                                fc=mid, ec="none", zorder=z + 2))
    ax.add_patch(Rectangle((x, y + h - 2.6), w, 0.9, fc=mid, ec="none", zorder=z + 2))
    tx = x + w / 2
    if icon:
        icon(ax, x + 3.0, y + h - 1.3, 1.0, dark)
        ax.text(x + 5.4, y + h - 1.3, title, fontsize=title_fs, fontweight="bold",
                color=INK, ha="left", va="center", zorder=z + 4)
    else:
        ax.text(tx, y + h - 1.3, title, fontsize=title_fs, fontweight="bold",
                color=INK, ha="center", va="center", zorder=z + 4)
    if body:
        ax.text(tx, y + (h - 2.6) / 2, body, fontsize=body_fs, color=INK,
                ha="center", va="center", zorder=z + 4, linespacing=1.5)


def slab_stack(ax, x, y, w, h, color="purple", n=4, gap=0.7, title="", body="",
               title_fs=9.5, body_fs=7.4, z=3):
    """Stacked slabs for tensors / batched / repeated computation."""
    light, mid, dark = PALETTES[color]
    for i in range(n - 1, 0, -1):
        ax.add_patch(FancyBboxPatch((x + i * gap, y + i * gap), w, h,
                                    boxstyle="round,pad=0,rounding_size=0.4",
                                    fc=mid, ec=dark, lw=1.0, zorder=z + (n - i)))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.4",
                                fc=light, ec=dark, lw=1.6, zorder=z + n + 1))
    ax.text(x + w / 2, y + h - 1.4, title, fontsize=title_fs, fontweight="bold",
            color=INK, ha="center", va="top", zorder=z + n + 2)
    if body:
        ax.text(x + w / 2, y + h / 2 - 0.6, body, fontsize=body_fs, color=INK,
                ha="center", va="center", zorder=z + n + 2, linespacing=1.4)


def big_arrow(ax, x0, y0, x1, y1, color="#3C4B63", width=1.4, head=2.6, z=20):
    """Bold tapered block arrow."""
    dx, dy = x1 - x0, y1 - y0
    L = np.hypot(dx, dy)
    ux, uy = dx / L, dy / L
    px, py = -uy, ux
    bx, by = x1 - ux * head, y1 - uy * head
    pts = [(x0 + px * width, y0 + py * width),
           (bx + px * width, by + py * width),
           (bx + px * head, by + py * head),
           (x1, y1),
           (bx - px * head, by - py * head),
           (bx - px * width, by - py * width),
           (x0 - px * width, y0 - py * width)]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=z))


def label(ax, x, y, text, fs=7.6, color=SUBINK, style="italic", ha="center", va="center", weight="normal"):
    ax.text(x, y, text, fontsize=fs, color=color, style=style, ha=ha, va=va,
            zorder=30, fontweight=weight, linespacing=1.35)


# ───────────────────────────── ICONS ─────────────────────────────
def ic_database(ax, cx, cy, s, c):
    w, h = 1.5 * s, 1.9 * s
    for dy in (-0.55, 0.15):
        ax.add_patch(Arc((cx, cy + dy * s), w * 2, 0.7 * s, theta1=180, theta2=360, ec=c, lw=1.6, zorder=40))
    ax.add_patch(Ellipse((cx, cy + 0.85 * s), w * 2, 0.7 * s, fc="white", ec=c, lw=1.6, zorder=40))
    ax.plot([cx - w, cx - w], [cy - 0.55 * s, cy + 0.85 * s], color=c, lw=1.6, zorder=40)
    ax.plot([cx + w, cx + w], [cy - 0.55 * s, cy + 0.85 * s], color=c, lw=1.6, zorder=40)


def ic_neural(ax, cx, cy, s, c):
    cols = [[-1.3, 0.0, 1.3], [-0.8, 0.8], [-1.3, 0.0, 1.3]]
    xs = [-1.6, 0.0, 1.6]
    pts = []
    for xi, ys in zip(xs, cols):
        col = [(cx + xi * s, cy + yy * s) for yy in ys]
        pts.append(col)
    for a in pts[0]:
        for b in pts[1]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=0.7, alpha=0.6, zorder=39)
    for a in pts[1]:
        for b in pts[2]:
            ax.plot([a[0], b[0]], [a[1], b[1]], color=c, lw=0.7, alpha=0.6, zorder=39)
    for col in pts:
        for p in col:
            ax.add_patch(Circle(p, 0.34 * s, fc="white", ec=c, lw=1.3, zorder=41))


def ic_chip(ax, cx, cy, s, c):
    r = 1.35 * s
    ax.add_patch(FancyBboxPatch((cx - r, cy - r), 2 * r, 2 * r,
                                boxstyle="round,pad=0,rounding_size=0.25",
                                fc="white", ec=c, lw=1.6, zorder=40))
    for d in np.linspace(-0.7, 0.7, 3):
        ax.plot([cx + d * s, cx + d * s], [cy + r, cy + r + 0.5 * s], color=c, lw=1.2, zorder=40)
        ax.plot([cx + d * s, cx + d * s], [cy - r - 0.5 * s, cy - r], color=c, lw=1.2, zorder=40)
        ax.plot([cx - r - 0.5 * s, cx - r], [cy + d * s, cy + d * s], color=c, lw=1.2, zorder=40)
        ax.plot([cx + r, cx + r + 0.5 * s], [cy + d * s, cy + d * s], color=c, lw=1.2, zorder=40)
    ax.add_patch(Rectangle((cx - 0.55 * s, cy - 0.55 * s), 1.1 * s, 1.1 * s, fc=c, ec="none", alpha=0.35, zorder=40))


def ic_docs(ax, cx, cy, s, c):
    for k, off in enumerate((0.5, 0.0, -0.5)):
        ax.add_patch(FancyBboxPatch((cx - 1.1 * s + off * 0.6 * s, cy - 1.4 * s - off * 0.5 * s),
                                    2.0 * s, 2.6 * s, boxstyle="round,pad=0,rounding_size=0.2",
                                    fc="white", ec=c, lw=1.3, zorder=40 + k))
    for dy in (0.7, 0.15, -0.4):
        ax.plot([cx - 0.5 * s + 0.4 * s, cx + 0.7 * s], [cy + dy * s - 0.5 * s, cy + dy * s - 0.5 * s],
                color=c, lw=0.9, zorder=44)


def ic_funnel(ax, cx, cy, s, c):
    ax.add_patch(Polygon([(cx - 1.5 * s, cy + 1.4 * s), (cx + 1.5 * s, cy + 1.4 * s),
                          (cx + 0.35 * s, cy - 0.2 * s), (cx + 0.35 * s, cy - 1.5 * s),
                          (cx - 0.35 * s, cy - 1.5 * s), (cx - 0.35 * s, cy - 0.2 * s)],
                         closed=True, fc="white", ec=c, lw=1.5, zorder=40))


def ic_filter(ax, cx, cy, s, c):
    ic_funnel(ax, cx, cy, s, c)


def ic_gauge(ax, cx, cy, s, c):
    ax.add_patch(Arc((cx, cy - 0.3 * s), 3.0 * s, 3.0 * s, theta1=0, theta2=180, ec=c, lw=1.8, zorder=40))
    ang = np.radians(125)
    ax.plot([cx, cx + 1.1 * s * np.cos(ang)], [cy - 0.3 * s, cy - 0.3 * s + 1.1 * s * np.sin(ang)],
            color=c, lw=1.8, zorder=41)
    ax.add_patch(Circle((cx, cy - 0.3 * s), 0.22 * s, fc=c, ec="none", zorder=42))


def ic_cloud(ax, cx, cy, s, c):
    for dx, dy, r in [(-0.8, -0.1, 0.8), (0.0, 0.35, 1.0), (0.9, -0.05, 0.75)]:
        ax.add_patch(Circle((cx + dx * s, cy + dy * s), r * s, fc="white", ec=c, lw=1.5, zorder=40))
    ax.add_patch(Rectangle((cx - 1.6 * s, cy - 0.9 * s), 3.2 * s, 1.0 * s, fc="white", ec="none", zorder=41))
    ax.plot([cx - 1.6 * s, cx + 1.6 * s], [cy - 0.9 * s, cy - 0.9 * s], color=c, lw=1.5, zorder=42)


def ic_split(ax, cx, cy, s, c):
    ax.add_patch(Circle((cx - 1.2 * s, cy), 0.34 * s, fc=c, ec="none", zorder=41))
    for dy in (1.0, 0.0, -1.0):
        ax.add_patch(Circle((cx + 1.2 * s, cy + dy * s), 0.34 * s, fc="white", ec=c, lw=1.3, zorder=41))
        ax.plot([cx - 0.9 * s, cx + 0.9 * s], [cy, cy + dy * s], color=c, lw=1.0, zorder=40)


def ic_tag(ax, cx, cy, s, c):
    ax.add_patch(Polygon([(cx - 1.4 * s, cy + 0.9 * s), (cx + 0.5 * s, cy + 0.9 * s),
                          (cx + 1.5 * s, cy), (cx + 0.5 * s, cy - 0.9 * s),
                          (cx - 1.4 * s, cy - 0.9 * s)], closed=True,
                         fc="white", ec=c, lw=1.5, zorder=40))
    ax.add_patch(Circle((cx - 0.7 * s, cy), 0.28 * s, fc=c, ec="none", zorder=41))


def ic_bubble(ax, cx, cy, s, c):
    ax.add_patch(FancyBboxPatch((cx - 1.5 * s, cy - 0.9 * s), 3.0 * s, 1.9 * s,
                                boxstyle="round,pad=0,rounding_size=0.5",
                                fc="white", ec=c, lw=1.5, zorder=40))
    ax.add_patch(Polygon([(cx - 0.7 * s, cy - 0.8 * s), (cx - 0.1 * s, cy - 0.8 * s),
                          (cx - 0.9 * s, cy - 1.6 * s)], closed=True, fc="white", ec=c, lw=1.2, zorder=41))


# ═══════════════════ high-level architecture primitives ═══════════════════
def place_logo(ax, cx, cy, logo, size, z=12):
    """Place a logo image centered at (cx,cy) spanning `size` data units (square),
    using imshow+extent so it is exact in data coordinates regardless of aspect."""
    img = _load_logo(logo)
    r = size / 2.0
    if img is not None:
        ax.imshow(img, extent=[cx - r, cx + r, cy - r, cy + r], zorder=z,
                  interpolation="antialiased", aspect="auto")
    else:
        ax.text(cx, cy, "?", fontsize=size * 3, ha="center", va="center", zorder=z)


def logo_node(ax, cx, cy, logo, caption="", sub="", logo_h=7.0, cap_fs=9.0,
              sub_fs=7.2, disc=True, disc_color="#FFFFFF", disc_edge="#C4D2E4", z=10):
    """Brand/model logo on a soft disc, caption + sub below (icon-above-text)."""
    r = logo_h * 0.62
    if disc:
        ax.add_patch(Circle((cx, cy), r, fc=disc_color, ec=disc_edge, lw=1.4, zorder=z))
        ax.add_patch(Circle((cx, cy), r, fc="none", ec="#EAF0F8", lw=3.0, zorder=z - 1))
    place_logo(ax, cx, cy, logo, logo_h * 0.78, z=z + 2)
    ytop = cy - r - 1.2
    if caption:
        ax.text(cx, ytop, caption, fontsize=cap_fs, fontweight="bold", color=INK,
                ha="center", va="top", zorder=z + 4, linespacing=1.3)
        ytop -= cap_fs * 0.16 + 1.6
    if sub:
        ax.text(cx, ytop, sub, fontsize=sub_fs, color=SUBINK, ha="center", va="top",
                zorder=z + 4, linespacing=1.3)


def person_speaking(ax, cx, cy, s=1.0, body="#3F6FB0", bubble_text="", bubble_side="right",
                    bubble_fc="#FFFFFF", bubble_ec="#3C4B63", bn=True, fs=7.0, z=12):
    """Seated/standing person silhouette with a speech bubble (optionally Bengali)."""
    # head + shoulders
    ax.add_patch(Circle((cx, cy + 2.1 * s), 1.15 * s, fc=body, ec="none", zorder=z))
    ax.add_patch(mpatches.Wedge((cx, cy - 0.3 * s), 2.1 * s, 0, 180, fc=body, ec="none", zorder=z))
    if bubble_text:
        w = max(9.0, 0.42 * max(len(l) for l in bubble_text.split("\n")) + 3) * s
        h = (bubble_text.count("\n") + 1) * 2.2 * s + 1.6 * s
        bx = cx + (2.4 * s if bubble_side == "right" else -2.4 * s - w)
        by = cy + 1.4 * s
        ax.add_patch(FancyBboxPatch((bx, by), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                    fc=bubble_fc, ec=bubble_ec, lw=1.4, zorder=z + 1))
        tailx = bx if bubble_side == "right" else bx + w
        ax.add_patch(Polygon([(tailx, by + 0.6 * s), (tailx, by + 2.0 * s),
                              (tailx + (-1.4 if bubble_side == "right" else 1.4) * s, by + 0.4 * s)],
                             closed=True, fc=bubble_fc, ec=bubble_ec, lw=1.2, zorder=z + 1))
        txt = _bn(bubble_text) if bn else bubble_text
        ax.text(bx + w / 2, by + h / 2, txt, fontsize=fs, ha="center", va="center",
                zorder=z + 3, fontfamily=("Nirmala UI" if bn else None), linespacing=1.4)


def layer_slices(ax, cx, cy, n=6, w=15, slice_h=1.15, gap=0.55, color="amber",
                 depth=3.2, title="", body="", label_side=None, z=6):
    """Stacked isometric planes (transformer-layer slices) to symbolize a deep model."""
    light, mid, dark = PALETTES[color]
    total = n * (slice_h + gap)
    y0 = cy - total / 2
    for i in range(n):
        yy = y0 + i * (slice_h + gap)
        shade = 0.78 + 0.22 * (i / max(n - 1, 1))
        fc = tuple(min(1, c * shade) for c in mcolors.to_rgb(mid))
        # top face
        ax.add_patch(Polygon([(cx - w / 2, yy + slice_h), (cx - w / 2 + depth, yy + slice_h + depth),
                              (cx + w / 2 + depth, yy + slice_h + depth), (cx + w / 2, yy + slice_h)],
                             closed=True, fc=tuple(c * 0.9 for c in fc), ec=dark, lw=0.8, zorder=z + i))
        # right face
        ax.add_patch(Polygon([(cx + w / 2, yy + slice_h), (cx + w / 2 + depth, yy + slice_h + depth),
                              (cx + w / 2 + depth, yy + depth), (cx + w / 2, yy)],
                             closed=True, fc=tuple(c * 0.72 for c in fc), ec=dark, lw=0.8, zorder=z + i))
        # front face
        ax.add_patch(FancyBboxPatch((cx - w / 2, yy), w, slice_h,
                                    boxstyle="round,pad=0,rounding_size=0.15",
                                    fc=fc, ec=dark, lw=1.0, zorder=z + i + 0.5))
    if title:
        ax.text(cx + depth / 2, y0 + total + depth + 1.4, title, fontsize=9.6,
                fontweight="bold", color=INK, ha="center", va="bottom", zorder=z + n + 2)
    if body and label_side:
        lx = cx + w / 2 + depth + 2.0 if label_side == "right" else cx - w / 2 - 2.0
        ha = "left" if label_side == "right" else "right"
        ax.text(lx, cy, body, fontsize=7.4, color=SUBINK, ha=ha, va="center",
                zorder=z + n + 2, linespacing=1.4, style="italic")


def chip_row(ax, x, y, w, h, items, color="blue", fs=7.2, z=8):
    """A horizontal strip of small labeled sub-cells (token row / lexicon entries)."""
    light, mid, dark = PALETTES[color]
    n = len(items)
    cw = w / n
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.3",
                                fc=light, ec=dark, lw=1.4, zorder=z))
    for i, it in enumerate(items):
        if i:
            ax.plot([x + i * cw, x + i * cw], [y + 0.4, y + h - 0.4], color=dark, lw=0.8, alpha=0.5, zorder=z + 1)
        ax.text(x + (i + 0.5) * cw, y + h / 2, it, fontsize=fs, ha="center", va="center",
                color=INK, zorder=z + 2, fontfamily="Nirmala UI")
