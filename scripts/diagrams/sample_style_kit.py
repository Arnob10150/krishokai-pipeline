# Strict replication of the "Sample Diagrams" style (draw.io / Google-Drawings
# visual language): #C9DAF8 blue, #FFF2CC yellow, #D9EAD3 green circles,
# line-drawn robot / translation / person icons, gray arrows, bottom legend.
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import (FancyBboxPatch, FancyArrowPatch, Circle,
                                Ellipse, Arc, Polygon)

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

BLUE = "#C9DAF8"      # regional-dialect Bengali / data artifacts
YELLOW = "#FFF2CC"    # standard Bengali / processing steps
GREEN = "#D9EAD3"     # evaluation procedures
PURPLE = "#D9D2E9"    # raw datasets (draw.io light purple 3)
ORANGE = "#FCE5CD"    # model / training components (draw.io light orange 3)
RED = "#F4CCCC"       # configs / caveat banners (draw.io light red 3)
CYAN = "#D0E0E3"      # cached artifacts (draw.io light cyan 3)
EDGE = "#3B3B3B"      # thin box outline
ARROW = "#7F7F7F"     # gray arrows
LEGEND_TXT = "#17365D"
SEP = "#BFBFBF"


def rbox(ax, x, y, w, h, lines, color, fs=10.5, lw=1.1, rounding=0.9, z=3):
    """Rounded rectangle with centered text; `lines` may contain mathtext."""
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle=f"round,pad=0,rounding_size={rounding}",
                                fc=color, ec=EDGE, lw=lw, zorder=z))
    ax.text(x + w / 2, y + h / 2, lines, fontsize=fs, ha="center", va="center",
            color="black", zorder=z + 1, linespacing=1.45)


def gcircle(ax, cx, cy, rx, ry, lines, fs=9.5, z=3):
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, fc=GREEN, ec="#93A98D",
                         lw=1.1, zorder=z))
    ax.text(cx, cy, lines, fontsize=fs, ha="center", va="center",
            color="black", zorder=z + 1, linespacing=1.4)


def arrow(ax, p0, p1, lw=2.0, z=2, style="-|>", color=ARROW):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=16,
                                 lw=lw, color=color, zorder=z,
                                 shrinkA=2, shrinkB=2))


def robot(ax, cx, cy, s=1.0, z=6):
    """Line-drawn smiling robot head, as in the sample figures."""
    lw = 1.7 * s
    # ears
    for dx in (-1.95, 1.95):
        ax.add_patch(FancyBboxPatch((cx + dx * s - 0.22 * s, cy - 0.55 * s),
                                    0.44 * s, 1.1 * s,
                                    boxstyle="round,pad=0,rounding_size=0.2",
                                    fc="white", ec="black", lw=lw, zorder=z))
    # antenna
    ax.plot([cx, cx], [cy + 1.05 * s, cy + 1.75 * s], color="black", lw=lw, zorder=z)
    ax.add_patch(Circle((cx, cy + 1.95 * s), 0.22 * s, fc="white", ec="black",
                        lw=lw, zorder=z))
    # head
    ax.add_patch(FancyBboxPatch((cx - 1.75 * s, cy - 1.05 * s), 3.5 * s, 2.1 * s,
                                boxstyle="round,pad=0,rounding_size=0.65",
                                fc="white", ec="black", lw=lw, zorder=z + 1))
    # eyes
    for dx in (-0.72, 0.72):
        ax.add_patch(Circle((cx + dx * s, cy + 0.22 * s), 0.185 * s, fc="black",
                            ec="none", zorder=z + 2))
    # smile
    ax.add_patch(Arc((cx, cy - 0.05 * s), 1.5 * s, 1.1 * s, theta1=205,
                     theta2=335, ec="black", lw=lw, zorder=z + 2))


def translate_icon(ax, cx, cy, s=1.0, back="A", front="অ", z=6):
    """Two speech bubbles (back Latin, front Bengali) = conversion model."""
    lw = 1.5 * s
    # back bubble (upper-left)
    bx, by = cx - 1.15 * s, cy + 0.55 * s
    ax.add_patch(FancyBboxPatch((bx - 1.0 * s, by - 0.72 * s), 2.0 * s, 1.44 * s,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                fc="white", ec="black", lw=lw, zorder=z))
    ax.add_patch(Polygon([(bx - 0.55 * s, by - 0.70 * s),
                          (bx - 0.05 * s, by - 0.70 * s),
                          (bx - 0.75 * s, by - 1.25 * s)],
                         fc="white", ec="black", lw=lw * 0.85, zorder=z))
    ax.text(bx, by, back, fontsize=10 * s, fontweight="bold", ha="center",
            va="center", zorder=z + 3)
    # front bubble (lower-right)
    fx, fy = cx + 1.05 * s, cy - 0.62 * s
    ax.add_patch(FancyBboxPatch((fx - 1.0 * s, fy - 0.72 * s), 2.0 * s, 1.44 * s,
                                boxstyle="round,pad=0,rounding_size=0.35",
                                fc="white", ec="black", lw=lw, zorder=z + 1))
    ax.add_patch(Polygon([(fx + 0.05 * s, fy - 0.70 * s),
                          (fx + 0.55 * s, fy - 0.70 * s),
                          (fx + 0.80 * s, fy - 1.25 * s)],
                         fc="white", ec="black", lw=lw * 0.85, zorder=z + 1))
    ax.text(fx, fy, front, fontsize=9.5 * s, fontweight="bold", ha="center",
            va="center", zorder=z + 3, fontfamily="Nirmala UI")


def person(ax, cx, cy, r=1.3, z=6):
    """Black disc with white head-and-shoulders silhouette."""
    disc = Circle((cx, cy), r, fc="black", ec="black", lw=1.0, zorder=z)
    ax.add_patch(disc)
    head = Circle((cx, cy + 0.28 * r), 0.42 * r, fc="white", ec="none", zorder=z + 1)
    body = Ellipse((cx, cy - 0.75 * r), 1.5 * r, 1.1 * r, fc="white", ec="none",
                   zorder=z + 1)
    ax.add_patch(head)
    ax.add_patch(body)
    head.set_clip_path(disc)
    body.set_clip_path(disc)


def swatch(ax, x, y, color, shape="box"):
    if shape == "box":
        ax.add_patch(FancyBboxPatch((x, y - 0.9), 3.4, 1.8,
                                    boxstyle="round,pad=0,rounding_size=0.6",
                                    fc=color, ec=EDGE, lw=1.0, zorder=5))
    else:
        ax.add_patch(Ellipse((x + 1.7, y), 3.2, 2.4, fc=color, ec="#93A98D",
                             lw=1.0, zorder=5))


def legend_label(ax, x, y, text, fs=10):
    ax.text(x, y, text, fontsize=fs, ha="left", va="center",
            color=LEGEND_TXT, zorder=6)


def panel_title(ax, cx, y, text, fs=15):
    ax.text(cx, y, text, fontsize=fs, ha="center", va="center", color="black")


def separator(ax, x, y0, y1):
    ax.add_patch(mpatches.Rectangle((x - 0.22, y0), 0.44, y1 - y0, fc=SEP,
                                    ec="none", zorder=1))
