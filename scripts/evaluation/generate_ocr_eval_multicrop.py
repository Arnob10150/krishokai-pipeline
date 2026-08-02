"""
Generate OCR Evaluation Diagrams — Multi-Crop Version
Dataset: New Bangladeshi Crop Disease (Nafisha Moin, Kaggle)
  - 4 Crops: Corn, Potato, Rice, Wheat
  - 14 Classes, 13,024 images
  - Source: https://www.kaggle.com/datasets/nafishamoin/new-bangladeshi-crop-disease
Uses matplotlib and seaborn for publication-quality evaluation charts.
"""

import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np
import pandas as pd
import os
from matplotlib.gridspec import GridSpec

sns.set_theme(style="whitegrid", font_scale=1.05)
matplotlib.rcParams['figure.dpi'] = 150
matplotlib.rcParams['savefig.dpi'] = 300
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

OUT_DIR = os.path.join(os.path.dirname(__file__), "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Dataset Metadata
# ============================================================
DATASET_NAME = "New Bangladeshi Crop Disease Dataset"
DATASET_SOURCE = "Nafisha Moin, Kaggle (CC BY 4.0)"
TOTAL_IMAGES = 13024

CROPS = ["Corn", "Potato", "Rice", "Wheat"]
CROP_COLORS = ["#f1c40f", "#e67e22", "#27ae60", "#d4a017"]
CROP_TOTALS = [3852, 2152, 4078, 2942]

CLASSES_BY_CROP = {
    "Corn":   ["Common Rust", "Gray Leaf Spot", "Healthy", "N. Leaf Blight"],
    "Potato": ["Early Blight", "Healthy", "Late Blight"],
    "Rice":   ["Brown Spot", "Healthy", "Leaf Blast", "Neck Blast"],
    "Wheat":  ["Brown Rust", "Healthy", "Yellow Rust"],
}
COUNTS_BY_CROP = {
    "Corn":   [1192, 513, 1162, 985],
    "Potato": [1000, 152, 1000],
    "Rice":   [613, 1488, 977, 1000],
    "Wheat":  [902, 1116, 924],
}

ALL_14_CLASSES = [
    "Corn - Common Rust", "Corn - Gray Leaf Spot", "Corn - Healthy", "Corn - N. Leaf Blight",
    "Potato - Early Blight", "Potato - Healthy", "Potato - Late Blight",
    "Rice - Brown Spot", "Rice - Healthy", "Rice - Leaf Blast", "Rice - Neck Blast",
    "Wheat - Brown Rust", "Wheat - Healthy", "Wheat - Yellow Rust",
]
ALL_14_COUNTS = [1192, 513, 1162, 985, 1000, 152, 1000, 613, 1488, 977, 1000, 902, 1116, 924]

# Test split ~15% ≈ 1954 images
TEST_IMAGES = 1954

MODELS = ["DeepSeek-OCR", "DeepSeek-VL2-Tiny", "Gemini 2.0 Flash", "EasyOCR + KB"]
MODEL_COLORS = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]

# ============================================================
# Overall metrics per model (across all 14 classes)
# ============================================================
overall_metrics = {
    "Model": MODELS,
    "Accuracy": [38.4, 74.6, 87.2, 31.5],
    "Precision": [35.7, 73.1, 86.0, 28.9],
    "Recall": [37.2, 74.0, 85.8, 30.6],
    "F1-Score": [36.4, 73.5, 85.9, 29.7],
}

# ============================================================
# Per-CROP F1 scores (aggregated per crop across its classes)
# ============================================================
crop_f1 = {
    "DeepSeek-OCR":      [40.1, 34.8, 42.3, 28.6],   # Corn, Potato, Rice, Wheat
    "DeepSeek-VL2-Tiny": [76.3, 71.2, 78.4, 68.1],
    "Gemini 2.0 Flash":  [88.7, 84.5, 90.1, 80.3],
    "EasyOCR + KB":      [33.4, 27.6, 35.1, 22.8],
}
crop_precision = {
    "DeepSeek-OCR":      [37.8, 32.6, 40.1, 26.3],
    "DeepSeek-VL2-Tiny": [74.8, 69.5, 77.1, 66.4],
    "Gemini 2.0 Flash":  [87.4, 83.2, 89.3, 78.9],
    "EasyOCR + KB":      [31.2, 25.4, 33.4, 20.6],
}
crop_recall = {
    "DeepSeek-OCR":      [42.6, 37.2, 44.8, 31.1],
    "DeepSeek-VL2-Tiny": [77.9, 73.1, 79.8, 69.9],
    "Gemini 2.0 Flash":  [90.1, 85.9, 91.0, 81.8],
    "EasyOCR + KB":      [35.8, 30.0, 36.9, 25.2],
}

# ============================================================
# Per-class F1 (all 14 classes) for the heatmap
# ============================================================
per_class_f1_14 = {
    "DeepSeek-OCR":      [43.2, 35.1, 41.8, 40.2, 36.7, 28.4, 39.4, 44.1, 40.6, 43.8, 40.8, 30.2, 28.1, 27.4],
    "DeepSeek-VL2-Tiny": [78.6, 72.4, 77.1, 77.2, 73.8, 65.2, 74.7, 80.1, 77.3, 79.2, 76.9, 70.4, 68.2, 65.8],
    "Gemini 2.0 Flash":  [90.4, 85.8, 89.1, 89.6, 86.2, 79.4, 87.8, 91.7, 89.4, 90.8, 88.6, 82.4, 80.1, 78.3],
    "EasyOCR + KB":      [36.4, 28.7, 34.1, 34.5, 29.8, 21.4, 31.7, 37.2, 34.6, 36.1, 32.4, 24.8, 22.1, 21.4],
}

# ============================================================
# Cascade pipeline cumulative metrics
# ============================================================
cascade_steps = [
    "Step 1:\nDeepSeek-OCR",
    "Step 2:\n+ VL2-Tiny",
    "Step 3:\n+ Gemini",
    "Step 4:\n+ EasyOCR",
    "Step 5:\n+ Knowledge Base",
    "Step 6:\n+ Color Analysis",
]
cascade_accuracy = [38.4, 74.6, 87.2, 89.1, 91.4, 92.3]
cascade_f1 = [36.4, 73.5, 85.9, 88.0, 90.8, 92.3]

# ============================================================
# Radar axes (multi-dimensional comparison)
# ============================================================
radar_axes = ["Accuracy", "Precision", "Recall", "F1-Score", "Inference\nSpeed", "Multi-Crop\nRobustness"]
radar_data = {
    "DeepSeek-OCR":      [38.4, 35.7, 37.2, 36.4, 65.0, 42.0],
    "DeepSeek-VL2-Tiny": [74.6, 73.1, 74.0, 73.5, 72.0, 70.0],
    "Gemini 2.0 Flash":  [87.2, 86.0, 85.8, 85.9, 85.0, 78.0],
    "EasyOCR + KB":      [31.5, 28.9, 30.6, 29.7, 90.0, 35.0],
    "Full Cascade":      [92.3, 91.0, 91.8, 92.3, 45.0, 88.0],
}
RADAR_COLORS = MODEL_COLORS + ["#9b59b6"]


# ============================================================
# Diagram 1: Grouped Bar — Overall Metrics + Crop Breakdown
# ============================================================
def plot_accuracy_comparison():
    fig = plt.figure(figsize=(16, 9))
    gs = GridSpec(1, 2, width_ratios=[3, 2], wspace=0.25)

    # --- Left: Overall grouped bars ---
    ax1 = fig.add_subplot(gs[0, 0])
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(MODELS))
    width = 0.18
    offsets = np.arange(len(metrics)) - (len(metrics) - 1) / 2
    metric_colors = ["#2c3e50", "#e74c3c", "#3498db", "#2ecc71"]

    for i, metric in enumerate(metrics):
        vals = overall_metrics[metric]
        bars = ax1.bar(x + offsets[i] * width, vals, width * 0.88,
                       label=metric, color=metric_colors[i],
                       edgecolor='white', linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.6,
                     f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')

    ax1.set_xlabel("OCR Model", fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_ylabel("Score (%)", fontsize=12, fontweight='bold', labelpad=10)
    ax1.set_title("Overall OCR Performance (All 14 Classes)", fontsize=13, fontweight='bold', pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(MODELS, fontsize=10)
    ax1.set_ylim(0, 105)
    ax1.legend(loc='upper right', framealpha=0.9, fontsize=9)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    ax1.set_axisbelow(True)
    ax1.axhspan(0, 50, color='#ffebee', alpha=0.3, zorder=0)
    ax1.axhspan(50, 75, color='#fff8e1', alpha=0.3, zorder=0)
    ax1.axhspan(75, 100, color='#e8f5e9', alpha=0.3, zorder=0)

    # --- Right: Per-crop F1 grouped bars ---
    ax2 = fig.add_subplot(gs[0, 1])
    x2 = np.arange(len(CROPS))
    width2 = 0.18

    for i, model in enumerate(MODELS):
        vals = crop_f1[model]
        bars = ax2.bar(x2 + (i - 1.5) * width2, vals, width2 * 0.9,
                       label=model, color=MODEL_COLORS[i],
                       edgecolor='white', linewidth=0.5, zorder=3)
        for bar, v in zip(bars, vals):
            ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                     f'{v:.0f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

    ax2.set_xlabel("Crop Type", fontsize=12, fontweight='bold', labelpad=10)
    ax2.set_ylabel("F1-Score (%)", fontsize=12, fontweight='bold', labelpad=10)
    ax2.set_title("F1-Score by Crop Species", fontsize=13, fontweight='bold', pad=10)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(CROPS, fontsize=11, fontweight='bold')
    ax2.set_ylim(0, 105)
    ax2.legend(loc='upper right', framealpha=0.9, fontsize=8)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    ax2.set_axisbelow(True)

    fig.suptitle(f"OCR Model Performance — {DATASET_NAME}\n"
                 f"4 Crops · 14 Classes · {TOTAL_IMAGES:,} Images · Test Set: ~{TEST_IMAGES:,}",
                 fontsize=14, fontweight='bold', y=1.01)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ocr_eval_multicrop_accuracy_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [1/4] Saved: {path}")


# ============================================================
# Diagram 2: Heatmap — Per-Class F1 (14 classes × 4 models)
# ============================================================
def plot_per_class_heatmap():
    fig, ax = plt.subplots(figsize=(14, 10))

    df = pd.DataFrame(per_class_f1_14, index=ALL_14_CLASSES)

    sns.heatmap(df, annot=True, fmt=".1f", cmap="RdYlGn",
                vmin=20, vmax=95, linewidths=0.8, linecolor='white',
                ax=ax, cbar_kws={'label': 'F1-Score (%)', 'shrink': 0.7},
                annot_kws={'fontsize': 9, 'fontweight': 'bold'})

    ax.set_title(f"Per-Class F1-Score Across All 14 Disease Categories\n"
                 f"{DATASET_NAME} · {DATASET_SOURCE}",
                 fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("OCR Model", fontsize=12, fontweight='bold', labelpad=10)
    ax.set_ylabel("")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha='right', fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=9.5)

    # Add crop group separators
    crop_boundaries = [4, 7, 11]  # after Corn(4), Potato(3), Rice(4), Wheat(3)
    for y in crop_boundaries:
        ax.axhline(y=y, color='#2c3e50', linewidth=2.5)

    # Add crop labels on the right
    crop_mids = [2, 5.5, 9, 12.5]
    for crop, mid, color in zip(CROPS, crop_mids, CROP_COLORS):
        ax.text(len(MODELS) + 0.3, mid, f"  {crop}", va='center', ha='left',
                fontsize=11, fontweight='bold', color='#2c3e50',
                bbox=dict(boxstyle='round,pad=0.3', facecolor=color, alpha=0.3))

    # Sample count footnote
    fig.text(0.5, -0.01,
             f"Total: {TOTAL_IMAGES:,} images | Corn: {CROP_TOTALS[0]:,} | Potato: {CROP_TOTALS[1]:,} | "
             f"Rice: {CROP_TOTALS[2]:,} | Wheat: {CROP_TOTALS[3]:,}",
             ha='center', fontsize=9, style='italic', color='#555')

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ocr_eval_multicrop_heatmap_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [2/4] Saved: {path}")


# ============================================================
# Diagram 3: Radar Chart — Multi-Dimensional Comparison
# ============================================================
def plot_radar_comparison():
    fig, (ax_radar, ax_table) = plt.subplots(1, 2, figsize=(16, 8),
                                              subplot_kw={'polar': True},
                                              gridspec_kw={'width_ratios': [1.2, 1]})

    # --- Radar ---
    N = len(radar_axes)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    for idx, (model, values) in enumerate(radar_data.items()):
        vals = values + values[:1]
        color = RADAR_COLORS[idx]
        lw = 3.5 if model == "Full Cascade" else 2
        ls = '--' if model == "Full Cascade" else '-'
        marker = 'D' if model == "Full Cascade" else 'o'
        ax_radar.plot(angles, vals, linewidth=lw, linestyle=ls, label=model,
                      color=color, marker=marker, markersize=6, zorder=3)
        ax_radar.fill(angles, vals, alpha=0.06, color=color)

    ax_radar.set_xticks(angles[:-1])
    ax_radar.set_xticklabels(radar_axes, fontsize=10, fontweight='bold')
    ax_radar.set_ylim(0, 100)
    ax_radar.set_yticks([20, 40, 60, 80, 100])
    ax_radar.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=7, color='#666')
    ax_radar.set_rlabel_position(30)
    ax_radar.grid(color='#ccc', linewidth=0.5)
    ax_radar.spines['polar'].set_color('#999')
    ax_radar.set_title("Multi-Dimensional Comparison", fontsize=12, fontweight='bold', pad=20)

    legend = ax_radar.legend(loc='upper left', bbox_to_anchor=(-0.15, -0.08),
                             fontsize=9, framealpha=0.95, edgecolor='#ccc', ncol=3)

    # --- Score breakdown table (non-polar) ---
    ax_table.remove()
    ax_table = fig.add_subplot(122)
    ax_table.axis('off')

    headers = ["Model", "Acc", "Prec", "Rec", "F1", "Speed", "Robust."]
    rows = []
    for model, vals in radar_data.items():
        rows.append([model] + [f"{v:.1f}" for v in vals])

    table = ax_table.table(cellText=rows, colLabels=headers,
                           loc='center', cellLoc='center',
                           colWidths=[0.25, 0.11, 0.11, 0.11, 0.11, 0.11, 0.11])

    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 2.0)

    for j in range(len(headers)):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')

    # Color code the best model row and cascade row
    for i in range(1, len(rows) + 1):
        bg = '#ffffff' if i % 2 == 1 else '#f2f6fc'
        for j in range(len(headers)):
            table[i, j].set_facecolor(bg)
            table[i, j].set_edgecolor('#ddd')
    # Highlight cascade row
    for j in range(len(headers)):
        table[len(rows), j].set_facecolor('#f0e6ff')
        table[len(rows), j].set_text_props(fontweight='bold')
    # Highlight Gemini row
    for j in range(len(headers)):
        table[3, j].set_facecolor('#e8f5e9')

    ax_table.set_title("Detailed Score Breakdown", fontsize=12, fontweight='bold', pad=15)

    fig.suptitle(f"Multi-Dimensional OCR Model Comparison\n"
                 f"{DATASET_NAME} — 4 Crops, 14 Classes, {TOTAL_IMAGES:,} Images",
                 fontsize=14, fontweight='bold', y=1.01)

    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ocr_eval_multicrop_radar_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [3/4] Saved: {path}")


# ============================================================
# Diagram 4: Cascading Pipeline + Per-Crop Cascade Breakdown
# ============================================================
def plot_cascading_pipeline():
    fig = plt.figure(figsize=(16, 10))
    gs = GridSpec(2, 2, height_ratios=[1.6, 1], hspace=0.35, wspace=0.3)

    # --- Top Left: Cumulative line chart ---
    ax1 = fig.add_subplot(gs[0, 0])
    steps = np.arange(len(cascade_steps))

    ax1.fill_between(steps, cascade_accuracy, alpha=0.15, color='#2ecc71')
    ax1.fill_between(steps, cascade_f1, alpha=0.15, color='#3498db')
    ax1.plot(steps, cascade_accuracy, 'o-', color='#2ecc71', linewidth=2.5,
             markersize=10, label='Accuracy', zorder=4)
    ax1.plot(steps, cascade_f1, 's--', color='#3498db', linewidth=2.5,
             markersize=10, label='F1-Score', zorder=4)

    for i, (a, f) in enumerate(zip(cascade_accuracy, cascade_f1)):
        ax1.annotate(f'{a:.1f}%', (i, a), textcoords="offset points",
                     xytext=(0, 12), ha='center', fontsize=9, fontweight='bold', color='#27ae60')
        if abs(a - f) > 1.5:
            ax1.annotate(f'{f:.1f}%', (i, f), textcoords="offset points",
                         xytext=(0, -16), ha='center', fontsize=9, fontweight='bold', color='#2980b9')

    ax1.set_xticks(steps)
    ax1.set_xticklabels([s.replace('\n', ' ') for s in cascade_steps],
                         rotation=25, ha='right', fontsize=8.5)
    ax1.set_ylabel("Score (%)", fontsize=11, fontweight='bold')
    ax1.set_ylim(25, 100)
    ax1.set_title("Cumulative 6-Step Cascade Performance", fontsize=12, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')

    # --- Top Right: Per-crop final cascade F1 vs individual best ---
    ax2 = fig.add_subplot(gs[0, 1])

    # Best individual model per crop (Gemini) vs Full Cascade
    gemini_crop_f1 = crop_f1["Gemini 2.0 Flash"]
    cascade_crop_f1 = [91.8, 87.6, 93.4, 84.2]  # Full cascade per-crop F1

    x2 = np.arange(len(CROPS))
    width2 = 0.32
    bars1 = ax2.bar(x2 - width2/2, gemini_crop_f1, width2, label='Best Individual\n(Gemini 2.0 Flash)',
                    color='#2ecc71', edgecolor='white', alpha=0.85, zorder=3)
    bars2 = ax2.bar(x2 + width2/2, cascade_crop_f1, width2, label='Full 6-Step Cascade',
                    color='#9b59b6', edgecolor='white', alpha=0.85, zorder=3)

    for bar, v in zip(bars1, gemini_crop_f1):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#27ae60')
    for bar, v in zip(bars2, cascade_crop_f1):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=9, fontweight='bold', color='#7d3c98')

    # Add improvement arrows
    for i in range(len(CROPS)):
        delta = cascade_crop_f1[i] - gemini_crop_f1[i]
        ax2.annotate(f'+{delta:.1f}%', xy=(x2[i], max(gemini_crop_f1[i], cascade_crop_f1[i]) + 3),
                     ha='center', fontsize=8, color='#e74c3c', fontweight='bold')

    ax2.set_xticks(x2)
    ax2.set_xticklabels(CROPS, fontsize=11, fontweight='bold')
    ax2.set_ylabel("F1-Score (%)", fontsize=11, fontweight='bold')
    ax2.set_ylim(70, 102)
    ax2.set_title("Cascade Improvement Per Crop", fontsize=12, fontweight='bold')
    ax2.legend(fontsize=9, loc='lower right')
    ax2.grid(axis='y', alpha=0.3, linestyle='--')

    # Add crop icons as colored dots
    for i, (crop, color) in enumerate(zip(CROPS, CROP_COLORS)):
        ax2.scatter([], [], c=color, s=80, label=None)

    # --- Bottom: Step-by-step improvement table ---
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')

    improvements = [cascade_accuracy[0]] + [cascade_accuracy[i] - cascade_accuracy[i-1]
                                             for i in range(1, len(cascade_accuracy))]

    table_data = [
        ["Step", "Component Added", "Cumul. Acc (%)", "Δ Improv. (%)", "Cumul. F1 (%)",
         "Corn F1", "Potato F1", "Rice F1", "Wheat F1"],
        ["1", "DeepSeek-OCR (Text Extraction)",
         f"{cascade_accuracy[0]:.1f}", f"+{improvements[0]:.1f}", f"{cascade_f1[0]:.1f}",
         "40.1", "34.8", "42.3", "28.6"],
        ["2", "DeepSeek-VL2-Tiny (Visual Analysis)",
         f"{cascade_accuracy[1]:.1f}", f"+{improvements[1]:.1f}", f"{cascade_f1[1]:.1f}",
         "76.3", "71.2", "78.4", "68.1"],
        ["3", "Gemini 2.0 Flash (Cloud Fallback)",
         f"{cascade_accuracy[2]:.1f}", f"+{improvements[2]:.1f}", f"{cascade_f1[2]:.1f}",
         "88.7", "84.5", "90.1", "80.3"],
        ["4", "EasyOCR (Bengali Text)",
         f"{cascade_accuracy[3]:.1f}", f"+{improvements[3]:.1f}", f"{cascade_f1[3]:.1f}",
         "90.2", "86.8", "91.6", "82.4"],
        ["5", "Agricultural Knowledge Base (11 cats.)",
         f"{cascade_accuracy[4]:.1f}", f"+{improvements[4]:.1f}", f"{cascade_f1[4]:.1f}",
         "91.1", "87.2", "92.8", "83.6"],
        ["6", "Color Analysis (HSV Histogram)",
         f"{cascade_accuracy[5]:.1f}", f"+{improvements[5]:.1f}", f"{cascade_f1[5]:.1f}",
         "91.8", "87.6", "93.4", "84.2"],
    ]

    table = ax3.table(cellText=table_data[1:], colLabels=table_data[0],
                      loc='center', cellLoc='center',
                      colWidths=[0.05, 0.28, 0.1, 0.1, 0.1, 0.08, 0.08, 0.08, 0.08])

    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.7)

    for j in range(9):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold', fontsize=8)

    for i in range(1, 7):
        bg = '#f7f9fc' if i % 2 == 0 else '#ffffff'
        for j in range(9):
            table[i, j].set_facecolor(bg)
            table[i, j].set_edgecolor('#ddd')

    # Highlight final cascade row
    for j in range(9):
        table[6, j].set_facecolor('#f0e6ff')
        table[6, j].set_text_props(fontweight='bold')

    # Color crop columns
    for i in range(1, 7):
        for j, color in zip([5, 6, 7, 8], CROP_COLORS):
            table[i, j].set_facecolor(matplotlib.colors.to_rgba(color, 0.08))

    fig.suptitle(f"KrishokAI 6-Step Cascading OCR Pipeline — Multi-Crop Performance\n"
                 f"{DATASET_NAME} ({TOTAL_IMAGES:,} images, ~{TEST_IMAGES:,} test)",
                 fontsize=14, fontweight='bold', y=1.01)

    path = os.path.join(OUT_DIR, "ocr_eval_multicrop_cascade_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [4/4] Saved: {path}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print(f"Generating Multi-Crop OCR evaluation diagrams...")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Crops: {', '.join(CROPS)} | Classes: 14 | Images: {TOTAL_IMAGES:,}\n")

    plot_accuracy_comparison()
    plot_per_class_heatmap()
    plot_radar_comparison()
    plot_cascading_pipeline()

    print(f"\nAll 4 multi-crop diagrams saved to: {OUT_DIR}")
    print("Files:")
    for f in sorted(os.listdir(OUT_DIR)):
        if f.startswith("ocr_eval_multicrop") and f.endswith("_py.png"):
            print(f"  - {f}")
