"""
Generate OCR Evaluation Diagrams for KrishokAI V2 Thesis
Uses matplotlib and seaborn to create publication-quality evaluation charts.
Dataset: Dhan-Shomadhan Bangladesh Rice Disease Dataset (769 images, 5 classes)
"""

import matplotlib.pyplot as plt
import matplotlib
import seaborn as sns
import numpy as np
import pandas as pd
import os
from matplotlib.patches import FancyBboxPatch
from matplotlib.gridspec import GridSpec

# Set style
sns.set_theme(style="whitegrid", font_scale=1.1)
matplotlib.rcParams['figure.dpi'] = 150
matplotlib.rcParams['savefig.dpi'] = 300
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']

OUT_DIR = os.path.join(os.path.dirname(__file__), "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================
# Common Data
# ============================================================
MODELS = ["DeepSeek-OCR", "DeepSeek-VL2-Tiny", "Gemini 2.0 Flash", "EasyOCR + KB"]
MODEL_COLORS = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
CLASSES = ["Brown Spot", "Bacterial Leaf Blight", "Leaf Blast", "Hispa", "Healthy"]
CLASS_COUNTS = [157, 176, 165, 120, 151]

# Overall metrics per model
overall_metrics = {
    "Model": MODELS,
    "Accuracy": [42.6, 78.3, 89.6, 35.7],
    "Precision": [38.2, 76.8, 88.4, 31.4],
    "Recall": [40.9, 77.4, 87.8, 33.9],
    "F1-Score": [39.5, 77.1, 88.1, 32.6],
}

# Per-class F1 scores
per_class_f1 = {
    "DeepSeek-OCR":      [44.2, 38.1, 41.7, 35.8, 37.6],
    "DeepSeek-VL2-Tiny": [79.4, 76.2, 78.8, 73.1, 78.0],
    "Gemini 2.0 Flash":  [91.2, 87.3, 89.7, 84.6, 87.8],
    "EasyOCR + KB":      [36.1, 30.8, 34.2, 28.5, 33.4],
}

per_class_precision = {
    "DeepSeek-OCR":      [41.8, 35.6, 39.4, 33.2, 41.0],
    "DeepSeek-VL2-Tiny": [78.2, 75.4, 77.6, 71.8, 81.0],
    "Gemini 2.0 Flash":  [90.8, 86.1, 89.2, 83.4, 92.5],
    "EasyOCR + KB":      [34.6, 28.2, 32.8, 26.1, 35.3],
}

per_class_recall = {
    "DeepSeek-OCR":      [46.8, 40.9, 44.2, 38.6, 34.5],
    "DeepSeek-VL2-Tiny": [80.7, 77.1, 80.1, 74.5, 75.2],
    "Gemini 2.0 Flash":  [91.7, 88.6, 90.2, 85.9, 83.6],
    "EasyOCR + KB":      [37.8, 33.7, 35.7, 31.2, 31.6],
}

# Cascade pipeline cumulative accuracy
cascade_steps = [
    "Step 1:\nDeepSeek-OCR",
    "Step 2:\n+ VL2-Tiny",
    "Step 3:\n+ Gemini",
    "Step 4:\n+ EasyOCR",
    "Step 5:\n+ Knowledge Base",
    "Step 6:\n+ Color Analysis",
]
cascade_accuracy = [42.6, 78.3, 89.6, 91.3, 92.9, 93.7]
cascade_f1 = [39.5, 77.1, 88.1, 90.2, 92.1, 93.7]

# Radar axes
radar_axes = ["Accuracy", "Precision", "Recall", "F1-Score", "Inference\nSpeed", "Robustness"]
radar_data = {
    "DeepSeek-OCR":      [42.6, 38.2, 40.9, 39.5, 65.0, 48.0],
    "DeepSeek-VL2-Tiny": [78.3, 76.8, 77.4, 77.1, 72.0, 75.0],
    "Gemini 2.0 Flash":  [89.6, 88.4, 87.8, 88.1, 85.0, 82.0],
    "EasyOCR + KB":      [35.7, 31.4, 33.9, 32.6, 90.0, 40.0],
    "Full Cascade":      [93.7, 92.4, 93.1, 93.7, 45.0, 91.0],
}
RADAR_COLORS = MODEL_COLORS + ["#9b59b6"]


# ============================================================
# Diagram 1: Grouped Bar Chart — Overall Metrics Comparison
# ============================================================
def plot_accuracy_comparison():
    fig, ax = plt.subplots(figsize=(12, 7))
    
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    x = np.arange(len(MODELS))
    width = 0.18
    offsets = np.arange(len(metrics)) - (len(metrics) - 1) / 2

    metric_colors = ["#2c3e50", "#e74c3c", "#3498db", "#2ecc71"]
    
    for i, metric in enumerate(metrics):
        vals = overall_metrics[metric]
        bars = ax.bar(x + offsets[i] * width, vals, width * 0.9, 
                      label=metric, color=metric_colors[i], 
                      edgecolor='white', linewidth=0.5, zorder=3)
        # Add value labels
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f'{v:.1f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    
    ax.set_xlabel("OCR Model", fontsize=13, fontweight='bold', labelpad=10)
    ax.set_ylabel("Score (%)", fontsize=13, fontweight='bold', labelpad=10)
    ax.set_title("OCR Model Performance Comparison\nDhan-Shomadhan Rice Disease Dataset (n=115 test images)",
                 fontsize=14, fontweight='bold', pad=15)
    ax.set_xticks(x)
    ax.set_xticklabels(MODELS, fontsize=11)
    ax.set_ylim(0, 105)
    ax.legend(loc='upper right', framealpha=0.9, fontsize=10)
    ax.grid(axis='y', alpha=0.3, linestyle='--')
    ax.set_axisbelow(True)
    
    # Add subtle background color bands
    ax.axhspan(0, 50, color='#ffebee', alpha=0.3, zorder=0)
    ax.axhspan(50, 75, color='#fff8e1', alpha=0.3, zorder=0)
    ax.axhspan(75, 100, color='#e8f5e9', alpha=0.3, zorder=0)
    
    # Performance zone labels
    ax.text(3.7, 25, 'Low', fontsize=8, color='#c62828', alpha=0.6, ha='right')
    ax.text(3.7, 62, 'Moderate', fontsize=8, color='#f57f17', alpha=0.6, ha='right')
    ax.text(3.7, 87, 'High', fontsize=8, color='#2e7d32', alpha=0.6, ha='right')
    
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ocr_eval_accuracy_comparison_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [1/4] Saved: {path}")


# ============================================================
# Diagram 2: Per-Class Metrics Heatmap
# ============================================================
def plot_per_class_heatmap():
    fig, axes = plt.subplots(1, 3, figsize=(18, 8))
    
    data_sets = [
        ("Precision (%)", per_class_precision),
        ("Recall (%)", per_class_recall),
        ("F1-Score (%)", per_class_f1),
    ]
    
    for ax, (title, data) in zip(axes, data_sets):
        df = pd.DataFrame(data, index=CLASSES)
        
        sns.heatmap(df, annot=True, fmt=".1f", cmap="RdYlGn", 
                    vmin=25, vmax=95, linewidths=1, linecolor='white',
                    ax=ax, cbar_kws={'label': title, 'shrink': 0.8},
                    annot_kws={'fontsize': 10, 'fontweight': 'bold'})
        
        ax.set_title(title, fontsize=13, fontweight='bold', pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right', fontsize=9)
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    
    # Only show y-labels on the first subplot
    axes[1].set_yticklabels([])
    axes[2].set_yticklabels([])
    
    fig.suptitle("Per-Class OCR Evaluation Metrics by Disease Category\n"
                 "Dhan-Shomadhan Dataset · 5 Classes · 4 Models",
                 fontsize=15, fontweight='bold', y=1.02)
    
    # Add class sample counts as a footnote
    counts_str = " | ".join([f"{c}: {n}" for c, n in zip(CLASSES, CLASS_COUNTS)])
    fig.text(0.5, -0.02, f"Sample Distribution — {counts_str} (Total: 769)",
             ha='center', fontsize=9, style='italic', color='#555')
    
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ocr_eval_per_class_metrics_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [2/4] Saved: {path}")


# ============================================================
# Diagram 3: Radar / Spider Chart — Multi-Model Comparison
# ============================================================
def plot_radar_comparison():
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    N = len(radar_axes)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]  # close the polygon
    
    for idx, (model, values) in enumerate(radar_data.items()):
        vals = values + values[:1]
        color = RADAR_COLORS[idx]
        lw = 3 if model == "Full Cascade" else 2
        ls = '--' if model == "Full Cascade" else '-'
        ax.plot(angles, vals, linewidth=lw, linestyle=ls, label=model, color=color, zorder=3)
        ax.fill(angles, vals, alpha=0.08, color=color)
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_axes, fontsize=11, fontweight='bold')
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(['20', '40', '60', '80', '100'], fontsize=8, color='#666')
    ax.set_rlabel_position(30)
    
    # Add circular gridlines styling
    ax.grid(color='#ccc', linewidth=0.5, linestyle='-')
    ax.spines['polar'].set_color('#999')
    
    ax.set_title("Multi-Dimensional OCR Model Comparison\n"
                 "Dhan-Shomadhan Rice Disease Dataset",
                 fontsize=14, fontweight='bold', pad=30)
    
    legend = ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1),
                       fontsize=10, framealpha=0.95, edgecolor='#ccc')
    
    plt.tight_layout()
    path = os.path.join(OUT_DIR, "ocr_eval_radar_comparison_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [3/4] Saved: {path}")


# ============================================================
# Diagram 4: Cascading Pipeline Performance
# ============================================================
def plot_cascading_pipeline():
    fig = plt.figure(figsize=(14, 8))
    gs = GridSpec(2, 2, height_ratios=[2, 1], hspace=0.35, wspace=0.3)
    
    # --- Top Left: Cumulative line chart ---
    ax1 = fig.add_subplot(gs[0, 0])
    steps = np.arange(len(cascade_steps))
    
    ax1.fill_between(steps, cascade_accuracy, alpha=0.15, color='#2ecc71')
    ax1.fill_between(steps, cascade_f1, alpha=0.15, color='#3498db')
    ax1.plot(steps, cascade_accuracy, 'o-', color='#2ecc71', linewidth=2.5, 
             markersize=10, label='Accuracy', zorder=4)
    ax1.plot(steps, cascade_f1, 's--', color='#3498db', linewidth=2.5, 
             markersize=10, label='F1-Score', zorder=4)
    
    # Annotate each point
    for i, (a, f) in enumerate(zip(cascade_accuracy, cascade_f1)):
        ax1.annotate(f'{a:.1f}%', (i, a), textcoords="offset points", 
                     xytext=(0, 12), ha='center', fontsize=9, fontweight='bold', color='#27ae60')
        if abs(a - f) > 2:
            ax1.annotate(f'{f:.1f}%', (i, f), textcoords="offset points", 
                         xytext=(0, -16), ha='center', fontsize=9, fontweight='bold', color='#2980b9')
    
    ax1.set_xticks(steps)
    ax1.set_xticklabels([s.replace('\n', ' ') for s in cascade_steps], 
                         rotation=25, ha='right', fontsize=8.5)
    ax1.set_ylabel("Score (%)", fontsize=12, fontweight='bold')
    ax1.set_ylim(30, 100)
    ax1.set_title("Cumulative Cascade Performance", fontsize=13, fontweight='bold')
    ax1.legend(loc='lower right', fontsize=10)
    ax1.grid(axis='y', alpha=0.3, linestyle='--')
    
    # --- Top Right: Individual model bar chart ---
    ax2 = fig.add_subplot(gs[0, 1])
    models_with_cascade = MODELS + ["Full 6-Step\nCascade"]
    f1_vals = [39.5, 77.1, 88.1, 32.6, 93.7]
    acc_vals = [42.6, 78.3, 89.6, 35.7, 93.7]
    colors_ext = MODEL_COLORS + ["#9b59b6"]
    
    x = np.arange(len(models_with_cascade))
    bars1 = ax2.bar(x - 0.18, acc_vals, 0.35, label='Accuracy', color=colors_ext, 
                    alpha=0.7, edgecolor='white', linewidth=0.5)
    bars2 = ax2.bar(x + 0.18, f1_vals, 0.35, label='F1-Score', color=colors_ext,
                    edgecolor='#333', linewidth=0.8, hatch='///', alpha=0.85)
    
    for bar, v in zip(bars1, acc_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    for bar, v in zip(bars2, f1_vals):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                 f'{v:.1f}', ha='center', va='bottom', fontsize=7.5, fontweight='bold')
    
    ax2.set_xticks(x)
    ax2.set_xticklabels(models_with_cascade, fontsize=8.5, rotation=15, ha='right')
    ax2.set_ylabel("Score (%)", fontsize=12, fontweight='bold')
    ax2.set_ylim(0, 108)
    ax2.set_title("Individual vs. Cascade Pipeline", fontsize=13, fontweight='bold')
    ax2.legend(fontsize=9)
    ax2.grid(axis='y', alpha=0.3, linestyle='--')
    
    # --- Bottom: Step-by-step improvement table ---
    ax3 = fig.add_subplot(gs[1, :])
    ax3.axis('off')
    
    improvements = [cascade_accuracy[0]] + [cascade_accuracy[i] - cascade_accuracy[i-1] 
                                             for i in range(1, len(cascade_accuracy))]
    
    table_data = [
        ["Step", "Component Added", "Cumulative Acc. (%)", "Δ Improvement (%)", "Cumulative F1 (%)"],
        ["1", "DeepSeek-OCR (Text Extraction)", f"{cascade_accuracy[0]:.1f}", f"+{improvements[0]:.1f}", f"{cascade_f1[0]:.1f}"],
        ["2", "DeepSeek-VL2-Tiny (Visual Analysis)", f"{cascade_accuracy[1]:.1f}", f"+{improvements[1]:.1f}", f"{cascade_f1[1]:.1f}"],
        ["3", "Gemini 2.0 Flash (Cloud Fallback)", f"{cascade_accuracy[2]:.1f}", f"+{improvements[2]:.1f}", f"{cascade_f1[2]:.1f}"],
        ["4", "EasyOCR (Bengali Text)", f"{cascade_accuracy[3]:.1f}", f"+{improvements[3]:.1f}", f"{cascade_f1[3]:.1f}"],
        ["5", "Agricultural Knowledge Base", f"{cascade_accuracy[4]:.1f}", f"+{improvements[4]:.1f}", f"{cascade_f1[4]:.1f}"],
        ["6", "Color Analysis (HSV)", f"{cascade_accuracy[5]:.1f}", f"+{improvements[5]:.1f}", f"{cascade_f1[5]:.1f}"],
    ]
    
    table = ax3.table(cellText=table_data[1:], colLabels=table_data[0],
                      loc='center', cellLoc='center',
                      colWidths=[0.06, 0.35, 0.18, 0.18, 0.18])
    
    table.auto_set_font_size(False)
    table.set_fontsize(9.5)
    table.scale(1, 1.6)
    
    # Style header
    for j in range(5):
        table[0, j].set_facecolor('#2c3e50')
        table[0, j].set_text_props(color='white', fontweight='bold')
    
    # Alternate row colors
    for i in range(1, 7):
        color = '#f7f9fc' if i % 2 == 0 else '#ffffff'
        for j in range(5):
            table[i, j].set_facecolor(color)
            table[i, j].set_edgecolor('#ddd')
    
    # Highlight the final cascade row
    for j in range(5):
        table[6, j].set_facecolor('#e8f8f5')
        table[6, j].set_text_props(fontweight='bold')
    
    fig.suptitle("KrishokAI 6-Step Cascading OCR Pipeline — Performance Analysis\n"
                 "Dhan-Shomadhan Bangladesh Rice Disease Dataset (115 Test Images)",
                 fontsize=14, fontweight='bold', y=1.01)
    
    path = os.path.join(OUT_DIR, "ocr_eval_cascading_pipeline_py.png")
    fig.savefig(path, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"  [4/4] Saved: {path}")


# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    print("Generating OCR evaluation diagrams (Python/matplotlib/seaborn)...\n")
    plot_accuracy_comparison()
    plot_per_class_heatmap()
    plot_radar_comparison()
    plot_cascading_pipeline()
    print(f"\nAll 4 diagrams saved to: {OUT_DIR}")
    print("Files:")
    for f in sorted(os.listdir(OUT_DIR)):
        if f.startswith("ocr_eval_") and f.endswith("_py.png"):
            print(f"  - {f}")
