from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "latex_project" / "figures" / "llm_evaluation_diagrams"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#1A1A1A"
BAR_BLUE = "#5B84C4"
STRAT = {"zero-shot": "#5B84C4", "few-shot": "#E0A458", "chain-of-thought": "#7FAE72"}

MODELS = ["llama-3.2-3b", "deepseek-7b", "gemma-3-4b", "qwen2.5-1.5b", "nemotron-mini-4b"]
DISPLAY = {
    "llama-3.2-3b": "Llama-3.2-3B",
    "deepseek-7b": "DeepSeek-7B",
    "gemma-3-4b": "Gemma-3-4B",
    "qwen2.5-1.5b": "Qwen2.5-1.5B",
    "nemotron-mini-4b": "Nemotron-Mini-4B",
}
STRATS = ["zero-shot", "few-shot", "chain-of-thought"]
METRICS = ["BERTScore", "BLEU Score", "Completeness", "Correctness", "Conciseness"]

DATA = {
    ("llama-3.2-3b", "zero-shot"): [0.65, 1.82, 5.00, 5.00, 5.00],
    ("llama-3.2-3b", "few-shot"): [0.55, 2.32, 5.00, 5.00, 5.00],
    ("llama-3.2-3b", "chain-of-thought"): [0.47, 1.70, 5.00, 5.00, 5.00],
    ("deepseek-7b", "zero-shot"): [0.49, 0.37, 5.00, 4.55, 4.44],
    ("deepseek-7b", "few-shot"): [0.44, 2.19, 4.85, 4.39, 5.00],
    ("deepseek-7b", "chain-of-thought"): [0.47, 1.64, 5.00, 5.00, 5.00],
    ("gemma-3-4b", "zero-shot"): [0.50, 1.28, 4.62, 4.38, 4.71],
    ("gemma-3-4b", "few-shot"): [0.53, 1.96, 4.82, 4.60, 4.83],
    ("gemma-3-4b", "chain-of-thought"): [0.51, 1.74, 4.88, 4.72, 4.70],
    ("qwen2.5-1.5b", "zero-shot"): [0.34, 1.00, 3.91, 3.42, 4.40],
    ("qwen2.5-1.5b", "few-shot"): [0.31, 0.40, 3.97, 3.86, 4.10],
    ("qwen2.5-1.5b", "chain-of-thought"): [0.47, 1.01, 5.00, 5.00, 4.40],
    ("nemotron-mini-4b", "zero-shot"): [0.71, 1.85, 4.90, 4.78, 4.62],
    ("nemotron-mini-4b", "few-shot"): [0.67, 1.08, 5.00, 4.92, 4.78],
    ("nemotron-mini-4b", "chain-of-thought"): [0.65, 0.74, 5.00, 5.00, 4.68],
}

SPEED = {
    "llama-3.2-3b": 18.6,
    "deepseek-7b": 0.9,
    "gemma-3-4b": 11.8,
    "qwen2.5-1.5b": 17.5,
    "nemotron-mini-4b": 19.4,
}

MEMORY_GB = {
    "llama-3.2-3b": 2.0,
    "deepseek-7b": 4.0,
    "gemma-3-4b": 3.1,
    "qwen2.5-1.5b": 1.0,
    "nemotron-mini-4b": 4.36,
}


def style_ax(ax, grid_axis="y"):
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.spines["left"].set_color("#BBBBBB")
    ax.spines["bottom"].set_color("#BBBBBB")
    ax.tick_params(colors="#555555", labelsize=9)
    if grid_axis == "y":
        ax.yaxis.grid(True, color="#E3E3E3", lw=0.8)
    else:
        ax.xaxis.grid(True, color="#E3E3E3", lw=0.8)
    ax.set_axisbelow(True)


def mean_metric(model, metric_index):
    return float(np.mean([DATA[(model, strategy)][metric_index] for strategy in STRATS]))


def normalized_quality(model):
    bert = mean_metric(model, 0) / max(mean_metric(m, 0) for m in MODELS)
    bleu = mean_metric(model, 1) / max(mean_metric(m, 1) for m in MODELS)
    qualitative = np.mean([mean_metric(model, i) / 5.0 for i in (2, 3, 4)])
    return float(np.mean([bert, bleu, qualitative]))


def fig01_quality_distribution():
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=200)
    metric_map = {"Completeness": 2, "Correctness": 3, "Conciseness": 4}
    xs = np.arange(len(MODELS))
    width = 0.24
    for ax, (title, metric_index) in zip(axes, metric_map.items()):
        for offset, strategy in enumerate(STRATS):
            values = [DATA[(model, strategy)][metric_index] for model in MODELS]
            bars = ax.bar(xs + (offset - 1) * width, values, width * 0.92, color=STRAT[strategy],
                          label=strategy if title == "Completeness" else None)
            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.07, f"{value:.1f}",
                        ha="center", va="bottom", fontsize=6.8, color="#444444")
        ax.set_title(f"{title} (mean, 0-5)", fontsize=11, color=INK, pad=10)
        ax.set_xticks(xs)
        ax.set_xticklabels([DISPLAY[m] for m in MODELS], rotation=20, ha="right", fontsize=8)
        ax.set_ylim(0, 5.75)
        style_ax(ax)
    legend = axes[0].legend(loc="upper left", bbox_to_anchor=(0.01, 0.23), fontsize=8, frameon=True)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#D0D7E2")
    legend.get_frame().set_alpha(0.95)
    fig.tight_layout()
    fig.savefig(OUT / "llm_eval_01_quality_scores.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig02_heatmap():
    rows = [(model, strategy) for model in MODELS for strategy in STRATS]
    values = np.array([DATA[row] for row in rows], dtype=float)
    normalized = np.zeros_like(values)
    for col_index in range(values.shape[1]):
        max_value = values[:, col_index].max()
        normalized[:, col_index] = values[:, col_index] / max_value

    fig, ax = plt.subplots(figsize=(11.8, 8.0), dpi=200)
    image = ax.imshow(normalized, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            value = values[row_index, col_index]
            color = "white" if normalized[row_index, col_index] > 0.62 else INK
            ax.text(col_index, row_index, f"{value:.2f}", ha="center", va="center",
                    fontsize=8.5, color=color)

    ax.set_xticks(range(len(METRICS)))
    ax.set_xticklabels(METRICS, fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{DISPLAY[model]} / {strategy}" for model, strategy in rows], fontsize=8.2)
    for group_index in range(1, len(MODELS)):
        ax.axhline(group_index * len(STRATS) - 0.5, color="white", lw=2.5)
    ax.set_title("LLM Model x Prompting Strategy Performance Heatmap\n"
                 "(cell color scaled per metric; annotations show raw values)",
                 fontsize=12.5, color=INK, pad=12)
    for spine in ax.spines.values():
        spine.set_visible(False)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.02)
    colorbar.set_label("fraction of per-metric maximum", fontsize=9, color="#555555")
    colorbar.ax.tick_params(labelsize=8, colors="#555555")
    fig.tight_layout()
    fig.savefig(OUT / "llm_eval_02_model_strategy_heatmap.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig03_speed():
    items = sorted(SPEED.items(), key=lambda item: item[1])
    labels = [DISPLAY[model] for model, _ in items]
    values = [value for _, value in items]
    fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
    bars = ax.barh(labels, values, color=BAR_BLUE, height=0.58)
    for bar, value in zip(bars, values):
        ax.text(value + 0.35, bar.get_y() + bar.get_height() / 2, f"{value:.1f}",
                va="center", fontsize=9.2, color=INK)
    ax.set_xlabel("tokens per second", fontsize=10, color="#555555")
    ax.set_title("LLM Generation Speed Comparison", fontsize=12, color=INK, pad=10)
    ax.set_xlim(0, max(values) + 4)
    style_ax(ax, grid_axis="x")
    fig.tight_layout()
    fig.savefig(OUT / "llm_eval_03_generation_speed.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig04_radar():
    metrics = ["BERTScore", "BLEU", "Completeness", "Correctness", "Conciseness"]
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    colors = ["#5B84C4", "#E0A458", "#7FAE72", "#8E6BBE", "#C45161"]

    fig, ax = plt.subplots(figsize=(7.4, 7.4), dpi=200, subplot_kw={"polar": True})
    for color, model in zip(colors, MODELS):
        values = [
            mean_metric(model, 0) / max(mean_metric(m, 0) for m in MODELS),
            mean_metric(model, 1) / max(mean_metric(m, 1) for m in MODELS),
            mean_metric(model, 2) / 5.0,
            mean_metric(model, 3) / 5.0,
            mean_metric(model, 4) / 5.0,
        ]
        values += values[:1]
        ax.plot(angles, values, color=color, linewidth=2, label=DISPLAY[model])
        ax.fill(angles, values, color=color, alpha=0.08)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metrics, fontsize=9, color="#555555")
    ax.set_yticks([0.25, 0.50, 0.75, 1.00])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8, color="#777777")
    ax.set_ylim(0, 1.0)
    ax.set_title("Normalized LLM Evaluation Profile", fontsize=12, color=INK, pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.10), fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "llm_eval_04_normalized_radar.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig05_tradeoff():
    quality = [normalized_quality(model) for model in MODELS]
    speeds = [SPEED[model] for model in MODELS]
    memory = [MEMORY_GB[model] for model in MODELS]
    sizes = [180 + value * 80 for value in memory]
    colors = ["#5B84C4", "#E0A458", "#7FAE72", "#8E6BBE", "#C45161"]

    fig, ax = plt.subplots(figsize=(9.8, 5.4), dpi=200)
    ax.scatter(speeds, quality, s=sizes, c=colors, alpha=0.85, edgecolor="white", linewidth=1.5)
    for model, speed, score in zip(MODELS, speeds, quality):
        ax.text(speed + 0.35, score, DISPLAY[model], fontsize=8.5, color=INK, va="center")
    ax.set_xlabel("generation speed (tokens/sec)", fontsize=10, color="#555555")
    ax.set_ylabel("normalized quality score", fontsize=10, color="#555555")
    ax.set_title("LLM Quality-Speed-Memory Trade-off", fontsize=12, color=INK, pad=10)
    ax.set_xlim(0, max(speeds) + 6)
    ax.set_ylim(0.55, 1.03)
    ax.text(0.99, 0.02, "bubble size = approximate memory footprint",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="#666666", style="italic")
    style_ax(ax, grid_axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "llm_eval_05_quality_speed_tradeoff.png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def write_readme():
    readme = OUT / "README.md"
    readme.write_text(
        "# LLM Evaluation Diagrams\n\n"
        "This folder contains five evaluation-style LLM diagrams for the thesis. "
        "The figures include Llama, DeepSeek, Gemma, Qwen, and Nemotron only.\n\n"
        "## Files\n\n"
        "- `llm_eval_01_quality_scores.png` - Completeness, correctness, and conciseness by model and prompting strategy\n"
        "- `llm_eval_02_model_strategy_heatmap.png` - Model x strategy heatmap across BERTScore, BLEU, and qualitative scores\n"
        "- `llm_eval_03_generation_speed.png` - Generation throughput comparison\n"
        "- `llm_eval_04_normalized_radar.png` - Normalized multi-metric profile\n"
        "- `llm_eval_05_quality_speed_tradeoff.png` - Quality, speed, and memory trade-off chart\n\n"
        "The editable source is `scripts/diagrams/generate_llm_evaluation_diagrams.py`.\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    fig01_quality_distribution()
    fig02_heatmap()
    fig03_speed()
    fig04_radar()
    fig05_tradeoff()
    write_readme()
    print(f"saved diagrams to {OUT}")
