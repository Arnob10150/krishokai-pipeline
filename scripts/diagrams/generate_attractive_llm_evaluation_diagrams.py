from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from generate_llm_evaluation_diagrams import DATA, DISPLAY, MEMORY_GB, METRICS, MODELS, SPEED, STRATS

matplotlib.rcParams["font.family"] = "sans-serif"
matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "release" / "latex_project" / "figures" / "llm_evaluation_diagrams" / "attractive"
OUT.mkdir(parents=True, exist_ok=True)

INK = "#182136"
MUTED = "#637083"
GRID = "#D9E1EA"
BG = "#F7F9FC"
MODEL_COLORS = {
    "llama-3.2-3b": "#486FB6",
    "deepseek-7b": "#E09A3E",
    "gemma-3-4b": "#6FA86D",
    "qwen2.5-1.5b": "#7C66B0",
    "nemotron-mini-4b": "#C25563",
}
STRAT_COLORS = {"zero-shot": "#5B84C4", "few-shot": "#E0A458", "chain-of-thought": "#7FAE72"}
SHORT_LABELS = {
    "llama-3.2-3b": "Llama 3.2",
    "deepseek-7b": "DeepSeek 7B",
    "gemma-3-4b": "Gemma 3",
    "qwen2.5-1.5b": "Qwen 2.5",
    "nemotron-mini-4b": "Nemotron Mini",
}


def metric_mean(model, metric_index):
    return float(np.mean([DATA[(model, strategy)][metric_index] for strategy in STRATS]))


def quality_score(model):
    maxima = [max(metric_mean(candidate, i) for candidate in MODELS) for i in range(len(METRICS))]
    normalized = [metric_mean(model, i) / maxima[i] for i in range(len(METRICS))]
    return float(np.mean(normalized))


def best_strategy_score(model, strategy):
    values = DATA[(model, strategy)]
    return float(np.mean([values[0] / 0.65, values[1] / 2.32, values[2] / 5, values[3] / 5, values[4] / 5]))


def style_card(ax):
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_color("#CBD5E1")
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)


def save(fig, name):
    fig.savefig(OUT / name, dpi=220, bbox_inches="tight", facecolor=BG)
    plt.close(fig)


def fig01_executive_dashboard():
    fig = plt.figure(figsize=(16, 10.8), dpi=240, facecolor="white")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.08], height_ratios=[1.0, 1.0],
                          left=0.06, right=0.97, top=0.845, bottom=0.08,
                          wspace=0.28, hspace=0.44)
    fig.suptitle("LLM Evaluation Dashboard", fontsize=25, fontweight="bold", color=INK, y=0.975)
    fig.text(0.5, 0.928, "Five-model benchmark across quality, prompting strategy, and deployment speed",
             ha="center", va="center", fontsize=11, color=MUTED)

    models_sorted = sorted(MODELS, key=quality_score, reverse=True)
    scores = [quality_score(model) for model in models_sorted]

    ax1 = fig.add_subplot(gs[0, 0])
    style_card(ax1)
    bars = ax1.barh([SHORT_LABELS[m] for m in models_sorted], scores,
                    color=[MODEL_COLORS[m] for m in models_sorted], height=0.58)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1.05)
    ax1.set_xlabel("normalized quality score", color=MUTED)
    ax1.set_title("A. Overall Quality Ranking", fontsize=13, fontweight="bold", color=INK, pad=10)
    for bar, value in zip(bars, scores):
        ax1.text(value + 0.015, bar.get_y() + bar.get_height() / 2,
                 f"{value:.2f}", va="center", fontsize=9, color=INK)

    ax2 = fig.add_subplot(gs[0, 1])
    style_card(ax2)
    x = np.arange(len(MODELS))
    width = 0.22
    for index, strategy in enumerate(STRATS):
        values = [best_strategy_score(model, strategy) for model in MODELS]
        bars = ax2.bar(x + (index - 1) * width, values, width,
                       label=strategy, color=STRAT_COLORS[strategy])
        for bar, value in zip(bars, values):
            ax2.text(bar.get_x() + bar.get_width() / 2, value + 0.015,
                     f"{value:.2f}", ha="center", va="bottom", fontsize=7.2, color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels([SHORT_LABELS[m] for m in MODELS], rotation=20, ha="right")
    ax2.set_ylim(0, 1.08)
    ax2.set_ylabel("normalized score", color=MUTED)
    ax2.set_title("B. Prompt Strategy Score", fontsize=13, fontweight="bold", color=INK, pad=10)
    legend = ax2.legend(frameon=True, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=3)
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_edgecolor("#D0D7E2")
    legend.get_frame().set_alpha(0.98)

    ax3 = fig.add_subplot(gs[1, 0])
    style_card(ax3)
    ax3.scatter([SPEED[m] for m in MODELS], [quality_score(m) for m in MODELS],
                s=[220 + MEMORY_GB[m] * 90 for m in MODELS],
                c=[MODEL_COLORS[m] for m in MODELS], edgecolor="white",
                linewidth=1.6, alpha=0.92)
    label_offsets = {
        "llama-3.2-3b": (-1.15, -0.006),
        "deepseek-7b": (0.35, -0.002),
        "gemma-3-4b": (0.35, 0.000),
        "qwen2.5-1.5b": (0.35, -0.012),
        "nemotron-mini-4b": (0.35, 0.000),
    }
    for model in MODELS:
        dx, dy = label_offsets[model]
        ax3.text(SPEED[model] + dx, quality_score(model) + dy,
                 SHORT_LABELS[model], fontsize=8.8, color=INK, va="center")
    ax3.set_xlim(0, max(SPEED.values()) + 3.0)
    ax3.set_ylim(0.68, 1.02)
    ax3.set_xlabel("generation speed (tokens/sec)", color=MUTED)
    ax3.set_ylabel("normalized quality score", color=MUTED)
    ax3.set_title("C. Quality-Speed Trade-off", fontsize=13, fontweight="bold", color=INK, pad=10)
    ax3.text(0.98, 0.04, "bubble size = memory footprint", transform=ax3.transAxes,
             ha="right", va="bottom", fontsize=8, color=MUTED, style="italic")

    ax4 = fig.add_subplot(gs[1, 1])
    metric_values = np.array([[metric_mean(model, metric_index) for metric_index in range(len(METRICS))]
                              for model in MODELS])
    normalized = np.zeros_like(metric_values)
    for col in range(metric_values.shape[1]):
        normalized[:, col] = metric_values[:, col] / metric_values[:, col].max()
    image = ax4.imshow(normalized, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax4.set_xticks(np.arange(len(METRICS)))
    ax4.set_xticklabels(["BERT", "BLEU", "Comp.", "Corr.", "Conc."], fontsize=9)
    ax4.set_yticks(np.arange(len(MODELS)))
    ax4.set_yticklabels([SHORT_LABELS[m] for m in MODELS], fontsize=9)
    for row in range(len(MODELS)):
        for col in range(len(METRICS)):
            text_color = "white" if normalized[row, col] > 0.68 else INK
            ax4.text(col, row, f"{metric_values[row, col]:.2f}",
                     ha="center", va="center", fontsize=8.2, color=text_color)
    ax4.set_title("D. Average Metric Heatmap", fontsize=13, fontweight="bold", color=INK, pad=10)
    for spine in ax4.spines.values():
        spine.set_visible(False)
    ax4.tick_params(colors=MUTED)
    colorbar = fig.colorbar(image, ax=ax4, fraction=0.045, pad=0.025)
    colorbar.set_label("normalized", fontsize=8.5, color=MUTED)
    colorbar.ax.tick_params(labelsize=8, colors=MUTED)

    fig.savefig(OUT / "llm_attractive_01_evaluation_dashboard.png",
                dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig02_model_scorecards():
    fig, ax = plt.subplots(figsize=(12, 6.5), dpi=220, facecolor=BG)
    ax.set_facecolor(BG)
    ax.axis("off")
    fig.suptitle("LLM Evaluation Scorecards", fontsize=21, fontweight="bold", color=INK, y=0.97)

    sorted_models = sorted(MODELS, key=quality_score, reverse=True)
    card_width = 0.18
    card_height = 0.72
    for idx, model in enumerate(sorted_models):
        x0 = 0.035 + idx * 0.19
        y0 = 0.12
        rect = plt.Rectangle((x0, y0), card_width, card_height, transform=ax.transAxes,
                             facecolor="white", edgecolor="#CBD5E1", linewidth=1.2)
        ax.add_patch(rect)
        ax.add_patch(plt.Rectangle((x0, y0 + card_height - 0.06), card_width, 0.06, transform=ax.transAxes,
                                   facecolor=MODEL_COLORS[model], edgecolor=MODEL_COLORS[model]))
        ax.text(x0 + 0.015, y0 + card_height - 0.12, DISPLAY[model], transform=ax.transAxes,
                fontsize=10.5, fontweight="bold", color=INK)
        ax.text(x0 + 0.015, y0 + card_height - 0.20, f"Quality {quality_score(model):.2f}",
                transform=ax.transAxes, fontsize=16, fontweight="bold", color=MODEL_COLORS[model])
        lines = [
            ("BERT", metric_mean(model, 0), 0.65),
            ("BLEU", metric_mean(model, 1), 2.32),
            ("Speed", SPEED[model], max(SPEED.values())),
            ("Memory", MEMORY_GB[model], max(MEMORY_GB.values())),
        ]
        for line_idx, (label, value, max_value) in enumerate(lines):
            y = y0 + card_height - 0.30 - line_idx * 0.105
            ax.text(x0 + 0.015, y, label, transform=ax.transAxes, fontsize=8.5, color=MUTED)
            ax.text(x0 + card_width - 0.018, y, f"{value:.2f}" if label != "Speed" else f"{value:.1f}",
                    transform=ax.transAxes, fontsize=8.5, color=INK, ha="right")
            ax.add_patch(plt.Rectangle((x0 + 0.015, y - 0.035), card_width - 0.03, 0.018,
                                       transform=ax.transAxes, facecolor="#E5EAF1", edgecolor="none"))
            ax.add_patch(plt.Rectangle((x0 + 0.015, y - 0.035), (card_width - 0.03) * min(value / max_value, 1), 0.018,
                                       transform=ax.transAxes, facecolor=MODEL_COLORS[model], edgecolor="none"))
    save(fig, "llm_attractive_02_model_scorecards.png")


def fig03_prompt_trajectory():
    fig, ax = plt.subplots(figsize=(10.5, 5.8), dpi=220, facecolor=BG)
    style_card(ax)
    x = np.arange(len(STRATS))
    label_offsets = {
        "llama-3.2-3b": 0.000,
        "deepseek-7b": -0.006,
        "gemma-3-4b": -0.014,
        "qwen2.5-1.5b": 0.000,
        "nemotron-mini-4b": 0.000,
    }
    for model in MODELS:
        values = [best_strategy_score(model, strategy) for strategy in STRATS]
        ax.plot(x, values, color=MODEL_COLORS[model], marker="o", linewidth=2.4, markersize=6, label=DISPLAY[model])
        ax.text(x[-1] + 0.07, values[-1] + label_offsets[model], DISPLAY[model], va="center",
                fontsize=8.5, color=MODEL_COLORS[model])
    ax.set_xticks(x)
    ax.set_xticklabels(["Zero-shot", "Few-shot", "Chain-of-thought"])
    ax.set_xlim(-0.1, 2.95)
    ax.set_ylim(0.45, 1.05)
    ax.set_ylabel("normalized strategy score", color=MUTED)
    ax.set_title("Prompt Strategy Trajectory Across LLMs", fontsize=15, fontweight="bold", color=INK, pad=12)
    save(fig, "llm_attractive_03_prompt_trajectory.png")


def fig03b_prompt_strategy_bar_chart():
    fig, ax = plt.subplots(figsize=(11.5, 6.2), dpi=220, facecolor="white")
    style_card(ax)
    x = np.arange(len(MODELS))
    width = 0.24
    for index, strategy in enumerate(STRATS):
        values = [best_strategy_score(model, strategy) for model in MODELS]
        bars = ax.bar(x + (index - 1) * width, values, width, label=strategy, color=STRAT_COLORS[strategy])
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.018, f"{value:.2f}",
                    ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([DISPLAY[model] for model in MODELS], rotation=18, ha="right")
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("normalized strategy score", color=MUTED)
    ax.set_title("Prompt Strategy Score by LLM", fontsize=16, fontweight="bold", color=INK, pad=14)
    ax.legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3)
    fig.savefig(OUT / "llm_attractive_03b_prompt_strategy_bar_chart.png",
                dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig04_metric_rank_heatmap():
    metric_values = np.array([[metric_mean(model, metric_index) for metric_index in range(len(METRICS))] for model in MODELS])
    normalized = np.zeros_like(metric_values)
    for col in range(metric_values.shape[1]):
        normalized[:, col] = metric_values[:, col] / metric_values[:, col].max()

    fig, ax = plt.subplots(figsize=(9.6, 5.5), dpi=220, facecolor=BG)
    image = ax.imshow(normalized, cmap="YlGnBu", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(METRICS)))
    ax.set_xticklabels(METRICS)
    ax.set_yticks(np.arange(len(MODELS)))
    ax.set_yticklabels([DISPLAY[m] for m in MODELS])
    for i in range(len(MODELS)):
        for j in range(len(METRICS)):
            color = "white" if normalized[i, j] > 0.68 else INK
            ax.text(j, i, f"{metric_values[i, j]:.2f}", ha="center", va="center", fontsize=9, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title("Average LLM Metric Heatmap", fontsize=15, fontweight="bold", color=INK, pad=12)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.025)
    colorbar.set_label("metric-normalized score", fontsize=9, color=MUTED)
    save(fig, "llm_attractive_04_metric_heatmap.png")


def fig05_deployment_quadrant():
    fig, ax = plt.subplots(figsize=(10, 6), dpi=220, facecolor=BG)
    style_card(ax)
    speeds = np.array([SPEED[m] for m in MODELS])
    qualities = np.array([quality_score(m) for m in MODELS])
    speed_mid = float(np.median(speeds))
    quality_mid = float(np.median(qualities))
    ax.axvspan(speed_mid, max(speeds) + 4, ymin=quality_mid, ymax=1, color="#E8F4EE", alpha=0.55)
    ax.axhline(quality_mid, color="#AAB4C2", linestyle="--", linewidth=1.1)
    ax.axvline(speed_mid, color="#AAB4C2", linestyle="--", linewidth=1.1)
    label_offsets = {
        "llama-3.2-3b": (-1.05, -0.006),
        "deepseek-7b": (0.35, 0.000),
        "gemma-3-4b": (0.35, 0.000),
        "qwen2.5-1.5b": (0.35, 0.000),
        "nemotron-mini-4b": (0.35, 0.000),
    }
    for model in MODELS:
        ax.scatter(SPEED[model], quality_score(model), s=230 + MEMORY_GB[model] * 95,
                   color=MODEL_COLORS[model], edgecolor="white", linewidth=1.6, alpha=0.92)
        dx, dy = label_offsets[model]
        ax.text(SPEED[model] + dx, quality_score(model) + dy, DISPLAY[model], va="center", fontsize=9, color=INK)
    ax.text(0.98, 0.87, "Preferred zone:\nhigh quality + faster inference", transform=ax.transAxes,
            ha="right", va="top", fontsize=10, color="#2F6B4F", fontweight="bold")
    ax.set_xlim(0, max(speeds) + 5)
    ax.set_ylim(0.55, 1.04)
    ax.set_xlabel("generation speed (tokens/sec)", color=MUTED)
    ax.set_ylabel("normalized quality score", color=MUTED)
    ax.set_title("Deployment Readiness Quadrant", fontsize=15, fontweight="bold", color=INK, pad=12)
    save(fig, "llm_attractive_05_deployment_quadrant.png")


def write_readme():
    (OUT / "README.md").write_text(
        "# Attractive LLM Evaluation Diagrams\n\n"
        "Presentation-ready variants of the LLM evaluation figures. The diagrams use the same five-model set: "
        "Llama, DeepSeek, Gemma, Qwen, and Nemotron.\n\n"
        "- `llm_attractive_01_evaluation_dashboard.png`\n"
        "- `llm_attractive_02_model_scorecards.png`\n"
        "- `llm_attractive_03_prompt_trajectory.png`\n"
        "- `llm_attractive_03b_prompt_strategy_bar_chart.png`\n"
        "- `llm_attractive_04_metric_heatmap.png`\n"
        "- `llm_attractive_05_deployment_quadrant.png`\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    fig01_executive_dashboard()
    fig02_model_scorecards()
    fig03_prompt_trajectory()
    fig03b_prompt_strategy_bar_chart()
    fig04_metric_rank_heatmap()
    fig05_deployment_quadrant()
    write_readme()
    print(f"saved attractive diagrams to {OUT}")
