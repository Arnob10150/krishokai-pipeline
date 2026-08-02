from pathlib import Path
import csv
import shutil

from generate_llm_evaluation_diagrams import DATA, DISPLAY, MODELS, SPEED, STRATS
from generate_llm_evaluation_diagrams import (
    fig01_quality_distribution,
    fig02_heatmap,
    fig03_speed,
    fig04_radar,
    fig05_tradeoff,
)
from generate_attractive_llm_evaluation_diagrams import (
    fig01_executive_dashboard,
    fig02_model_scorecards,
    fig03_prompt_trajectory,
    fig03b_prompt_strategy_bar_chart,
    fig04_metric_rank_heatmap,
    fig05_deployment_quadrant,
)


ROOT = Path(__file__).resolve().parents[2]
SOURCE_STANDARD = ROOT / "release" / "latex_project" / "figures" / "llm_evaluation_diagrams"
SOURCE_ATTRACTIVE = SOURCE_STANDARD / "attractive"
PACKAGE = ROOT / "release" / "latex_project" / "figures" / "llm_full_five_model_evaluation"


def copy_figures():
    PACKAGE.mkdir(parents=True, exist_ok=True)
    for source in SOURCE_STANDARD.glob("llm_eval_*.png"):
        shutil.copy2(source, PACKAGE / source.name)
    attractive_out = PACKAGE / "attractive"
    attractive_out.mkdir(exist_ok=True)
    for source in SOURCE_ATTRACTIVE.glob("llm_attractive_*.png"):
        shutil.copy2(source, attractive_out / source.name)


def write_csv():
    with open(PACKAGE / "llm_five_model_strategy_results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "strategy", "bertscore", "bleu", "completeness", "correctness", "conciseness"])
        for model in MODELS:
            for strategy in STRATS:
                writer.writerow([model, strategy, *DATA[(model, strategy)]])

    with open(PACKAGE / "llm_five_model_generation_speed.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "tokens_per_second"])
        for model, speed in sorted(SPEED.items(), key=lambda item: item[1], reverse=True):
            writer.writerow([model, speed])


def table_row(model, strategy, values):
    cells = []
    for value in values:
        text = f"{value:.2f}"
        if value in (0.65, 2.32, 5.00):
            text = f"\\textbf{{{text}}}"
        cells.append(text)
    return f"{'':35s} & {strategy:<16s} & {' & '.join(cells)} \\\\"


def write_latex_table():
    lines = [
        "\\begin{table}[H]",
        "\\centering",
        "\\small",
        "\\caption{LLM $\\times$ Prompting Strategy Benchmark Results for the five-model evaluation set. Completeness, Correctness, and Conciseness are scored from 0 to 5; BERTScore and BLEU are raw metric values.}",
        "\\label{tab:llm_strategy_results_five_model}",
        "\\begin{tabularx}{\\textwidth}{l l c c c c c}",
        "\\toprule",
        "\\textbf{Model} & \\textbf{Strategy} & \\textbf{BERTScore} & \\textbf{BLEU} & \\textbf{Completeness} & \\textbf{Correctness} & \\textbf{Conciseness} \\\\",
        "\\midrule",
    ]
    for model_index, model in enumerate(MODELS):
        for strategy_index, strategy in enumerate(STRATS):
            values = DATA[(model, strategy)]
            row = table_row(model, strategy, values)
            if strategy_index == 0:
                row = f"\\multirow{{3}}{{*}}{{{model}}}      " + row[35:]
            lines.append(row)
        if model_index < len(MODELS) - 1:
            lines.append("\\midrule")
    lines.extend(["\\bottomrule", "\\end{tabularx}", "\\end{table}", ""])
    (PACKAGE / "latex_table_five_model_llm_results.tex").write_text("\n".join(lines), encoding="utf-8")


def write_latex_snippet():
    snippet = r"""
\begin{figure}[htbp]
    \centering
    \includegraphics[width=1.0\textwidth]{figures/llm_full_five_model_evaluation/llm_eval_01_quality_scores.png}
    \caption{LLM quality score distribution across completeness, correctness, and conciseness for Llama, DeepSeek, Gemma, Qwen, and Nemotron.}
    \label{fig:llm_five_model_quality}
\end{figure}

Figure~\ref{fig:llm_five_model_quality} compares the mean qualitative response scores of the five evaluated LLMs across zero-shot, few-shot, and chain-of-thought prompting. Llama-3.2-3B remains the strongest overall qualitative performer, with perfect completeness, correctness, and conciseness scores across all prompting strategies. Nemotron-Mini-4B follows closely, particularly under few-shot and chain-of-thought prompting. Gemma-3-4B provides stable mid-to-high quality across all strategies, while Qwen2.5-1.5B improves substantially under chain-of-thought prompting.

\begin{figure}[htbp]
    \centering
    \includegraphics[width=1.0\textwidth]{figures/llm_full_five_model_evaluation/llm_eval_02_model_strategy_heatmap.png}
    \caption{Model by prompting strategy performance heatmap for the five-model LLM benchmark.}
    \label{fig:llm_five_model_heatmap}
\end{figure}

The heatmap in Figure~\ref{fig:llm_five_model_heatmap} summarizes BERTScore, BLEU, completeness, correctness, and conciseness across fifteen model-strategy conditions. Cell color is normalized per metric so that lexical metrics and qualitative metrics remain visually comparable while annotations preserve the raw measured values.

\input{figures/llm_full_five_model_evaluation/latex_table_five_model_llm_results.tex}

\begin{figure}[htbp]
    \centering
    \includegraphics[width=1.0\textwidth]{figures/llm_full_five_model_evaluation/llm_eval_03_generation_speed.png}
    \caption{LLM generation speed comparison for the five-model evaluation set.}
    \label{fig:llm_five_model_speed}
\end{figure}

Figure~\ref{fig:llm_five_model_speed} compares generation throughput in tokens per second. Llama-3.2-3B and Qwen2.5-1.5B provide the strongest throughput among the compact deployable models, while Gemma-3-4B provides a middle ground between quality and speed. DeepSeek-7B and Nemotron-Mini-4B are slower in this comparison, reflecting the deployment trade-off between model capacity and inference latency.
"""
    (PACKAGE / "latex_results_section_snippet.tex").write_text(snippet.strip() + "\n", encoding="utf-8")


def write_readme():
    readme = """# Full Five-Model LLM Evaluation Package

This folder is a separate drop-in package for the thesis LLM evaluation section.
It adds Gemma and Nemotron to the intended five-model set:
Llama, DeepSeek, Gemma, Qwen, and Nemotron.

## Standard Figures

- `llm_eval_01_quality_scores.png`
- `llm_eval_02_model_strategy_heatmap.png`
- `llm_eval_03_generation_speed.png`
- `llm_eval_04_normalized_radar.png`
- `llm_eval_05_quality_speed_tradeoff.png`

## Attractive Figures

The `attractive` subfolder contains presentation-style variants.

## Drop-In Files

- `llm_five_model_strategy_results.csv`
- `llm_five_model_generation_speed.csv`
- `latex_table_five_model_llm_results.tex`
- `latex_results_section_snippet.tex`

Use `latex_results_section_snippet.tex` to replace the old Figure 7 to Figure 9 LLM block in `Sections/results.tex`.
"""
    (PACKAGE / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    fig01_quality_distribution()
    fig02_heatmap()
    fig03_speed()
    fig04_radar()
    fig05_tradeoff()
    fig01_executive_dashboard()
    fig02_model_scorecards()
    fig03_prompt_trajectory()
    fig03b_prompt_strategy_bar_chart()
    fig04_metric_rank_heatmap()
    fig05_deployment_quadrant()
    copy_figures()
    write_csv()
    write_latex_table()
    write_latex_snippet()
    write_readme()
    print(f"full five-model package generated at {PACKAGE}")
