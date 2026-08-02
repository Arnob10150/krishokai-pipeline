from __future__ import annotations

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "evaluation_results"
SOURCE = OUT_DIR / "rag_100_detailed_results.csv"

RUBRIC = """# Qualitative Scoring Protocol (0-5)

## Dimensions
1. Completeness
- 0: Does not address query.
- 1: Barely addresses, critical gaps.
- 2: Partial answer, major missing details.
- 3: Mostly complete, minor gaps.
- 4: Complete and actionable.
- 5: Complete, actionable, and context-aware.

2. Correctness
- 0: Mostly incorrect/harmful.
- 1: Many factual errors.
- 2: Some errors that affect recommendation quality.
- 3: Generally correct with minor issues.
- 4: Correct and reliable.
- 5: Fully correct with precise agronomic detail.

3. Conciseness
- 0: Rambling or unusable.
- 1: Very verbose/irrelevant.
- 2: Noticeably verbose or too short.
- 3: Acceptable brevity.
- 4: Concise and clear.
- 5: Very concise, no loss of essential guidance.

## Annotation Procedure
- Minimum 2 human annotators, ideally 3.
- Blind model labels during scoring.
- Randomize sample order.
- Score each response independently.
- Resolve disagreements only after raw scoring is finalized.

## Reporting
- Report per-dimension mean and std.
- Report inter-annotator agreement (Cohen's kappa for 2 annotators; Fleiss' kappa for >2).
- Mark API failures as N/A, not zero.
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rubric_path = OUT_DIR / "qualitative_scoring_rubric.md"
    rubric_path.write_text(RUBRIC, encoding="utf-8")

    if SOURCE.exists():
        df = pd.read_csv(SOURCE)
        # keep one row per query/method for annotation template
        if "query" not in df.columns:
            if "retrieval_query" in df.columns:
                df = df.rename(columns={"retrieval_query": "query"})
            elif "Question" in df.columns:
                df = df.rename(columns={"Question": "query"})
            else:
                df["query"] = ""
        output_col = "retrieved_context" if "retrieved_context" in df.columns else None
        if output_col is None and "Context" in df.columns:
            output_col = "Context"
        if output_col is None:
            # Fallback to using query text when context/output column is absent.
            output_col = "query"
        if output_col == "query":
            sample = df[["method", "query"]].copy()
            sample["system_output"] = sample["query"]
        else:
            sample = df[["method", "query", output_col]].copy()
            sample = sample.rename(columns={output_col: "system_output"})
        sample = sample.drop_duplicates(subset=["method", "query"]).reset_index(drop=True)
    else:
        sample = pd.DataFrame(columns=["method", "query", "system_output"])

    sample["annotator_1_completeness"] = ""
    sample["annotator_1_correctness"] = ""
    sample["annotator_1_conciseness"] = ""
    sample["annotator_2_completeness"] = ""
    sample["annotator_2_correctness"] = ""
    sample["annotator_2_conciseness"] = ""
    sample["notes"] = ""

    sheet_path = OUT_DIR / "qualitative_annotation_sheet.csv"
    sample.to_csv(sheet_path, index=False)

    # Small analysis helper script for kappa + averages
    helper = OUT_DIR / "qualitative_scoring_analysis_template.txt"
    helper.write_text(
        "Run after annotation is complete:\n"
        "1) Load qualitative_annotation_sheet.csv\n"
        "2) Compute per-dimension means per model\n"
        "3) Compute Cohen kappa between annotator 1 and 2 for each dimension\n"
        "4) Exclude rows marked API failure (N/A) from quality ranking\n",
        encoding="utf-8",
    )

    print("Saved:")
    print(f"  {rubric_path}")
    print(f"  {sheet_path}")
    print(f"  {helper}")


if __name__ == "__main__":
    main()
