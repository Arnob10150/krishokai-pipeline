from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai import ParallelDialectMemory, lexical_overlap, load_dialect_pairs, resolve_hf_snapshot


RAW_XLSX = ROOT / "data" / "raw" / "Datasets" / "Local Language Dataset.xlsx"
OUT_DIR = ROOT / "upgraded_results"
HF_CACHE_ROOT = ROOT / "models" / "hf_cache"

SEED = 42
SAMPLES_PER_DIALECT = 60


def resolve_embedder_path() -> Path:
    return resolve_hf_snapshot(
        cache_root=HF_CACHE_ROOT,
        repo_dir_name="models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2",
    )


def build_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_parts = []
    train_parts = []
    for dialect, group in df.groupby("dialect", sort=False):
        group = group.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        test_size = min(SAMPLES_PER_DIALECT, max(20, int(round(0.2 * len(group)))))
        test_parts.append(group.iloc[:test_size])
        train_parts.append(group.iloc[test_size:])
    return (
        pd.concat(train_parts, ignore_index=True).reset_index(drop=True),
        pd.concat(test_parts, ignore_index=True).reset_index(drop=True),
    )


def phrase_only_convert(text: str, dialect: str, memory: ParallelDialectMemory) -> str:
    item = memory.standard_to_dialect.get(str(dialect))
    if item is None:
        return str(text)
    from src.krishokai.dialect_memory import _apply_phrase_map

    converted = _apply_phrase_map(str(text), item.phrase_map)
    return converted if converted.strip() else str(text)


def score_condition(preds: list[str], refs: list[str], srcs: list[str]) -> tuple[float, float, float, float]:
    bleu = BLEU(effective_order=True).corpus_score(preds, [refs]).score
    chrf2 = CHRF(word_order=2).corpus_score(preds, [refs]).score
    exact = float(np.mean([p.strip() == r.strip() for p, r in zip(preds, refs)]))
    copy = float(np.mean([lexical_overlap(s, p) for s, p in zip(srcs, preds)]))
    return float(bleu), float(chrf2), exact, copy


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dialect_pairs(RAW_XLSX)
    train_df, test_df = build_split(df)

    embedder = SentenceTransformer(str(resolve_embedder_path()))
    memory = ParallelDialectMemory.from_parallel_df(train_df, embedder)

    full_preds = [
        memory.convert_to_dialect(text=str(row["standard"]), dialect=str(row["dialect"]))
        for _, row in test_df.iterrows()
    ]
    no_rag_preds = [
        phrase_only_convert(text=str(row["standard"]), dialect=str(row["dialect"]), memory=memory)
        for _, row in test_df.iterrows()
    ]
    no_dialect_preds = [str(value) for value in test_df["standard"].tolist()]

    refs = test_df["target"].astype(str).tolist()
    srcs = test_df["standard"].astype(str).tolist()

    summary_rows: list[dict[str, float | int | str]] = []
    conditions = [
        ("full_pipeline", full_preds),
        ("no_rag", no_rag_preds),
        ("no_dialect_conversion", no_dialect_preds),
    ]
    for name, preds in conditions:
        bleu, chrf2, exact, copy = score_condition(preds, refs, srcs)
        summary_rows.append(
            {
                "condition": name,
                "bleu": bleu,
                "chrf2": chrf2,
                "exact_match": exact,
                "copy_overlap_from_source": copy,
                "n_samples": len(refs),
            }
        )

    detail_rows: list[dict[str, float | int | str]] = []
    for dialect, group in test_df.groupby("dialect", sort=False):
        idx = group.index.to_list()
        refs_d = [refs[i] for i in idx]
        srcs_d = [srcs[i] for i in idx]
        for name, preds in conditions:
            preds_d = [preds[i] for i in idx]
            bleu, chrf2, exact, copy = score_condition(preds_d, refs_d, srcs_d)
            detail_rows.append(
                {
                    "dialect": dialect,
                    "condition": name,
                    "bleu": bleu,
                    "chrf2": chrf2,
                    "exact_match": exact,
                    "copy_overlap_from_source": copy,
                    "n_samples": len(idx),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    detailed_df = pd.DataFrame(detail_rows)

    summary_path = OUT_DIR / "pipeline_ablation_summary_upgraded.csv"
    detailed_path = OUT_DIR / "pipeline_ablation_per_dialect_upgraded.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    detailed_df.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"  {summary_path}")
    print(f"  {detailed_path}")
    print("\nSummary:")
    print(summary_df.to_string(index=False))


if __name__ == "__main__":
    main()
