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

from src.krishokai import ParallelDialectMemory, clean_bn, lexical_overlap, load_dialect_pairs, resolve_hf_snapshot


RAW_XLSX = ROOT / "data" / "raw" / "Datasets" / "Local Language Dataset.xlsx"
OUT_DIR = ROOT / "upgraded_results"
HF_CACHE_ROOT = ROOT / "models" / "hf_cache"

LOW_DIALECTS = {clean_bn(name) for name in {"রংপুর", "রাখাইন", "ময়মনসিংহ", "ময়মনসিংহ"}}
SEED = 42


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
        test_size = max(20, int(round(0.2 * len(group))))
        test_parts.append(group.iloc[:test_size])
        train_parts.append(group.iloc[test_size:])
    return (
        pd.concat(train_parts, ignore_index=True).reset_index(drop=True),
        pd.concat(test_parts, ignore_index=True).reset_index(drop=True),
    )


def exact_exemplar_convert(text: str, dialect: str, memory: ParallelDialectMemory) -> tuple[str, float]:
    item = memory.standard_to_dialect.get(str(dialect))
    if item is None:
        return str(text), 0.0
    query_emb = memory.model.encode([str(text)], convert_to_numpy=True, show_progress_bar=False)
    query_emb = query_emb / np.linalg.norm(query_emb, axis=1, keepdims=True)
    sims = item.source_embeddings @ query_emb[0]
    best_idx = int(np.argmax(sims))
    return str(item.target_texts[best_idx]), float(sims[best_idx])


def score_rows(df: pd.DataFrame, pred_column: str, prefix: str) -> list[dict[str, float | int | str]]:
    bleu = BLEU(effective_order=True)
    chrf = CHRF(word_order=2)
    rows: list[dict[str, float | int | str]] = []

    for dialect, group in df.groupby("dialect", sort=False):
        refs = group["target"].astype(str).tolist()
        preds = group[pred_column].astype(str).tolist()
        srcs = group["standard"].astype(str).tolist()
        rows.append(
            {
                "dialect": dialect,
                f"{prefix}_bleu": float(bleu.corpus_score(preds, [refs]).score),
                f"{prefix}_chrf2": float(chrf.corpus_score(preds, [refs]).score),
                f"{prefix}_copy_overlap": float(np.mean([lexical_overlap(s, p) for s, p in zip(srcs, preds)])),
                "n_samples": int(len(group)),
            }
        )
    return rows


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dialect_pairs(RAW_XLSX)
    train_df, test_df = build_split(df)

    embedder = SentenceTransformer(str(resolve_embedder_path()))
    memory = ParallelDialectMemory.from_parallel_df(train_df, embedder)

    baseline_preds: list[str] = []
    baseline_sims: list[float] = []
    mitigated_preds: list[str] = []
    low_quality_flags: list[int] = []

    for _, row in test_df.iterrows():
        source = str(row["standard"])
        dialect = str(row["dialect"])

        baseline_pred, similarity = exact_exemplar_convert(source, dialect, memory)
        baseline_preds.append(baseline_pred)
        baseline_sims.append(similarity)

        copy_overlap = lexical_overlap(source, baseline_pred)
        low_quality = int((similarity < 0.78) or (copy_overlap > 0.88))
        low_quality_flags.append(low_quality)

        if clean_bn(dialect) in LOW_DIALECTS and low_quality:
            mitigated_preds.append(memory.convert_to_dialect(source, dialect))
        else:
            mitigated_preds.append(baseline_pred)

    test_df = test_df.copy()
    test_df["baseline_pred"] = baseline_preds
    test_df["baseline_similarity"] = baseline_sims
    test_df["mitigated_pred"] = mitigated_preds
    test_df["low_quality_flag"] = low_quality_flags

    summary = pd.DataFrame(score_rows(test_df, "baseline_pred", "baseline")).merge(
        pd.DataFrame(score_rows(test_df, "mitigated_pred", "mitigated")),
        on=["dialect", "n_samples"],
    )
    summary["delta_bleu"] = summary["mitigated_bleu"] - summary["baseline_bleu"]
    summary["delta_chrf2"] = summary["mitigated_chrf2"] - summary["baseline_chrf2"]
    summary["delta_copy_overlap"] = summary["mitigated_copy_overlap"] - summary["baseline_copy_overlap"]
    summary["low_quality_rate"] = (
        test_df.groupby("dialect", sort=False)["low_quality_flag"].mean().reindex(summary["dialect"]).tolist()
    )
    summary = summary.sort_values("delta_chrf2", ascending=False).reset_index(drop=True)

    summary_path = OUT_DIR / "dialect_failure_mitigation_summary_upgraded.csv"
    detailed_path = OUT_DIR / "dialect_failure_mitigation_detailed_upgraded.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    test_df.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"  {summary_path}")
    print(f"  {detailed_path}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
