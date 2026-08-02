from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sacrebleu.metrics import BLEU, CHRF
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai import ParallelDialectMemory, lexical_overlap, load_dialect_pairs, normalize_rows, resolve_hf_snapshot


RAW_XLSX = ROOT / "data" / "raw" / "Datasets" / "Local Language Dataset.xlsx"
OUT_DIR = ROOT / "upgraded_results"
HF_CACHE = ROOT / "models" / "hf_cache"
SAMPLES_PER_DIALECT = 80
SEED = 42


def resolve_embedder_path() -> Path:
    return resolve_hf_snapshot(
        cache_root=HF_CACHE,
        repo_dir_name="models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2",
    )


def resolve_nllb_path() -> Path:
    return resolve_hf_snapshot(
        cache_root=HF_CACHE,
        repo_dir_name="models--facebook--nllb-200-distilled-600M",
    )


def translate_batch(
    model,
    tokenizer,
    texts: list[str],
    src_lang: str,
    tgt_lang: str,
    device: torch.device,
    batch_size: int = 8,
) -> list[str]:
    outputs: list[str] = []
    tokenizer.src_lang = src_lang
    forced_bos = tokenizer.convert_tokens_to_ids(tgt_lang)

    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(
            batch,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256,
        ).to(device)
        with torch.no_grad():
            generations = model.generate(
                **inputs,
                forced_bos_token_id=forced_bos,
                num_beams=4,
                max_new_tokens=256,
                do_sample=False,
            )
        outputs.extend(tokenizer.batch_decode(generations, skip_special_tokens=True))
    return outputs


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


def score_by_dialect(
    eval_df: pd.DataFrame,
    pred_column: str,
    prefix: str,
) -> list[dict[str, float | int | str]]:
    bleu = BLEU(effective_order=True)
    chrf = CHRF(word_order=2)
    rows: list[dict[str, float | int | str]] = []

    for dialect, group in eval_df.groupby("dialect", sort=False):
        refs = group["reference_en"].astype(str).tolist()
        hyps = group[pred_column].astype(str).tolist()
        exact = sum(int(h.strip().lower() == r.strip().lower()) for h, r in zip(hyps, refs)) / max(1, len(hyps))
        rows.append(
            {
                "dialect": dialect,
                f"{prefix}_bleu": float(bleu.corpus_score(hyps, [refs]).score),
                f"{prefix}_chrf2": float(chrf.corpus_score(hyps, [refs]).score),
                f"{prefix}_exact_match": float(exact),
                "n_samples": int(len(group)),
            }
        )
    return rows


def consistency_score(embedder: SentenceTransformer, backtranslated_bn: str, target_bn: str) -> float:
    embeddings = normalize_rows(
        embedder.encode([str(backtranslated_bn), str(target_bn)], convert_to_numpy=True, show_progress_bar=False)
    )
    semantic = float(np.dot(embeddings[0], embeddings[1]))
    overlap = lexical_overlap(str(backtranslated_bn), str(target_bn))
    return 0.8 * semantic + 0.2 * overlap


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    full_df = load_dialect_pairs(RAW_XLSX)
    train_df, eval_df = build_split(full_df)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(resolve_nllb_path()))
    nllb = AutoModelForSeq2SeqLM.from_pretrained(str(resolve_nllb_path())).to(device).eval()
    embedder = SentenceTransformer(str(resolve_embedder_path()))
    memory = ParallelDialectMemory.from_parallel_df(train_df, embedder)

    eval_df = eval_df.copy()
    eval_df["normalized_bn"] = [
        memory.normalize_to_standard(text=str(row["target"]), dialect=str(row["dialect"]))
        for _, row in eval_df.iterrows()
    ]

    eval_df["reference_en"] = translate_batch(
        nllb,
        tokenizer,
        eval_df["standard"].astype(str).tolist(),
        "ben_Beng",
        "eng_Latn",
        device,
    )
    eval_df["baseline_predicted_en"] = translate_batch(
        nllb,
        tokenizer,
        eval_df["target"].astype(str).tolist(),
        "ben_Beng",
        "eng_Latn",
        device,
    )
    eval_df["normalized_predicted_en"] = translate_batch(
        nllb,
        tokenizer,
        eval_df["normalized_bn"].astype(str).tolist(),
        "ben_Beng",
        "eng_Latn",
        device,
    )
    eval_df["baseline_backtranslated_bn"] = translate_batch(
        nllb,
        tokenizer,
        eval_df["baseline_predicted_en"].astype(str).tolist(),
        "eng_Latn",
        "ben_Beng",
        device,
    )
    eval_df["normalized_backtranslated_bn"] = translate_batch(
        nllb,
        tokenizer,
        eval_df["normalized_predicted_en"].astype(str).tolist(),
        "eng_Latn",
        "ben_Beng",
        device,
    )

    selected_predictions: list[str] = []
    selected_paths: list[str] = []
    for _, row in eval_df.iterrows():
        baseline_score = consistency_score(
            embedder,
            row["baseline_backtranslated_bn"],
            row["normalized_bn"],
        )
        normalized_score = consistency_score(
            embedder,
            row["normalized_backtranslated_bn"],
            row["normalized_bn"],
        )
        if normalized_score > baseline_score + 0.01:
            selected_predictions.append(str(row["normalized_predicted_en"]))
            selected_paths.append("normalized_bridge")
        else:
            selected_predictions.append(str(row["baseline_predicted_en"]))
            selected_paths.append("direct_dialect")
    eval_df["improved_predicted_en"] = selected_predictions
    eval_df["selected_path"] = selected_paths

    baseline_rows = score_by_dialect(eval_df, "baseline_predicted_en", "baseline")
    improved_rows = score_by_dialect(eval_df, "improved_predicted_en", "improved")

    summary = pd.DataFrame(baseline_rows).merge(pd.DataFrame(improved_rows), on=["dialect", "n_samples"])
    summary["delta_bleu"] = summary["improved_bleu"] - summary["baseline_bleu"]
    summary["delta_chrf2"] = summary["improved_chrf2"] - summary["baseline_chrf2"]
    summary["delta_exact_match"] = summary["improved_exact_match"] - summary["baseline_exact_match"]
    summary = summary.sort_values("delta_chrf2", ascending=False).reset_index(drop=True)

    summary_path = OUT_DIR / "nllb_dialect_to_english_quality_upgraded.csv"
    detailed_path = OUT_DIR / "nllb_dialect_to_english_detailed_upgraded.csv"
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    eval_df.to_csv(detailed_path, index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"  {summary_path}")
    print(f"  {detailed_path}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
