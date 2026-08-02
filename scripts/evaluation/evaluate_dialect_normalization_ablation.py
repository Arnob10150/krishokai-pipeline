"""
Ablation study for the dialect lexical normalization layer (src/krishokai/dialect_normalizer.py).

Two parts:
  1. Component-level: held-out real dialect/standard sentence pairs (never used to
     build the lookup table for this test) -- measures whether normalization moves a
     raw dialectal sentence's embedding closer to its true standard-Bengali reference.
  2. Pipeline-level: the SAME held-out pairs, run through the real deployed NLLB-200
     Bengali-to-English translator (identical src_lang/tgt_lang/beam-search settings as
     src/krishokai/pipeline.py's translate_batch) -- measures whether normalizing before
     translation produces an English query embedding closer to the English translation
     of the true standard-Bengali sentence, i.e. closer to where the FAISS retrieval
     index actually operates.

Both parts are held out from lookup-table construction, so this is a genuine
generalization estimate, not an internal-consistency check.
"""
from __future__ import annotations

import io
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
EVAL_DIR = Path(__file__).resolve().parent
for p in (str(SRC), str(EVAL_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from krishokai.dialect_normalizer import (  # noqa: E402
    MAX_STD_FREQ,
    MIN_PAIR_COUNT,
    BD_BOOST_MIN_COUNT,
    BD_BOOST_RATIO,
    _DATASETS_DIR,
    _align,
    _bangladial_ratios,
    _ner_blocklist,
)
import evaluate_rag_from_dataset as ragmod  # noqa: E402

OUT_DIR = ROOT / "outputs" / "evaluation_results"
SEED = 42
TEST_FRACTION = 0.2
RNG = np.random.default_rng(SEED)


# ============================================================================
# Part 1: component-level held-out sentence pairs
# ============================================================================

def _load_sentence_pairs() -> list[tuple[str, str, str]]:
    """(dialect_sentence, standard_sentence, source_dataset) at sentence granularity."""
    pairs: list[tuple[str, str, str]] = []

    zp = _DATASETS_DIR / "Vashantor.zip"
    if zp.exists():
        z = zipfile.ZipFile(str(zp))
        inner = next(n for n in z.namelist() if n.endswith("Vashantor_CSV_Format.zip"))
        z2 = zipfile.ZipFile(io.BytesIO(z.read(inner)))
        for name in z2.namelist():
            if not name.endswith(".csv"):
                continue
            with z2.open(name) as f:
                try:
                    df = pd.read_csv(f, encoding="utf-8")
                except Exception:
                    continue
            df.columns = df.columns.str.strip()
            exclude = ["chittagong", "barishal", "mymensingh", "noakhali", "sylhet", "banglish", "english"]
            std_col = next(
                (c for c in df.columns if "bangla_speech" in c.lower() and not any(x in c.lower() for x in exclude)),
                None,
            )
            if std_col is None:
                continue
            for dc in [
                c for c in df.columns
                if "bangla_speech" in c.lower() and c != std_col
                and "banglish" not in c.lower() and "english" not in c.lower()
            ]:
                for s, d in zip(df[std_col].dropna(), df[dc].dropna()):
                    pairs.append((str(d), str(s), "Vashantor"))

    zp2 = _DATASETS_DIR / "ONUBAD .zip"
    if zp2.exists():
        z = zipfile.ZipFile(str(zp2))
        z2 = zipfile.ZipFile(io.BytesIO(z.read(z.namelist()[0])))
        with z2.open("Sentence.xlsx") as f:
            df = pd.read_excel(f)
        std_col = "Standard Bangla Lanuguage"
        for dc in ["Chittagong Language", "Sylhet Language", "Barisal Language"]:
            if dc in df.columns:
                for s, d in zip(df[std_col].dropna(), df[dc].dropna()):
                    pairs.append((str(d), str(s), "ONUBAD"))

    zp3 = _DATASETS_DIR / "BanglaRegionalTextCorpus A Curated Dataset for Fou.zip"
    if zp3.exists():
        z = zipfile.ZipFile(str(zp3))
        target = next(n for n in z.namelist() if "BanglaRegionalTextCorpus-" in n)
        with z.open(target) as f:
            df = pd.read_excel(f)
        df = df[df["Region_Labels"].isin(["Rangpur", "Barisal"])]
        for s, d in zip(df["Standard_Bangla_Texts"].dropna(), df["Regional_Texts"].dropna()):
            pairs.append((str(d), str(s), "BanglaRegionalTextCorpus"))

    zp4 = _DATASETS_DIR / "BD-Dialect A Multiregional Bangla Language Dataset.zip"
    if zp4.exists():
        z = zipfile.ZipFile(str(zp4))
        inner = next(n for n in z.namelist() if n.endswith("BD-Dialect 02.zip"))
        z2 = zipfile.ZipFile(io.BytesIO(z.read(inner)))
        std_col = "Standard Bangla Languge"
        dialect_cols = ("Nowakhali Language", "Sylheti Language", "Chittagong Language", "Rajshahi Language", "Mymensingh Language")
        with z2.open("BD-Dialect 02/BD-Dialect_Clauses.csv") as f:
            df = pd.read_csv(f)
        for dc in dialect_cols:
            if dc in df.columns:
                for s, d in zip(df[std_col].dropna(), df[dc].dropna()):
                    pairs.append((str(d), str(s), "BD-Dialect"))

    return pairs


def _build_lookup_from_pairs(pairs: list[tuple[str, str, str]]) -> dict[str, str]:
    cands: dict[str, Counter] = defaultdict(Counter)
    std_freq: Counter = Counter()
    for dial_sent, std_sent, _src in pairs:
        c, s = _align([std_sent], [dial_sent])
        for w, ctr in c.items():
            cands[w].update(ctr)
        std_freq.update(s)

    bd = _bangladial_ratios()
    blocklist = _ner_blocklist()
    lookup: dict[str, str] = {}
    for dw, std_counter in cands.items():
        if dw in blocklist:
            continue
        if std_freq[dw] > MAX_STD_FREQ:
            continue
        best_std, best_count = std_counter.most_common(1)[0]
        if best_count < MIN_PAIR_COUNT:
            if bd.get(dw, 0.0) < BD_BOOST_RATIO or best_count < BD_BOOST_MIN_COUNT:
                continue
        if std_freq[best_std] < 2:
            continue
        lookup[dw] = best_std
    return lookup


def _apply_lookup(text: str, lookup: dict[str, str]) -> str:
    out = []
    for token in text.split():
        suffix = ""
        clean = token
        for p in ("।", "?", "!", ","):
            if clean.endswith(p):
                suffix = clean[-1] + suffix
                clean = clean[:-1]
        lower = clean.lower()
        if lower in lookup:
            repl = lookup[lower]
            if clean and clean[0].isupper():
                repl = repl.capitalize()
            out.append(repl + suffix)
        else:
            out.append(token)
    return " ".join(out)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


def run_component_ablation(embedder: SentenceTransformer) -> tuple[pd.DataFrame, dict, list[tuple[str, str, str]], dict[str, str]]:
    pairs = _load_sentence_pairs()
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(pairs))
    split = int(round(len(pairs) * (1 - TEST_FRACTION)))
    train_idx, test_idx = idx[:split], idx[split:]
    train_pairs = [pairs[i] for i in train_idx]
    test_pairs = [pairs[i] for i in test_idx]

    lookup = _build_lookup_from_pairs(train_pairs)
    print(f"[component] train pairs={len(train_pairs)} test pairs={len(test_pairs)} held-out lookup size={len(lookup)}")

    dial_sents = [p[0] for p in test_pairs]
    std_refs = [p[1] for p in test_pairs]
    sources = [p[2] for p in test_pairs]
    norm_sents = [_apply_lookup(s, lookup) for s in dial_sents]

    emb_dial = normalize_rows(embedder.encode(dial_sents, convert_to_numpy=True, show_progress_bar=True))
    emb_norm = normalize_rows(embedder.encode(norm_sents, convert_to_numpy=True, show_progress_bar=True))
    emb_ref = normalize_rows(embedder.encode(std_refs, convert_to_numpy=True, show_progress_bar=True))

    sim_raw = np.sum(emb_dial * emb_ref, axis=1)
    sim_norm = np.sum(emb_norm * emb_ref, axis=1)
    changed = np.array([d != n for d, n in zip(dial_sents, norm_sents)])

    detail = pd.DataFrame(
        {
            "source": sources,
            "dialect_sentence": dial_sents,
            "normalized_sentence": norm_sents,
            "standard_reference": std_refs,
            "changed_by_normalization": changed,
            "sim_raw_to_reference": sim_raw,
            "sim_normalized_to_reference": sim_norm,
            "delta": sim_norm - sim_raw,
        }
    )

    summary = {
        "n_test_pairs": len(test_pairs),
        "n_changed_by_normalization": int(changed.sum()),
        "pct_changed": float(changed.mean()),
        "mean_sim_raw_to_reference": float(sim_raw.mean()),
        "mean_sim_normalized_to_reference": float(sim_norm.mean()),
        "mean_delta": float((sim_norm - sim_raw).mean()),
        "mean_delta_on_changed_only": float((sim_norm[changed] - sim_raw[changed]).mean()) if changed.any() else 0.0,
        "pct_improved": float((sim_norm > sim_raw).mean()),
        "pct_degraded": float((sim_norm < sim_raw).mean()),
    }
    return detail, summary, test_pairs, lookup


# ============================================================================
# Part 2: pipeline-level -- real NLLB-200 translation on the SAME held-out pairs
# ============================================================================

PIPELINE_SAMPLE_SIZE = 90
NLLB_BATCH_SIZE = 8


def _load_translator():
    from krishokai.model_paths import resolve_hf_snapshot
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    nllb_path = resolve_hf_snapshot(cache_root=ROOT / "models" / "hf_cache", repo_dir_name="models--facebook--nllb-200-distilled-600M")
    tokenizer = AutoTokenizer.from_pretrained(str(nllb_path))
    model = AutoModelForSeq2SeqLM.from_pretrained(str(nllb_path)).eval()
    return tokenizer, model


def _translate_batch(texts: list[str], tokenizer, model, src_lang: str = "ben_Beng", tgt_lang: str = "eng_Latn", batch_size: int = NLLB_BATCH_SIZE) -> list[str]:
    import torch

    tokenizer.src_lang = src_lang
    forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)
    outputs: list[str] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(batch, return_tensors="pt", truncation=True, padding=True, max_length=256)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                forced_bos_token_id=forced_bos_token_id,
                num_beams=4,
                max_new_tokens=256,
                do_sample=False,
            )
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        print(f"  translated {min(start + batch_size, len(texts))}/{len(texts)}")
    return outputs


def run_pipeline_ablation(embedder: SentenceTransformer, component_test_pairs: list[tuple[str, str, str]], lookup: dict[str, str]) -> tuple[pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(component_test_pairs), size=min(PIPELINE_SAMPLE_SIZE, len(component_test_pairs)), replace=False)
    sample = [component_test_pairs[i] for i in idx]
    dial_sents = [p[0] for p in sample]
    std_refs = [p[1] for p in sample]
    sources = [p[2] for p in sample]
    norm_sents = [_apply_lookup(s, lookup) for s in dial_sents]

    print(f"[pipeline] translating {len(sample)} held-out sentences x 3 conditions via real NLLB-200 (this is CPU-bound and slow)...")
    tokenizer, model = _load_translator()
    print("  translating: dialect_raw")
    en_raw = _translate_batch(dial_sents, tokenizer, model)
    print("  translating: dialect_normalized")
    en_norm = _translate_batch(norm_sents, tokenizer, model)
    print("  translating: standard_reference")
    en_ref = _translate_batch(std_refs, tokenizer, model)

    emb_raw = normalize_rows(embedder.encode(en_raw, convert_to_numpy=True))
    emb_norm = normalize_rows(embedder.encode(en_norm, convert_to_numpy=True))
    emb_ref = normalize_rows(embedder.encode(en_ref, convert_to_numpy=True))

    sim_raw = np.sum(emb_raw * emb_ref, axis=1)
    sim_norm = np.sum(emb_norm * emb_ref, axis=1)
    changed = np.array([d != n for d, n in zip(dial_sents, norm_sents)])

    detail = pd.DataFrame(
        {
            "source": sources,
            "dialect_sentence_bn": dial_sents,
            "normalized_sentence_bn": norm_sents,
            "standard_reference_bn": std_refs,
            "changed_by_normalization": changed,
            "english_translation_of_raw": en_raw,
            "english_translation_of_normalized": en_norm,
            "english_translation_of_reference": en_ref,
            "sim_raw_translation_to_reference_translation": sim_raw,
            "sim_normalized_translation_to_reference_translation": sim_norm,
            "delta": sim_norm - sim_raw,
        }
    )
    summary = {
        "n_samples": len(sample),
        "n_changed_by_normalization": int(changed.sum()),
        "mean_sim_raw_translation_to_reference": float(sim_raw.mean()),
        "mean_sim_normalized_translation_to_reference": float(sim_norm.mean()),
        "mean_delta": float((sim_norm - sim_raw).mean()),
        "pct_improved": float((sim_norm > sim_raw).mean()),
        "pct_degraded": float((sim_norm < sim_raw).mean()),
    }
    return detail, summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    local_model_path = ragmod.resolve_local_model_path()
    embedder = SentenceTransformer(str(local_model_path))

    print("=== Part 1: component-level (held-out real dialect/standard pairs) ===")
    comp_detail, comp_summary, test_pairs, lookup = run_component_ablation(embedder)
    comp_detail.to_csv(OUT_DIR / "dialect_normalization_ablation_detail.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([comp_summary]).to_csv(OUT_DIR / "dialect_normalization_ablation_summary.csv", index=False)
    print(comp_summary)

    print("\n=== Part 2: pipeline-level (real NLLB-200 translation on held-out pairs) ===")
    pipe_detail, pipe_summary = run_pipeline_ablation(embedder, test_pairs, lookup)
    pipe_detail.to_csv(OUT_DIR / "dialect_normalization_pipeline_ablation_detail.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([pipe_summary]).to_csv(OUT_DIR / "dialect_normalization_pipeline_ablation_summary.csv", index=False)
    print(pipe_summary)

    print("\nSaved all outputs to", OUT_DIR)


if __name__ == "__main__":
    main()
