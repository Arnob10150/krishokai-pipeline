from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai import CorpusDoc, GraphAwareHybridRetriever, normalize_rows


DATA_PATH = ROOT / "data" / "preprocessed" / "krishibot_preprocessed.csv"
EMB_PATH = ROOT / "data" / "preprocessed" / "knowledge_embeddings.npy"
OUT_DIR = ROOT / "upgraded_results"
HF_CACHE_ROOT = ROOT / "models" / "hf_cache"

QUERY_COUNT = 100
SEED = 42
TOP_K = 5
PERMUTATION_ITERS = 2000


def f1_score(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def resolve_model_path() -> Path:
    root = HF_CACHE_ROOT / "models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2"
    ref = (root / "refs" / "main").read_text(encoding="utf-8").strip()
    snap = root / "snapshots" / ref
    if not snap.exists():
        raise FileNotFoundError(f"SentenceTransformer snapshot not found: {snap}")
    return snap


def build_split(df: pd.DataFrame, n_test: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    test_parts = []
    train_parts = []
    for _, group in df.groupby(["Category", "Crop"], sort=False):
        group = group.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        test_size = max(1, int(round(len(group) * 0.2)))
        test_parts.append(group.iloc[:test_size])
        train_parts.append(group.iloc[test_size:])

    test_df = pd.concat(test_parts, ignore_index=True)
    train_df = pd.concat(train_parts, ignore_index=True)

    if len(test_df) > n_test:
        test_df = test_df.sample(n=n_test, random_state=seed).reset_index(drop=True)
    elif len(test_df) < n_test:
        extra = train_df.sample(n=min(n_test - len(test_df), len(train_df)), random_state=seed + 1)
        test_df = (
            pd.concat([test_df, extra], ignore_index=True)
            .drop_duplicates(subset=["source_index"])
            .reset_index(drop=True)
        )

    test_ids = set(test_df["source_index"].tolist())
    train_df = train_df[~train_df["source_index"].isin(test_ids)].reset_index(drop=True)
    return train_df, test_df


class SimpleRetriever:
    def __init__(self, embeddings: np.ndarray):
        self.embeddings = embeddings
        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)

    def topk(self, query_embedding: np.ndarray, k: int, search_k: int = 32) -> list[int]:
        search_k = min(search_k, len(self.embeddings))
        _, idx = self.index.search(query_embedding.reshape(1, -1).astype("float32"), search_k)
        return [int(i) for i in idx[0][:k]]


def context_precision(ids: list[int], doc_embeddings: np.ndarray, reference_embedding: np.ndarray, threshold: float = 0.45) -> float:
    if not ids:
        return 0.0
    sims = np.dot(doc_embeddings[ids], reference_embedding)
    return float(np.mean(sims > threshold))


def context_recall(ids: list[int], doc_embeddings: np.ndarray, reference_sentence_embeddings: np.ndarray, threshold: float = 0.40) -> float:
    if not ids or reference_sentence_embeddings.size == 0:
        return 0.0
    sims = np.dot(reference_sentence_embeddings, doc_embeddings[ids].T)
    return float(np.mean(sims.max(axis=1) > threshold))


def split_sentences(text: str) -> list[str]:
    return [segment.strip() for segment in re.split(r"[.?!।]", text) if len(segment.strip()) > 5]


def permutation_pvalue(a: np.ndarray, b: np.ndarray, n_iter: int = 2000, seed: int = 42) -> float:
    rng = np.random.default_rng(seed)
    diff = a - b
    observed = float(np.mean(diff))
    count = 0
    for _ in range(n_iter):
        signs = rng.choice(np.array([-1.0, 1.0]), size=len(diff))
        value = float(np.mean(diff * signs))
        if abs(value) >= abs(observed):
            count += 1
    return (count + 1) / (n_iter + 1)


def classify_complexity(query: str) -> str:
    lowered = query.lower()
    word_count = len(query.split())
    conjunction = any(token in lowered for token in ["and", "also", "এবং", "ও", "আর", "তাছাড়া"])
    comparison = any(token in lowered for token in ["compare", "vs", "better", "best", "তুলনা", "কোনটা"])
    if word_count <= 8 and not conjunction and not comparison:
        return "simple"
    if comparison or (conjunction and word_count > 14) or query.count("?") > 1:
        return "complex"
    return "moderate"


def make_doc(row: pd.Series, doc_id: int) -> CorpusDoc:
    category = str(row["Category"]).strip()
    crop = str(row["Crop"]).strip()
    question = str(row["Question"]).strip()
    answer = str(row["Answer"]).strip()
    text = f"[{category} - {crop}] Q: {question} A: {answer}"
    return CorpusDoc(
        doc_id=doc_id,
        category=category,
        crop=crop,
        question=question,
        answer=answer,
        text=text,
    )


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).dropna(subset=["Category", "Crop", "Question", "Answer"]).reset_index()
    df = df.rename(columns={"index": "source_index"})
    train_df, test_df = build_split(df, QUERY_COUNT, SEED)

    model = SentenceTransformer(str(resolve_model_path()))
    all_doc_embeddings = normalize_rows(np.load(EMB_PATH))
    train_embeddings = all_doc_embeddings[train_df["source_index"].to_numpy()]

    train_docs = [make_doc(row, doc_id) for doc_id, (_, row) in enumerate(train_df.iterrows())]
    simple = SimpleRetriever(train_embeddings)
    graph = GraphAwareHybridRetriever(train_docs, train_embeddings)

    rows: list[dict[str, float | str]] = []
    for _, row in test_df.iterrows():
        query = str(row["Question"]).strip()
        reference = str(row["Answer"]).strip()
        category = str(row["Category"]).strip()
        crop = str(row["Crop"]).strip()

        query_embedding = normalize_rows(model.encode([query], convert_to_numpy=True))[0]
        reference_embedding = normalize_rows(model.encode([reference], convert_to_numpy=True))[0]
        reference_sentences = split_sentences(reference)
        if reference_sentences:
            reference_sentence_embeddings = normalize_rows(model.encode(reference_sentences, convert_to_numpy=True))
        else:
            reference_sentence_embeddings = np.zeros((0, train_embeddings.shape[1]), dtype=np.float32)

        ids_simple = simple.topk(query_embedding, TOP_K, search_k=32)
        ids_graph = graph.retrieve_ids(query, query_embedding, k=TOP_K, search_k=48)

        complexity = classify_complexity(query)
        if complexity == "simple":
            ids_adaptive = ids_graph
        elif complexity == "moderate":
            expanded = f"{query} {category} {crop} practical advice disease pest fertilizer"
            expanded_embedding = normalize_rows(model.encode([expanded], convert_to_numpy=True))[0]
            ids_adaptive = graph.retrieve_ids(expanded, expanded_embedding, k=TOP_K, search_k=64)
        else:
            expanded = f"{query} {category} {crop} step by step detailed diagnosis treatment prevention"
            expanded_embedding = normalize_rows(model.encode([expanded], convert_to_numpy=True))[0]
            initial = graph.retrieve_ids(query, query_embedding, k=TOP_K + 2, search_k=72)
            expanded_ids = graph.retrieve_ids(expanded, expanded_embedding, k=TOP_K + 2, search_k=72)
            merged = list(dict.fromkeys(initial + expanded_ids))
            ids_adaptive = merged[:TOP_K]

        for method, ids in [
            ("SimpleFAISS", ids_simple),
            ("GraphRAG", ids_graph),
            ("AdaptiveRAG", ids_adaptive),
        ]:
            precision = context_precision(ids, train_embeddings, reference_embedding)
            recall = context_recall(ids, train_embeddings, reference_sentence_embeddings)
            rows.append(
                {
                    "method": method,
                    "query": query,
                    "category": category,
                    "crop": crop,
                    "Context Precision": precision,
                    "Context Recall": recall,
                    "Context F1": f1_score(precision, recall),
                }
            )

    detailed = pd.DataFrame(rows)
    summary = (
        detailed.groupby("method")[["Context Precision", "Context Recall", "Context F1"]]
        .mean()
        .reset_index()
        .sort_values("Context F1", ascending=False)
        .reset_index(drop=True)
    )

    pivot = detailed.pivot_table(index="query", columns="method", values="Context F1", aggfunc="mean").dropna()
    comparisons: list[dict[str, float | bool | int | str]] = []
    methods = [method for method in ["SimpleFAISS", "GraphRAG", "AdaptiveRAG"] if method in pivot.columns]
    for i, method_a in enumerate(methods):
        for method_b in methods[i + 1 :]:
            scores_a = pivot[method_a].to_numpy(dtype=float)
            scores_b = pivot[method_b].to_numpy(dtype=float)
            p_value = permutation_pvalue(scores_a, scores_b, n_iter=PERMUTATION_ITERS, seed=SEED)
            comparisons.append(
                {
                    "method_a": method_a,
                    "method_b": method_b,
                    "mean_f1_a": float(np.mean(scores_a)),
                    "mean_f1_b": float(np.mean(scores_b)),
                    "delta_f1": float(np.mean(scores_a - scores_b)),
                    "p_value_permutation": p_value,
                    "significant_0.05": bool(p_value < 0.05),
                    "n_queries": int(len(scores_a)),
                }
            )
    significance = pd.DataFrame(comparisons)

    detailed_path = OUT_DIR / "rag_100_detailed_results_upgraded.csv"
    summary_path = OUT_DIR / "rag_100_method_metrics_upgraded.csv"
    significance_path = OUT_DIR / "rag_100_significance_tests_upgraded.csv"
    detailed.to_csv(detailed_path, index=False, encoding="utf-8-sig")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    significance.to_csv(significance_path, index=False, encoding="utf-8-sig")

    print("Saved:")
    print(f"  {detailed_path}")
    print(f"  {summary_path}")
    print(f"  {significance_path}")
    print("\nSummary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
