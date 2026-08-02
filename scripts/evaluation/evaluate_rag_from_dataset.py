from __future__ import annotations

import re
import time
from dataclasses import dataclass
from pathlib import Path

import faiss
import networkx as nx
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "preprocessed" / "krishibot_preprocessed.csv"
KNOWLEDGE_EMBEDDINGS_PATH = ROOT / "data" / "preprocessed" / "knowledge_embeddings.npy"
OUTPUT_DIR = ROOT / "outputs" / "evaluation_results"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
HF_CACHE_ROOT = ROOT / "models" / "hf_cache"
TEST_FRACTION = 0.20
RANDOM_SEED = 42
TOP_K = 5
SHOT_COUNT = 5
RELEVANCE_THRESHOLD = 0.60
MAX_RESULTS_BUFFER = 24
CONTEXT_PRECISION_THRESHOLD = 0.45
CONTEXT_RECALL_THRESHOLD = 0.40
FAITHFULNESS_THRESHOLD = 0.30


@dataclass(frozen=True)
class CorpusDoc:
    doc_id: int
    category: str
    crop: str
    question: str
    answer: str
    text: str


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


def compute_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def split_sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"[.\u0964!?]", text) if len(part.strip()) > 5]


def build_stratified_split(df: pd.DataFrame, test_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    strata = ["Category", "Crop"]
    test_parts = []
    train_parts = []
    for _, group in df.groupby(strata, sort=False):
        group = group.sample(frac=1.0, random_state=seed)
        test_size = max(1, int(round(len(group) * test_fraction)))
        test_parts.append(group.iloc[:test_size])
        train_parts.append(group.iloc[test_size:])
    test_df = pd.concat(test_parts).reset_index(drop=True)
    train_df = pd.concat(train_parts).reset_index(drop=True)
    return train_df, test_df


def resolve_local_model_path() -> Path:
    model_root = HF_CACHE_ROOT / "models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2"
    ref_name = (model_root / "refs" / "main").read_text(encoding="utf-8").strip()
    snapshot_path = model_root / "snapshots" / ref_name
    if not snapshot_path.exists():
        raise FileNotFoundError(f"Local sentence-transformer snapshot not found: {snapshot_path}")
    return snapshot_path


def top_similar_indices(query_embedding: np.ndarray, candidate_embeddings: np.ndarray, top_n: int) -> list[int]:
    if len(candidate_embeddings) == 0:
        return []
    sims = np.dot(candidate_embeddings, query_embedding)
    order = np.argsort(-sims)
    return order[: min(top_n, len(order))].tolist()


def build_five_shot_query(
    row: pd.Series,
    train_df: pd.DataFrame,
    train_question_embeddings: np.ndarray,
    query_embedding: np.ndarray,
    shot_count: int,
) -> tuple[str, str]:
    if shot_count <= 0:
        return str(row["Question"]).strip(), ""

    same_crop = train_df[(train_df["Category"] == row["Category"]) & (train_df["Crop"] == row["Crop"])]
    same_category = train_df[train_df["Category"] == row["Category"]]

    selected_frames: list[pd.DataFrame] = []
    selected_indices: list[int] = []

    for candidate_df in [same_crop, same_category, train_df]:
        if len(selected_indices) >= shot_count:
            break
        if candidate_df.empty:
            continue
        candidate_positions = candidate_df.index.to_numpy()
        candidate_embeddings = train_question_embeddings[candidate_positions]
        ranked_local = top_similar_indices(query_embedding, candidate_embeddings, shot_count * 3)
        for local_idx in ranked_local:
            global_idx = int(candidate_positions[local_idx])
            if global_idx not in selected_indices:
                selected_indices.append(global_idx)
            if len(selected_indices) >= shot_count:
                break

    support_rows = train_df.loc[selected_indices[:shot_count]]
    support_blocks = []
    for shot_no, (_, support) in enumerate(support_rows.iterrows(), start=1):
        support_blocks.append(
            "\n".join(
                [
                    f"Example {shot_no}",
                    f"Category: {str(support['Category']).strip()}",
                    f"Crop: {str(support['Crop']).strip()}",
                    f"Question: {str(support['Question']).strip()}",
                    f"Answer: {str(support['Answer']).strip()}",
                ]
            )
        )

    eval_query = "\n\n".join(
        support_blocks
        + [
            "Target question",
            f"Category: {str(row['Category']).strip()}",
            f"Crop: {str(row['Crop']).strip()}",
            f"Question: {str(row['Question']).strip()}",
        ]
    )
    support_trace = " | ".join(
        f"{str(support['Crop']).strip()}::{str(support['Question']).strip()}"
        for _, support in support_rows.iterrows()
    )
    return eval_query, support_trace


def context_precision_from_ids(doc_ids: list[int], doc_embeddings: np.ndarray, reference_embedding: np.ndarray) -> float:
    if not doc_ids:
        return 0.0
    sims = np.dot(doc_embeddings[doc_ids], reference_embedding)
    return float(np.mean(sims > CONTEXT_PRECISION_THRESHOLD))


def context_recall_from_ids(
    reference_sentence_embeddings: np.ndarray | None,
    doc_ids: list[int],
    doc_embeddings: np.ndarray,
) -> float:
    if reference_sentence_embeddings is None or len(reference_sentence_embeddings) == 0 or not doc_ids:
        return 0.0
    sims = np.dot(reference_sentence_embeddings, doc_embeddings[doc_ids].T)
    max_sims = sims.max(axis=1)
    return float(np.mean(max_sims > CONTEXT_RECALL_THRESHOLD))


def faithfulness_score(answer_text: str, context_text: str, embedder: SentenceTransformer) -> float:
    claims = split_sentences(answer_text)
    if not claims or not context_text.strip():
        return 0.0
    claim_embeddings = normalize_rows(embedder.encode(claims, convert_to_numpy=True))
    context_embedding = normalize_rows(embedder.encode([context_text[:2000]], convert_to_numpy=True))[0]
    sims = np.dot(claim_embeddings, context_embedding)
    return float(np.mean(sims > FAITHFULNESS_THRESHOLD))


def semantic_similarity(text_a: str, text_b: str, embedder: SentenceTransformer) -> float:
    if not text_a.strip() or not text_b.strip():
        return 0.0
    embeddings = normalize_rows(embedder.encode([text_a[:2000], text_b[:2000]], convert_to_numpy=True))
    return float(np.dot(embeddings[0], embeddings[1]))


def qa_score(query_text: str, answer_text: str, reference_text: str, embedder: SentenceTransformer) -> float:
    if not answer_text.strip():
        return 0.0
    answer_relevance = semantic_similarity(answer_text, query_text, embedder)
    answer_correctness = semantic_similarity(answer_text, reference_text, embedder)
    return float((answer_relevance + answer_correctness) / 2.0)


class GraphRAG:
    def __init__(self, docs: list[CorpusDoc], embedder: SentenceTransformer, doc_embeddings: np.ndarray):
        self.docs = docs
        self.embedder = embedder
        self.graph = nx.DiGraph()
        self.entity_index: dict[str, str] = {}
        self.doc_by_id = {doc.doc_id: doc for doc in docs}
        self._build_graph()
        self.doc_embeddings = doc_embeddings.astype("float32")
        self.index = faiss.IndexFlatIP(self.doc_embeddings.shape[1])
        self.index.add(self.doc_embeddings)

    def _build_graph(self) -> None:
        categories = sorted({doc.category for doc in self.docs})
        crops = sorted({doc.crop for doc in self.docs})

        for category in categories:
            cat_id = f"cat::{category.lower()}"
            self.graph.add_node(cat_id, type="category", name=category)
            self.entity_index[category.lower()] = cat_id

        crop_to_category: dict[str, str] = {}
        for crop in crops:
            crop_id = f"crop::{crop.lower()}"
            self.graph.add_node(crop_id, type="crop", name=crop)
            self.entity_index[crop.lower()] = crop_id
            crop_to_category[crop] = next(doc.category for doc in self.docs if doc.crop == crop)
            self.graph.add_edge(crop_id, f"cat::{crop_to_category[crop].lower()}", relation="belongs_to")

        for doc in self.docs:
            qa_id = f"qa::{doc.doc_id}"
            crop_id = f"crop::{doc.crop.lower()}"
            cat_id = f"cat::{doc.category.lower()}"
            self.graph.add_node(
                qa_id,
                type="qa",
                doc_id=doc.doc_id,
                question=doc.question,
                answer=doc.answer,
                crop=doc.crop,
                category=doc.category,
            )
            self.graph.add_edge(qa_id, crop_id, relation="about_crop")
            self.graph.add_edge(qa_id, cat_id, relation="in_category")

        for category in categories:
            cat_crops = sorted({doc.crop for doc in self.docs if doc.category == category})
            for i, crop_a in enumerate(cat_crops):
                for crop_b in cat_crops[i + 1 :]:
                    self.graph.add_edge(
                        f"crop::{crop_a.lower()}",
                        f"crop::{crop_b.lower()}",
                        relation="related_category",
                    )
                    self.graph.add_edge(
                        f"crop::{crop_b.lower()}",
                        f"crop::{crop_a.lower()}",
                        relation="related_category",
                    )

    def _extract_entities(self, query: str) -> list[str]:
        query_lower = query.lower()
        found: list[str] = []
        for entity_name, node_id in self.entity_index.items():
            if entity_name and entity_name in query_lower:
                found.append(node_id)
        return found

    def _graph_retrieve(self, entity_ids: list[str], max_hops: int = 2, max_qa: int = 3) -> list[int]:
        visited: set[str] = set()
        qa_results: list[int] = []

        for entity_id in entity_ids:
            if not self.graph.has_node(entity_id):
                continue
            frontier = {entity_id}
            for _ in range(max_hops):
                next_frontier: set[str] = set()
                for node in frontier:
                    if node in visited:
                        continue
                    visited.add(node)
                    node_data = self.graph.nodes[node]
                    if node_data.get("type") == "qa":
                        qa_results.append(int(node_data["doc_id"]))
                    for neighbor in self.graph.neighbors(node):
                        if neighbor not in visited:
                            next_frontier.add(neighbor)
                    for predecessor in self.graph.predecessors(node):
                        if predecessor not in visited:
                            next_frontier.add(predecessor)
                frontier = next_frontier
                if len(qa_results) >= max_qa:
                    break

        unique: list[int] = []
        seen: set[int] = set()
        for doc_id in qa_results:
            if doc_id not in seen:
                seen.add(doc_id)
                unique.append(doc_id)
        return unique[:max_qa]

    def retrieve_ids(self, query: str, query_embedding: np.ndarray, k: int = TOP_K) -> list[int]:
        results: list[int] = []

        entities = self._extract_entities(query)
        if entities:
            results.extend(self._graph_retrieve(entities, max_hops=2, max_qa=min(3, k)))

        search_k = min(len(self.docs), max(k + MAX_RESULTS_BUFFER, k))
        scores, indexes = self.index.search(query_embedding.reshape(1, -1).astype("float32"), search_k)
        del scores

        seen: set[int] = set()
        ordered: list[int] = []
        for doc_id in results:
            if doc_id not in seen:
                seen.add(doc_id)
                ordered.append(doc_id)
        for idx in indexes[0]:
            doc_id = int(idx)
            if doc_id not in seen:
                seen.add(doc_id)
                ordered.append(doc_id)
            if len(ordered) >= search_k:
                break
        return ordered[:k]


class SimpleFAISSRAG:
    def __init__(self, doc_embeddings: np.ndarray):
        self.doc_embeddings = doc_embeddings
        self.index = faiss.IndexFlatIP(doc_embeddings.shape[1])
        self.index.add(doc_embeddings)

    def retrieve_ids(self, query_embedding: np.ndarray, k: int = TOP_K) -> list[int]:
        search_k = min(len(self.doc_embeddings), max(k + MAX_RESULTS_BUFFER, k))
        _, indexes = self.index.search(query_embedding.reshape(1, -1).astype("float32"), search_k)
        return [int(idx) for idx in indexes[0][:k]]


class CorrectiveRAG:
    def __init__(self, base_rag: GraphRAG, doc_embeddings: np.ndarray):
        self.base_rag = base_rag
        self.doc_embeddings = doc_embeddings
        self.high_threshold = 0.60
        self.low_threshold = 0.35

    def grade_documents(self, query_embedding: np.ndarray, doc_ids: list[int]) -> tuple[list[tuple[str, int, float]], str]:
        if not doc_ids:
            return [], "incorrect"
        doc_matrix = self.doc_embeddings[doc_ids]
        sims = np.dot(doc_matrix, query_embedding)
        graded: list[tuple[str, int, float]] = []
        for doc_id, similarity in zip(doc_ids, sims):
            if similarity >= self.high_threshold:
                grade = "correct"
            elif similarity >= self.low_threshold:
                grade = "ambiguous"
            else:
                grade = "incorrect"
            graded.append((grade, doc_id, float(similarity)))
        correct_ratio = sum(1 for grade, _, _ in graded if grade == "correct") / len(graded)
        if correct_ratio >= 0.5:
            overall = "correct"
        elif correct_ratio > 0:
            overall = "ambiguous"
        else:
            overall = "incorrect"
        return graded, overall

    @staticmethod
    def knowledge_refinement(graded: list[tuple[str, int, float]]) -> list[int]:
        return [doc_id for grade, doc_id, _ in graded if grade in {"correct", "ambiguous"}]

    def retrieve_ids(self, query: str, query_embedding: np.ndarray, k: int = TOP_K) -> tuple[list[int], str]:
        raw_ids = self.base_rag.retrieve_ids(query, query_embedding, k=k + 2)
        graded, overall = self.grade_documents(query_embedding, raw_ids)

        if overall == "correct":
            return self.knowledge_refinement(graded)[:k], overall

        if overall == "ambiguous":
            refined_query = f"{query} agriculture Bangladesh crop farming disease pest fertilizer"
            refined_embedding = normalize_rows(
                self.base_rag.embedder.encode([refined_query], convert_to_numpy=True)
            )[0]
            extra_ids = self.base_rag.retrieve_ids(refined_query, refined_embedding, k=k)
            merged = list(dict.fromkeys(self.knowledge_refinement(graded) + extra_ids))
            return merged[:k], overall

        broader_ids = self.base_rag.retrieve_ids(query, query_embedding, k=k + 3)
        return broader_ids[:k], overall


class AgenticRAG:
    def __init__(self, crag: CorrectiveRAG, embedder: SentenceTransformer):
        self.crag = crag
        self.embedder = embedder
        self.max_iterations = 3

    @staticmethod
    def decompose_query(query: str) -> list[str]:
        parts = re.split(r"[,.;?]| and | also | এবং | ও | আর ", query)
        sub_queries = [part.strip() for part in parts if len(part.strip()) > 5]
        return sub_queries if len(sub_queries) > 1 else [query]

    def assess_confidence(self, query_embedding: np.ndarray, doc_ids: list[int]) -> float:
        if not doc_ids:
            return 0.0
        doc_matrix = self.crag.doc_embeddings[doc_ids]
        return float(np.max(np.dot(doc_matrix, query_embedding)))

    def retrieve_ids(self, query: str, k: int = TOP_K) -> tuple[list[int], list[dict[str, float | int | str]]]:
        sub_queries = self.decompose_query(query)
        all_doc_ids: list[int] = []
        agent_log: list[dict[str, float | int | str]] = []

        for iteration in range(self.max_iterations):
            for sub_query in sub_queries:
                sub_embedding = normalize_rows(self.embedder.encode([sub_query], convert_to_numpy=True))[0]
                context_ids, grade = self.crag.retrieve_ids(sub_query, sub_embedding, k=k)
                confidence = self.assess_confidence(sub_embedding, context_ids)
                agent_log.append(
                    {
                        "iteration": iteration + 1,
                        "query": sub_query[:50],
                        "grade": grade,
                        "confidence": round(confidence, 4),
                    }
                )
                if confidence > 0.40:
                    all_doc_ids.extend(context_ids)

            unique_ids = list(dict.fromkeys(all_doc_ids))
            query_embedding = normalize_rows(self.embedder.encode([query], convert_to_numpy=True))[0]
            overall_confidence = self.assess_confidence(query_embedding, unique_ids)
            if overall_confidence > 0.50 or iteration == self.max_iterations - 1:
                return unique_ids[:k], agent_log
            sub_queries = [f"{query} detailed specific practical advice"]

        return list(dict.fromkeys(all_doc_ids))[:k], agent_log


class AdaptiveRAG:
    def __init__(self, base_rag: GraphRAG, crag: CorrectiveRAG, agentic_rag: AgenticRAG):
        self.base_rag = base_rag
        self.crag = crag
        self.agentic = agentic_rag

    @staticmethod
    def classify_complexity(query: str) -> str:
        query_lower = query.lower()
        word_count = len(query.split())
        has_conjunction = any(token in query_lower for token in ["and", "also", "এবং", "ও", "আর", "তাছাড়া"])
        has_comparison = any(token in query_lower for token in ["compare", "vs", "better", "best", "তুলনা", "ভালো", "কোনটা"])
        has_multi_question = query.count("?") > 1
        if word_count <= 10 and not has_conjunction and not has_multi_question:
            return "simple"
        if has_comparison or has_multi_question or (has_conjunction and word_count > 15):
            return "complex"
        return "moderate"

    def retrieve_ids(self, query: str, query_embedding: np.ndarray, k: int = TOP_K) -> tuple[list[int], str, str]:
        complexity = self.classify_complexity(query)
        if complexity == "simple":
            return self.base_rag.retrieve_ids(query, query_embedding, k=k), complexity, "graphrag"
        if complexity == "moderate":
            doc_ids, grade = self.crag.retrieve_ids(query, query_embedding, k=k)
            return doc_ids, complexity, f"crag_{grade}"
        doc_ids, agent_log = self.agentic.retrieve_ids(query, k=k)
        return doc_ids, complexity, f"agentic_{len(agent_log)}_steps"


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


def evaluate_method(
    method_name: str,
    test_df: pd.DataFrame,
    few_shot_prompts: list[str],
    retrieval_queries: list[str],
    query_embeddings: np.ndarray,
    raw_query_embeddings: np.ndarray,
    reference_embeddings: np.ndarray,
    reference_sentence_embeddings: list[np.ndarray | None],
    doc_embeddings: np.ndarray,
    doc_texts: list[str],
    embedder: SentenceTransformer,
    retrieve_fn,
    top_k: int = TOP_K,
) -> tuple[pd.DataFrame, dict[str, float]]:
    rows: list[dict[str, float | int | str]] = []

    for idx, row in test_df.iterrows():
        base_query = str(row["Question"]).strip()
        retrieval_query = retrieval_queries[idx]
        few_shot_prompt = few_shot_prompts[idx]
        reference = str(row["Answer"]).strip()
        query_embedding = query_embeddings[idx]
        raw_query_embedding = raw_query_embeddings[idx]
        reference_embedding = reference_embeddings[idx]
        retrieved_ids = retrieve_fn(retrieval_query, query_embedding, top_k)
        retrieved_ids = retrieved_ids[:top_k]
        retrieved_docs = [doc_texts[doc_id] for doc_id in retrieved_ids]
        context_text = "\n".join(retrieved_docs)

        cp = context_precision_from_ids(retrieved_ids, doc_embeddings, reference_embedding)
        cr = context_recall_from_ids(reference_sentence_embeddings[idx], retrieved_ids, doc_embeddings)
        cf1 = compute_f1(cp, cr)
        faith = faithfulness_score(reference, context_text, embedder)
        sem_sim = semantic_similarity(context_text, reference, embedder)
        qa = qa_score(base_query, context_text, reference, embedder)

        rows.append(
            {
                "method": method_name,
                "category": str(row["Category"]).strip(),
                "crop": str(row["Crop"]).strip(),
                "query": base_query,
                "retrieval_query": retrieval_query,
                "few_shot_prompt": few_shot_prompt,
                "reference": reference,
                "shot_count": SHOT_COUNT,
                "support_examples": row.get("support_examples", ""),
                "Context Precision": cp,
                "Context Recall": cr,
                "Context F1": cf1,
                "Faithfulness": faith,
                "Semantic Similarity": sem_sim,
                "QA Score": qa,
                "retrieved_doc_ids": ",".join(str(doc_id) for doc_id in retrieved_ids),
                "retrieved_context": context_text,
            }
        )

    detailed_df = pd.DataFrame(rows)
    summary = {
        "Context Precision": float(detailed_df["Context Precision"].mean()),
        "Context Recall": float(detailed_df["Context Recall"].mean()),
        "Context F1": float(detailed_df["Context F1"].mean()),
        "Faithfulness": float(detailed_df["Faithfulness"].mean()),
        "Semantic Similarity": float(detailed_df["Semantic Similarity"].mean()),
        "QA Score": float(detailed_df["QA Score"].mean()),
    }
    return detailed_df, summary


def main() -> None:
    start = time.time()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH).dropna(subset=["Category", "Crop", "Question", "Answer"]).reset_index()
    df = df.rename(columns={"index": "source_index"})
    train_df, test_df = build_stratified_split(df, TEST_FRACTION, RANDOM_SEED)
    train_docs = [make_doc(row, doc_id) for doc_id, (_, row) in enumerate(train_df.iterrows())]
    knowledge_embeddings = normalize_rows(np.load(KNOWLEDGE_EMBEDDINGS_PATH))
    train_doc_embeddings = knowledge_embeddings[train_df["source_index"].to_numpy()]

    print(f"Loaded dataset: {len(df)} rows")
    print(f"Train rows: {len(train_df)}")
    print(f"Test rows: {len(test_df)}")

    local_model_path = resolve_local_model_path()
    embedder = SentenceTransformer(str(local_model_path))

    graph_rag = GraphRAG(train_docs, embedder, train_doc_embeddings)
    simple_rag = SimpleFAISSRAG(graph_rag.doc_embeddings)
    crag = CorrectiveRAG(graph_rag, graph_rag.doc_embeddings)
    agentic_rag = AgenticRAG(crag, embedder)
    adaptive_rag = AdaptiveRAG(graph_rag, crag, agentic_rag)

    train_queries = train_df["Question"].astype(str).tolist()
    test_queries = test_df["Question"].astype(str).tolist()
    test_answers = test_df["Answer"].astype(str).tolist()
    train_question_embeddings = normalize_rows(
        embedder.encode(train_queries, show_progress_bar=True, convert_to_numpy=True)
    )
    raw_query_embeddings = normalize_rows(
        embedder.encode(test_queries, show_progress_bar=True, convert_to_numpy=True)
    )
    reference_embeddings = normalize_rows(
        embedder.encode(test_answers, show_progress_bar=True, convert_to_numpy=True)
    )

    few_shot_prompts: list[str] = []
    support_examples: list[str] = []
    reference_sentence_embeddings: list[np.ndarray | None] = []
    for idx, row in test_df.iterrows():
        eval_prompt, support_trace = build_five_shot_query(
            row=row,
            train_df=train_df,
            train_question_embeddings=train_question_embeddings,
            query_embedding=raw_query_embeddings[idx],
            shot_count=SHOT_COUNT,
        )
        few_shot_prompts.append(eval_prompt)
        support_examples.append(support_trace)
        ref_sentences = split_sentences(str(row["Answer"]).strip())
        if ref_sentences:
            reference_sentence_embeddings.append(
                normalize_rows(embedder.encode(ref_sentences, convert_to_numpy=True))
            )
        else:
            reference_sentence_embeddings.append(None)
    test_df = test_df.copy()
    test_df["support_examples"] = support_examples
    retrieval_queries = test_queries
    query_embeddings = raw_query_embeddings
    doc_texts = [doc.text for doc in train_docs]

    all_detailed: list[pd.DataFrame] = []
    summary_rows: list[dict[str, float | str | int]] = []

    methods = [
        ("SimpleFAISS", lambda query, query_emb, k: simple_rag.retrieve_ids(query_emb, k=k)),
        ("GraphRAG", lambda query, query_emb, k: graph_rag.retrieve_ids(query, query_emb, k=k)),
        ("CRAG", lambda query, query_emb, k: crag.retrieve_ids(query, query_emb, k=k)[0]),
        ("AdaptiveRAG", lambda query, query_emb, k: adaptive_rag.retrieve_ids(query, query_emb, k=k)[0]),
    ]

    for method_name, retrieve_fn in methods:
        print(f"Evaluating {method_name}...")
        detailed_df, summary = evaluate_method(
            method_name=method_name,
            test_df=test_df,
            few_shot_prompts=few_shot_prompts,
            retrieval_queries=retrieval_queries,
            query_embeddings=query_embeddings,
            raw_query_embeddings=raw_query_embeddings,
            reference_embeddings=reference_embeddings,
            reference_sentence_embeddings=reference_sentence_embeddings,
            doc_embeddings=graph_rag.doc_embeddings,
            doc_texts=doc_texts,
            embedder=embedder,
            retrieve_fn=retrieve_fn,
            top_k=TOP_K,
        )
        all_detailed.append(detailed_df)
        summary_rows.append({"Method": method_name, **summary})

    detailed_results = pd.concat(all_detailed, ignore_index=True)
    summary_df = pd.DataFrame(summary_rows).sort_values(by="Context F1", ascending=False).reset_index(drop=True)

    suffix = f"_{SHOT_COUNT}shot" if SHOT_COUNT else ""
    detailed_path = OUTPUT_DIR / f"dataset_rag_detailed_results{suffix}.csv"
    summary_path = OUTPUT_DIR / f"dataset_rag_method_metrics{suffix}.csv"
    summary_txt_path = OUTPUT_DIR / f"dataset_rag_summary{suffix}.txt"

    detailed_results.to_csv(detailed_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    summary_lines = [
        "Dataset-driven RAG evaluation",
        f"Source dataset: {DATA_PATH}",
        f"Total rows: {len(df)}",
        f"Train rows: {len(train_df)}",
        f"Test rows: {len(test_df)}",
        f"Top-k: {TOP_K}",
        f"Shot count: {SHOT_COUNT}",
        f"Relevance threshold: {RELEVANCE_THRESHOLD}",
        "Retrieval query uses the original question; 5-shot support is preserved as prompting context, not injected into retrieval.",
        "",
        summary_df.to_string(index=False),
        "",
        f"Runtime seconds: {time.time() - start:.2f}",
    ]
    summary_txt_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("\nSaved:")
    print(f"  {summary_path}")
    print(f"  {detailed_path}")
    print(f"  {summary_txt_path}")
    print("\nSummary:")
    print(summary_df.to_string(index=False))
    print(f"\nCompleted in {time.time() - start:.2f} seconds")


if __name__ == "__main__":
    main()
