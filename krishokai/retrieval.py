from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


def _tokenize(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-zA-Z\u0980-\u09FF0-9]+", str(text).lower()) if token]


def _lexical_score(query_tokens: set[str], doc_tokens: set[str]) -> float:
    if not query_tokens:
        return 0.0
    return len(query_tokens & doc_tokens) / len(query_tokens)


def _mmr_select(
    candidate_ids: list[int],
    candidate_scores: dict[int, float],
    doc_embeddings: np.ndarray,
    k: int,
    diversity_lambda: float = 0.80,
) -> list[int]:
    selected: list[int] = []
    remaining = list(candidate_ids)

    while remaining and len(selected) < k:
        best_id = None
        best_score = float("-inf")
        for doc_id in remaining:
            score = candidate_scores[doc_id]
            if selected:
                diversity_penalty = max(float(np.dot(doc_embeddings[doc_id], doc_embeddings[s])) for s in selected)
            else:
                diversity_penalty = 0.0
            mmr_score = diversity_lambda * score - (1.0 - diversity_lambda) * diversity_penalty
            if mmr_score > best_score:
                best_score = mmr_score
                best_id = doc_id
        if best_id is None:
            break
        selected.append(best_id)
        remaining.remove(best_id)
    return selected


@dataclass(frozen=True)
class CorpusDoc:
    doc_id: int
    category: str
    crop: str
    question: str
    answer: str
    text: str


class GraphAwareHybridRetriever:
    """
    Hybrid retriever that combines semantic similarity, lexical overlap,
    and graph-style metadata boosts with MMR diversification.
    """

    def __init__(self, docs: list[CorpusDoc], doc_embeddings: np.ndarray):
        self.docs = docs
        self.doc_embeddings = doc_embeddings.astype("float32")
        self.doc_tokens: list[set[str]] = []
        self.crop_index: dict[str, set[int]] = defaultdict(set)
        self.category_index: dict[str, set[int]] = defaultdict(set)
        self.token_df: Counter[str] = Counter()

        for doc in docs:
            tokens = set(_tokenize(doc.text))
            self.doc_tokens.append(tokens)
            self.crop_index[doc.crop.lower()].add(doc.doc_id)
            self.category_index[doc.category.lower()].add(doc.doc_id)
            for token in tokens:
                self.token_df[token] += 1

    def retrieve_ids(self, query: str, query_embedding: np.ndarray, k: int = 5, search_k: int = 40) -> list[int]:
        search_k = min(search_k, len(self.docs))
        sims = self.doc_embeddings @ query_embedding
        ranked = np.argsort(-sims)[:search_k].tolist()

        query_tokens = set(_tokenize(query))
        query_lower = query.lower()
        scored: dict[int, float] = {}
        for doc_id in ranked:
            doc = self.docs[doc_id]
            lexical = _lexical_score(query_tokens, self.doc_tokens[doc_id])
            crop_bonus = 0.10 if doc.crop.lower() in query_lower else 0.0
            category_bonus = 0.07 if doc.category.lower() in query_lower else 0.0
            rarity_bonus = 0.0
            if query_tokens:
                shared = query_tokens & self.doc_tokens[doc_id]
                rarity_bonus = float(
                    sum(1.0 / max(self.token_df[token], 1) for token in shared) / max(len(query_tokens), 1)
                )
            scored[doc_id] = float(0.90 * sims[doc_id] + 0.05 * lexical + crop_bonus + category_bonus + 0.01 * rarity_bonus)

        reranked = sorted(ranked, key=lambda doc_id: scored[doc_id], reverse=True)
        return _mmr_select(reranked, scored, self.doc_embeddings, k=k)
