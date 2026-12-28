from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from .text import clean_bn, lexical_overlap, tokenize_bn


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype("float32")


def _choose_mapping(counter: Counter[str], min_count: int, min_confidence: float) -> str | None:
    if not counter:
        return None
    best_target, best_count = counter.most_common(1)[0]
    total = sum(counter.values())
    if best_count < min_count:
        return None
    if (best_count / max(total, 1)) < min_confidence:
        return None
    return best_target


def _build_phrase_map(
    pairs: list[tuple[str, str]],
    min_count: int = 2,
    min_confidence: float = 0.55,
) -> dict[str, str]:
    candidates: dict[str, Counter[str]] = defaultdict(Counter)

    for source_text, target_text in pairs:
        source_tokens = tokenize_bn(source_text)
        target_tokens = tokenize_bn(target_text)
        if not source_tokens or not target_tokens:
            continue

        matcher = SequenceMatcher(a=source_tokens, b=target_tokens, autojunk=False)
        for opcode, i1, i2, j1, j2 in matcher.get_opcodes():
            if opcode == "equal":
                continue
            source_span = source_tokens[i1:i2]
            target_span = target_tokens[j1:j2]
            if not source_span or not target_span:
                continue
            if len(source_span) > 4 or len(target_span) > 4:
                continue
            source_phrase = " ".join(source_span)
            target_phrase = " ".join(target_span)
            if source_phrase == target_phrase:
                continue
            candidates[source_phrase][target_phrase] += 1

    final_map: dict[str, str] = {}
    for source_phrase, counter in candidates.items():
        best = _choose_mapping(counter, min_count=min_count, min_confidence=min_confidence)
        if best:
            final_map[source_phrase] = best
    return final_map


def _apply_phrase_map(text: str, mapping: dict[str, str]) -> str:
    tokens = tokenize_bn(text)
    if not tokens or not mapping:
        return clean_bn(text)

    grouped: dict[int, dict[str, str]] = defaultdict(dict)
    for source_phrase, target_phrase in mapping.items():
        source_tokens = tokenize_bn(source_phrase)
        if source_tokens:
            grouped[len(source_tokens)][source_phrase] = target_phrase
    lengths = sorted(grouped.keys(), reverse=True)

    output: list[str] = []
    idx = 0
    while idx < len(tokens):
        matched = False
        for length in lengths:
            if idx + length > len(tokens):
                continue
            phrase = " ".join(tokens[idx : idx + length])
            target = grouped[length].get(phrase)
            if target is None:
                continue
            output.extend(tokenize_bn(target))
            idx += length
            matched = True
            break
        if not matched:
            output.append(tokens[idx])
            idx += 1
    return " ".join(output)


@dataclass
class DialectMemory:
    source_texts: list[str]
    target_texts: list[str]
    source_embeddings: np.ndarray
    phrase_map: dict[str, str]
    target_vocab: set[str]


class ParallelDialectMemory:
    """
    Retrieval-backed parallel memory for low-resource dialect adaptation.

    It supports both directions:
    - standard Bengali -> dialect
    - dialect -> standard Bengali

    The model first tries a high-similarity exemplar from the training set.
    When no strong exemplar exists, it falls back to phrase-level mappings
    induced from aligned training pairs.
    """

    def __init__(self, model: SentenceTransformer):
        self.model = model
        self.standard_to_dialect: dict[str, DialectMemory] = {}
        self.dialect_to_standard: dict[str, DialectMemory] = {}

    @classmethod
    def from_parallel_df(cls, train_df: pd.DataFrame, model: SentenceTransformer) -> "ParallelDialectMemory":
        memory = cls(model=model)

        for dialect, group in train_df.groupby("dialect", sort=False):
            dialect_name = clean_bn(str(dialect))
            standard_texts = [clean_bn(text) for text in group["standard"].astype(str).tolist()]
            dialect_texts = [clean_bn(text) for text in group["target"].astype(str).tolist()]
            if not standard_texts or not dialect_texts:
                continue

            std_embeddings = normalize_rows(
                model.encode(standard_texts, convert_to_numpy=True, show_progress_bar=False)
            )
            dia_embeddings = normalize_rows(
                model.encode(dialect_texts, convert_to_numpy=True, show_progress_bar=False)
            )

            std_to_dia_pairs = list(zip(standard_texts, dialect_texts))
            dia_to_std_pairs = list(zip(dialect_texts, standard_texts))

            memory.standard_to_dialect[dialect_name] = DialectMemory(
                source_texts=standard_texts,
                target_texts=dialect_texts,
                source_embeddings=std_embeddings,
                phrase_map=_build_phrase_map(std_to_dia_pairs),
                target_vocab={token for text in dialect_texts for token in tokenize_bn(text)},
            )
            memory.dialect_to_standard[dialect_name] = DialectMemory(
                source_texts=dialect_texts,
                target_texts=standard_texts,
                source_embeddings=dia_embeddings,
                phrase_map=_build_phrase_map(dia_to_std_pairs),
                target_vocab={token for text in standard_texts for token in tokenize_bn(text)},
            )

        return memory

    def _retrieve_best(self, text: str, memory: DialectMemory) -> tuple[str, float]:
        query_embedding = normalize_rows(
            self.model.encode([clean_bn(text)], convert_to_numpy=True, show_progress_bar=False)
        )[0]
        sims = memory.source_embeddings @ query_embedding
        best_idx = int(np.argmax(sims))
        return memory.target_texts[best_idx], float(sims[best_idx])

    def _target_vocab_ratio(self, text: str, memory: DialectMemory) -> float:
        tokens = tokenize_bn(text)
        if not tokens:
            return 0.0
        return sum(token in memory.target_vocab for token in tokens) / len(tokens)

    def _hybrid_transfer(
        self,
        text: str,
        memory: DialectMemory | None,
        exact_threshold: float,
        exemplar_threshold: float,
    ) -> str:
        cleaned = clean_bn(text)
        if not cleaned or memory is None:
            return cleaned

        exemplar_text, similarity = self._retrieve_best(cleaned, memory)
        transformed = _apply_phrase_map(cleaned, memory.phrase_map)

        if similarity >= exact_threshold:
            return exemplar_text

        transformed_copy = lexical_overlap(cleaned, transformed)
        exemplar_copy = lexical_overlap(cleaned, exemplar_text)
        transformed_vocab = self._target_vocab_ratio(transformed, memory)
        exemplar_vocab = self._target_vocab_ratio(exemplar_text, memory)

        transformed_changes = transformed_copy < 0.95 and transformed != cleaned
        if transformed_changes:
            if transformed_vocab > exemplar_vocab + 0.05:
                return transformed
            if transformed_copy < exemplar_copy and similarity < exemplar_threshold:
                return transformed

        if similarity >= exemplar_threshold:
            return exemplar_text

        return transformed if transformed_changes else exemplar_text

    def convert_to_dialect(self, text: str, dialect: str) -> str:
        cleaned = clean_bn(text)
        memory = self.standard_to_dialect.get(clean_bn(dialect))
        if not cleaned or memory is None:
            return cleaned

        exemplar_text, similarity = self._retrieve_best(cleaned, memory)
        transformed = _apply_phrase_map(cleaned, memory.phrase_map)
        transformed_changes = transformed != cleaned and lexical_overlap(cleaned, transformed) < 0.98
        transformed_vocab = self._target_vocab_ratio(transformed, memory)
        exemplar_copy = lexical_overlap(cleaned, exemplar_text)

        # Phrase-level transfer generalizes better on held-out sentences,
        # so exemplar memory is used only for very high-confidence matches.
        if similarity >= 0.998 or (similarity >= 0.992 and exemplar_copy <= 0.40):
            return exemplar_text
        if transformed_changes and transformed_vocab >= 0.15:
            return transformed
        if similarity >= 0.965 and exemplar_copy < 0.65:
            return exemplar_text
        if transformed_changes:
            return transformed
        return exemplar_text

    def normalize_to_standard(self, text: str, dialect: str) -> str:
        return self._hybrid_transfer(
            text=text,
            memory=self.dialect_to_standard.get(clean_bn(dialect)),
            exact_threshold=0.90,
            exemplar_threshold=0.70,
        )
