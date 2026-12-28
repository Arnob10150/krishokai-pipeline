"""
Simple GraphRAG for KrishokAI — no Neo4j required.

Builds a lightweight property graph from krishibot_preprocessed.csv using
networkx. Mirrors the KrishiBot GraphRAG architecture:
  - Nodes: Crop, Category, Question
  - Edges: HAS_CATEGORY, HAS_QUESTION, RELATED_TO (co-occurring crops)
  - Retrieval: entity matching → graph traversal → top-k relevant facts

Falls back to NaiveRAG if networkx is unavailable.
"""
from __future__ import annotations

import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

try:
    import networkx as nx
    _NX_AVAILABLE = True
except ImportError:
    _NX_AVAILABLE = False

from .retrieval import CorpusDoc
from .text import clean_bn

_ROOT = Path(__file__).resolve().parents[2]
_CSV_PATH = _ROOT / "data" / "preprocessed" / "krishibot_preprocessed.csv"


@lru_cache(maxsize=1)
def _build_graph() -> tuple[Any, list[CorpusDoc]]:
    """
    Build a property graph from the knowledge base CSV.
    Returns (graph, docs_list).
    """
    if not _NX_AVAILABLE:
        return None, []

    import pandas as pd  # noqa: PLC0415

    df = pd.read_csv(str(_CSV_PATH))
    G = nx.DiGraph()
    docs: list[CorpusDoc] = []

    # Add category nodes
    for cat in df["Category"].dropna().unique():
        G.add_node(f"cat:{cat}", type="Category", label=cat)

    # Add crop nodes and QA edges
    for idx, row in df.iterrows():
        crop = clean_bn(str(row["Crop"]))
        cat = str(row["Category"])
        question = clean_bn(str(row["Question"]))
        answer = clean_bn(str(row["Answer"]))

        crop_node = f"crop:{crop}"
        qa_node = f"qa:{idx}"

        if not G.has_node(crop_node):
            G.add_node(crop_node, type="Crop", label=crop)
        G.add_edge(f"cat:{cat}", crop_node, rel="HAS_CROP")
        G.add_node(qa_node, type="QA", question=question, answer=answer, crop=crop)
        G.add_edge(crop_node, qa_node, rel="HAS_QA")

        doc = CorpusDoc(
            doc_id=int(idx),
            crop=crop,
            category=cat,
            question=question,
            answer=answer,
            text=f"{question} {answer}",
        )
        docs.append(doc)

    # Add RELATED_TO edges between crops sharing category
    cat_crops: dict[str, list[str]] = defaultdict(list)
    for node, data in G.nodes(data=True):
        if data.get("type") == "Crop":
            for pred in G.predecessors(node):
                if G.nodes[pred].get("type") == "Category":
                    cat_crops[pred].append(node)
    for cat_node, crops in cat_crops.items():
        for i, c1 in enumerate(crops):
            for c2 in crops[i+1:]:
                if not G.has_edge(c1, c2):
                    G.add_edge(c1, c2, rel="RELATED_TO")

    return G, docs


# Bengali→English aliases so Bengali queries match English graph nodes
_BN_ALIASES: dict[str, list[str]] = {
    "ধান": ["rice"], "আউশ": ["aus rice"], "আমন": ["aman rice"], "বোরো": ["boro rice"],
    "পাট": ["jute"], "টমেটো": ["tomato"], "আলু": ["potato"], "মিষ্টি আলু": ["sweet potato"],
    "চা": ["tea"],
    "গম": ["wheat"], "ভুট্টা": ["maize"], "পেঁয়াজ": ["onion"], "রসুন": ["garlic"],
    "বেগুন": ["eggplant", "brinjal"], "শসা": ["cucumber"], "লাউ": ["bottle gourd"],
    "করলা": ["bitter gourd"], "ঢেঁড়স": ["okra"], "কপি": ["cabbage", "cauliflower"],
    "আম": ["mango"], "কলা": ["banana"], "নারিকেল": ["coconut"], "পেঁপে": ["papaya"],
    "আদা": ["ginger"], "সরিষা": ["mustard"], "তিল": ["sesame"], "মরিচ": ["chili"],
    "মসুর": ["lentil"], "মুগ": ["mung bean"], "সয়াবিন": ["soybean"],
    "আখ": ["sugarcane"], "তামাক": ["tobacco"], "তুলা": ["cotton"],
    "পান": ["betel leaf"], "রাবার": ["rubber"],
}

# Bengali compound words that accidentally contain a short crop alias as a prefix —
# masked out before alias matching so e.g. "আমার" (my) never resolves to "আম" (mango).
_BN_ALIAS_FALSE_POSITIVE_CONTEXTS: dict[str, tuple[str, ...]] = {
    "আম": ("আমার", "আমাদের", "আমাকে", "আমি", "আমরা"),
    "চা": (
        "চাষ", "চাষে", "চাষের", "চাষাবাদ", "চাষি",
        "চাহিদা", "চাইলে", "চাওয়া", "চাই", "চান",
        "চার্জ", "চার", "চালু", "চাকরি", "চাপ",
    ),
    "তিল": ("তিলক",),
    "পান": ("পানি", "পানীয়", "পানের", "পানে"),
    "ধান": (
        "সমাধান", "প্রধান", "বিধান", "অবধান",
        "আধান", "সংবিধান", "প্রতিবিধান", "নিধান",
    ),
}


def _mask_alias_false_positives(query_lower: str) -> str:
    """Strip compound words that would otherwise trigger a false alias hit."""
    masked = query_lower
    for alias, false_contexts in _BN_ALIAS_FALSE_POSITIVE_CONTEXTS.items():
        if alias not in masked:
            continue
        for false_ctx in false_contexts:
            masked = masked.replace(false_ctx, " ")
    return masked


# Bengali keyword hints for each intent — mirrors the English _INTENT_MAP so that
# Bengali-language queries (the only kind real users send) can also drive the
# intent bonus below. Without this, `active_intents` was always empty for Bengali
# input and every same-crop QA node tied on `base_score`, so traversal order (CSV
# row order) silently decided the winner — always surfacing planting/harvest/soil.
_BN_INTENT_HINTS: dict[str, list[str]] = {
    "disease": ["রোগ", "দাগ", "পচা", "পচন", "ব্লাইট", "মড়ক", "ছত্রাক", "ঢলে", "নেতিয়ে", "ভাইরাস", "সংক্রমণ"],
    "pest": ["পোকা", "বালাই", "কীটপতঙ্গ", "মাজরা", "আক্রমণ", "কীট"],
    "fertilizer": ["সার", "পুষ্টি", "ইউরিয়া", "অভাব", "ঘাটতি", "হলুদ"],
    "irrigation": ["সেচ", "পানি", "জল", "আর্দ্রতা", "সেচের"],
    "planting": ["রোপণ", "বীজ", "বপন", "চারা", "লাগানো", "মৌসুম", "কখন", "বুনব", "বুনবো"],
    "yield": ["ফলন", "ফসল", "উৎপাদন", "সংগ্রহ"],
    "soil": ["মাটি", "মাটিতে", "মাটির", "মৃত্তিকা", "দোআঁশ", "লবণাক্ত", "বেলে"],
}


def _detect_intents(query_lower: str, intent_map: dict[str, list[str]]) -> set[str]:
    """Detect active intents from BOTH English and Bengali keyword hints.

    Real queries arrive in Bengali, so English-only keyword matching (the
    original behaviour) silently never fires — see _BN_INTENT_HINTS docstring.
    """
    active: set[str] = set()
    for intent, keywords in intent_map.items():
        if any(k in query_lower for k in keywords):
            active.add(intent)
    for intent, keywords in _BN_INTENT_HINTS.items():
        if any(k in query_lower for k in keywords):
            active.add(intent)
    return active


def _entity_match(query: str, G: Any) -> list[str]:
    """
    Find crop/category graph nodes matching the query.
    Handles: English direct match, reverse containment, Bengali aliases.

    Matches are ranked in two tiers — EXACT (the query names this crop
    precisely) beats PARTIAL (this label merely contains/extends a matched
    term) — before falling back to longest-label-wins. This prevents compound
    labels from shadowing the crop the user actually asked about: e.g. a plain
    longest-match sort previously let "sweet potato" win over "potato" (and
    "aus/aman/boro rice" could similarly outrank a plain "rice" mention) purely
    because the longer label happens to contain the shorter alias as a substring.
    """
    if G is None:
        return []
    query_lower = query.lower()
    query_words = set(query_lower.split())
    masked_lower = _mask_alias_false_positives(query_lower)

    # Expand query words with Bengali aliases → English. Alias triggers are
    # checked against the false-positive-masked text so a compound word like
    # "আমার" (my) never resolves to the "আম" (mango) alias — mirrors the
    # _crop_appears_standalone guard in serving_pipeline.py.
    expanded_terms: set[str] = set(query_words)
    for bn_word, en_aliases in _BN_ALIASES.items():
        if bn_word in masked_lower:
            expanded_terms.update(en_aliases)

    EXACT, PARTIAL = 2, 1
    matches: list[tuple[int, int, str]] = []
    for node, data in G.nodes(data=True):
        label = data.get("label", "")
        if not label:
            continue
        label_lower = label.lower()
        # EXACT: the query literally contains this label, or an alias/word maps
        # to it precisely ("আলু" → "potato" and the node label IS "potato").
        # PARTIAL: a matched term is merely a substring of a longer/compound
        # label ("rice" inside "aus rice", "potato" inside "sweet potato").
        if label_lower in query_lower or label_lower in expanded_terms:
            matches.append((EXACT, len(label), node))
        elif any(w in label_lower for w in expanded_terms if len(w) > 2):
            matches.append((PARTIAL, len(label), node))

    matches.sort(reverse=True)
    seen_labels: list[str] = []
    result: list[str] = []
    for _, _, node in matches:
        label = G.nodes[node]["label"].lower()
        if not any(label in s or s in label for s in seen_labels):
            seen_labels.append(label)
            result.append(node)
    return result


def retrieve_graph(
    query: str,
    docs: list[CorpusDoc],
    k: int = 3,
) -> list[tuple[CorpusDoc, float]]:
    """
    GraphRAG retrieval:
      1. Entity matching — find crop/category nodes in the query
      2. Graph traversal — collect all QA nodes reachable from matched entities
      3. Score by traversal depth + keyword overlap
      4. Fallback: BM25-style keyword scan if no entity matched

    Returns list of (CorpusDoc, score) sorted descending.
    """
    G, graph_docs = _build_graph()
    if G is None or not graph_docs:
        return []

    query_lower = query.lower()
    query_words = set(query_lower.split())
    matched_entities = _entity_match(query, G)

    scored: list[tuple[CorpusDoc, float]] = []

    # Intent keywords for scoring QA node relevance
    _INTENT_MAP = {
        "disease": ["disease", "blight", "rot", "spot", "wilt", "mildew", "virus", "infection"],
        "pest":    ["pest", "insect", "borer", "aphid", "mite", "attack", "protection"],
        "fertilizer": ["fertilizer", "nutrient", "urea", "deficiency", "npk"],
        "irrigation": ["irrigation", "water", "moisture"],
        "planting": ["plant", "seed", "sow", "transplant", "when", "season"],
        "yield":   ["yield", "harvest", "production", "output"],
        "soil":    ["soil", "ph", "loam", "saline", "sandy"],
    }
    # Detect query intent — checks Bengali hints too (see _detect_intents),
    # since real queries arrive in Bengali and the English-only _INTENT_MAP
    # alone would leave active_intents permanently empty.
    active_intents = _detect_intents(query_lower, _INTENT_MAP)

    if matched_entities:
        qa_scores: dict[str, float] = {}
        for entity_node in matched_entities:
            for neighbor in G.successors(entity_node):
                if G.nodes[neighbor].get("type") == "QA":
                    qa_scores[neighbor] = max(qa_scores.get(neighbor, 0), 1.0)
            for related in G.successors(entity_node):
                if G.nodes[related].get("type") == "Crop":
                    for qa in G.successors(related):
                        if G.nodes[qa].get("type") == "QA":
                            qa_scores[qa] = max(qa_scores.get(qa, 0), 0.6)

        for qa_node, base_score in qa_scores.items():
            idx = int(qa_node.split(":")[1])
            if idx >= len(graph_docs):
                continue
            doc = graph_docs[idx]
            q_lower = doc.question.lower()
            a_lower = doc.answer.lower()
            # Keyword overlap
            q_words = set(q_lower.split())
            overlap = len(query_words & q_words) / max(len(query_words), 1)
            # Intent bonus: reward QA nodes that match detected query intent
            intent_bonus = 0.0
            for intent in active_intents:
                intent_kws = _INTENT_MAP[intent]
                if any(k in q_lower or k in a_lower for k in intent_kws):
                    intent_bonus += 0.35
            score = base_score + 0.3 * overlap + intent_bonus
            scored.append((doc, score))
    else:
        # Fallback: full-text keyword scan across all QA nodes (KrishiBot fallback strategy)
        for doc in graph_docs:
            doc_words = set((doc.question + " " + doc.answer).lower().split())
            overlap = len(query_words & doc_words) / max(len(query_words), 1)
            if overlap > 0:
                scored.append((doc, overlap))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


def is_available() -> bool:
    """Returns True if networkx is installed and CSV exists."""
    return _NX_AVAILABLE and _CSV_PATH.exists()
