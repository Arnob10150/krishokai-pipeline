from __future__ import annotations

import re
import unicodedata

from .text import clean_bn


TOKEN_RE = re.compile(r"[A-Za-z0-9\u0980-\u09FF]+")

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "be",
    "can",
    "for",
    "how",
    "in",
    "is",
    "of",
    "or",
    "should",
    "the",
    "to",
    "what",
    "when",
    "which",
    "with",
    "আমি",
    "আমার",
    "আপনি",
    "আর",
    "এই",
    "এটা",
    "এটার",
    "এবং",
    "কখন",
    "কত",
    "করা",
    "করি",
    "করতে",
    "করমু",
    "করব",
    "করবেন",
    "করে",
    "কি",
    "কী",
    "কোন",
    "কেমনে",
    "কেন",
    "কে",
    "গেছে",
    "চাই",
    "চান",
    "জন্য",
    "দিতে",
    "দিমু",
    "দেব",
    "না",
    "নাকি",
    "নিতে",
    "পারব",
    "পারবেন",
    "বেশি",
    "ভাল",
    "ভালা",
    "ভালো",
    "মত",
    "মতো",
    "যদি",
    "হবে",
    "হয়",
    "হয়",
    "হইব",
    "অইব",
}

BENGALI_SUFFIXES = (
    "গুলোতে",
    "গুলাতে",
    "গুলোর",
    "গুলার",
    "গুলো",
    "গুলা",
    "দের",
    "টির",
    "টার",
    "খানা",
    "খান",
    "গুলোয়",
    "গুলায়",
    "েদের",
    "গুলোতে",
    "তে",
    "ের",
    "র",
    "কে",
    "টা",
    "টি",
    "য়",
    "য়",
)

ALIASES: dict[str, tuple[str, ...]] = {
    "আঁর": ("আমার",),
    "মুই": ("আমি",),
    "হামার": ("আমার",),
    "মাটিত": ("মাটি", "মাটিতে"),
    "জমিত": ("জমি", "জমিতে"),
    "পাতাত": ("পাতা", "পাতায়"),
    "গাছত": ("গাছ", "গাছে"),
    "থাহে": ("থাকে",),
    "অইতাছে": ("হচ্ছে",),
    "হইতাছে": ("হচ্ছে",),
    "অইব": ("হবে",),
    "হইব": ("হবে",),
    "করমু": ("করব",),
    "করুম": ("করব",),
    "দিমু": ("দেব",),
    "দিব": ("দেব",),
    "লাইগা": ("জন্য",),
    "লাগি": ("জন্য",),
    "কেমনে": ("কিভাবে",),
    "কিতা": ("কি",),
    "বালা": ("ভাল", "ভালো"),
    "ভালা": ("ভাল", "ভালো"),
    "নোনা": ("লবণাক্ত", "saline"),
    "নুনা": ("লবণাক্ত", "saline"),
    "লবনাক্ত": ("লবণাক্ত", "saline"),
    "পানি": ("water",),
    "জলাবদ্ধ": ("waterlogged", "waterlogging"),
    "পোকা": ("pest", "insect"),
    "বালাই": ("pest",),
    "ওষুদ": ("ঔষধ", "pesticide"),
    "ওষুধ": ("ঔষধ", "pesticide"),
    "সার": ("fertilizer",),
    "হলুদ": ("yellowing", "chlorosis"),
    "দাগ": ("spot", "disease"),
    "রোগ": ("disease",),
    "ধান": ("rice",),
    "আলু": ("potato",),
    "আলুর": ("আলু", "potato"),
    "টমেটো": ("tomato",),
    "টমেটোর": ("টমেটো", "tomato"),
    "বেগুন": ("eggplant", "brinjal"),
    "কচু": ("taro",),
    "আমন": ("aman", "rice"),
    "বোরো": ("boro", "rice"),
    "আউশ": ("aus", "rice"),
}

ENGLISH_ALIASES: dict[str, tuple[str, ...]] = {
    "fertiliser": ("fertilizer",),
    "insects": ("insect", "pest"),
    "pesticides": ("pesticide",),
    "leaves": ("leaf",),
    "yellow": ("yellowing", "chlorosis"),
    "waterlogged": ("waterlogging",),
    "water-logged": ("waterlogging",),
}


def _normalize_token(token: str) -> str:
    token = unicodedata.normalize("NFC", token).strip().lower()
    token = token.replace("\u200b", "").replace("\u200c", "").replace("\u200d", "")
    return token


def _strip_suffix(token: str) -> str:
    if not any("\u0980" <= char <= "\u09FF" for char in token):
        return token
    for suffix in BENGALI_SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 3:
            return token[: -len(suffix)]
    return token


def tokenize_bangla_agri(text: str, *, include_ngrams: bool = True) -> list[str]:
    """Bangla and dialect-aware agricultural tokenizer for retrieval safety."""
    cleaned = clean_bn(text)
    raw_tokens = [_normalize_token(match.group(0)) for match in TOKEN_RE.finditer(cleaned)]
    expanded: list[str] = []

    for token in raw_tokens:
        if not token or token in STOPWORDS:
            continue
        expanded.append(token)

        stem = _strip_suffix(token)
        if stem and stem != token and stem not in STOPWORDS:
            expanded.append(stem)

        for alias in ALIASES.get(token, ()):
            if alias not in STOPWORDS:
                expanded.append(_normalize_token(alias))

        for alias in ENGLISH_ALIASES.get(token, ()):
            expanded.append(_normalize_token(alias))

    if include_ngrams:
        base = [token for token in expanded if token not in STOPWORDS]
        for size in (2, 3):
            for start in range(0, max(0, len(base) - size + 1)):
                expanded.append("_".join(base[start : start + size]))

    seen: set[str] = set()
    deduped: list[str] = []
    for token in expanded:
        if token and token not in seen:
            deduped.append(token)
            seen.add(token)
    return deduped


def token_set(text: str) -> set[str]:
    return set(tokenize_bangla_agri(text))
