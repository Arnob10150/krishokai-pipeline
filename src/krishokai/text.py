from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pandas as pd


STD_BN_COL = "শুদ্ধ বাংলা ভাষা"
IGNORED_DIALECT_COLUMNS = {"", " ", ".1", " .1"}


def clean_bn(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\u200b", "").replace("\u200c", " ").replace("\u200d", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_bn(text: str) -> list[str]:
    return [tok for tok in clean_bn(text).split(" ") if tok]


def lexical_overlap(a: str, b: str) -> float:
    source = set(tokenize_bn(a))
    target = set(tokenize_bn(b))
    if not source:
        return 0.0
    return len(source & target) / len(source)


def load_dialect_pairs(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path)
    dialect_cols = [
        col
        for col in df.columns
        if isinstance(col, str)
        and clean_bn(col)
        and clean_bn(col) not in IGNORED_DIALECT_COLUMNS
        and clean_bn(col) != STD_BN_COL
    ]

    rows: list[dict[str, str]] = []
    for _, raw in df.iterrows():
        standard = clean_bn(raw.get(STD_BN_COL, ""))
        if len(standard) < 3:
            continue
        for dialect in dialect_cols:
            target = clean_bn(raw.get(dialect, ""))
            if len(target) < 3:
                continue
            rows.append(
                {
                    "standard": standard,
                    "dialect": clean_bn(str(dialect)),
                    "target": target,
                }
            )
    return pd.DataFrame(rows)
