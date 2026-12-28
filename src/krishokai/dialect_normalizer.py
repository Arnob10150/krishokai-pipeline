"""
Dialect Normalizer — 6 additional datasets integrated.

Dataset roles:
  1. Vashantor  (11,250 pairs x 5 dialects)
       -> same-length sentence alignment -> dialect_word : standard_word pairs
  2. ONUBAD  (980 sentences x 3 dialects)
       -> same-length sentence alignment -> dialect_word : standard_word pairs
  3. BanglaRegionalTextCorpus  (4,653 pairs labelled Rangpur, Narail, Barisal,
     Khulna — only the 2,586 Rangpur/Barisal rows are used; Narail and Khulna
     are not KrishokAI dialects and are filtered out)
       -> covers Rangpur which Vashantor/ONUBAD miss
  4. BD-Dialect  (950 clause pairs + 950 word pairs x 5 dialects)
       -> same-length alignment (clauses) + direct word pairs (words)
       -> Nowakhali, Sylheti, Chittagong, Rajshahi, Mymensingh
  5. BanglaDial  (63,303 labelled sentences x 12 classes — Standard_Bangla +
     11 dialects; only the 7 KrishokAI dialects are used for the frequency
     ratio. The other 4 labelled dialects, Kishoreganj/Narail/Tangail/
     Narsingdi, are excluded)
       -> word frequency ratio: dialect_freq / standard_freq
       -> confirms genuine dialect markers; boosts weak pairs from corpus
       -> only source with Rangpur + Rajshahi vocabulary
  6. NER corpus  (101K BIO-tagged tokens x 5 dialects)
       -> named-entity blocklist: B-* / I-* tagged words are NEVER substituted
       -> protects crop names, place names, person names from wrong replacement

Supported dialects: Chittagong, Barisal, Mymensingh, Rangpur, Rajshahi, Sylhet
Noakhali vocabulary (from Vashantor + BD-Dialect) feeds the same lookup table
for input normalization, even though Noakhali is not a CANONICAL_DIALECTS
output target.
Rakhine removed — zero dataset coverage across all 6 sources.
"""
from __future__ import annotations

import io
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parents[2]
_DATASETS_DIR = _ROOT / "Additional Datasets"

MIN_PAIR_COUNT = 3        # parallel pair must appear >= this many times
MAX_STD_FREQ = 50         # word too common on standard side -> already standard
BD_BOOST_RATIO = 3.0      # BanglaDial ratio to accept weak (count=2) pairs
BD_BOOST_MIN_COUNT = 2


def _align(std_sents: list[str], dial_sents: list[str]):
    """Word-align same-length parallel sentences."""
    candidates: dict[str, Counter] = defaultdict(Counter)
    std_freq: Counter = Counter()
    for std, dial in zip(std_sents, dial_sents):
        sw = [w.strip("।?!,؟،‌‍").lower() for w in str(std).split()]
        dw = [w.strip("।?!,؟،‌‍").lower() for w in str(dial).split()]
        for w in sw:
            if w:
                std_freq[w] += 1
        if len(sw) != len(dw):
            continue
        for d, s in zip(dw, sw):
            if d and s and d != s and len(d) > 1 and len(s) > 1:
                candidates[d][s] += 1
    return candidates, std_freq


def _load_parallel_data() -> tuple[dict[str, Counter], Counter]:
    all_cands: dict[str, Counter] = defaultdict(Counter)
    all_std: Counter = Counter()

    def _merge(cands, std):
        for w, c in cands.items():
            all_cands[w].update(c)
        all_std.update(std)

    # ── 1. Vashantor ───────────────────────────────────────────────────────
    zp = _DATASETS_DIR / "Vashantor.zip"
    if zp.exists():
        try:
            import pandas as pd
            z = zipfile.ZipFile(str(zp))
            inner = next(n for n in z.namelist() if n.endswith("Vashantor_CSV_Format.zip"))
            z2 = zipfile.ZipFile(io.BytesIO(z.read(inner)))
            for name in z2.namelist():
                if not name.endswith(".csv"):
                    continue
                with z2.open(name) as f:
                    try:
                        df = pd.read_csv(f, encoding="utf-8")
                        df.columns = df.columns.str.strip()
                        exclude = ["chittagong","barishal","mymensingh",
                                   "noakhali","sylhet","banglish","english"]
                        std_col = next(
                            (c for c in df.columns
                             if "bangla_speech" in c.lower()
                             and not any(x in c.lower() for x in exclude)), None
                        )
                        if std_col is None:
                            continue
                        for dc in [c for c in df.columns
                                   if "bangla_speech" in c.lower()
                                   and c != std_col
                                   and "banglish" not in c.lower()
                                   and "english" not in c.lower()]:
                            _merge(*_align(
                                df[std_col].dropna().tolist(),
                                df[dc].dropna().tolist()))
                    except Exception:
                        pass
        except Exception:
            pass

    # ── 2. ONUBAD ──────────────────────────────────────────────────────────
    zp2 = _DATASETS_DIR / "ONUBAD .zip"
    if zp2.exists():
        try:
            import pandas as pd
            z = zipfile.ZipFile(str(zp2))
            z2 = zipfile.ZipFile(io.BytesIO(z.read(z.namelist()[0])))
            with z2.open("Sentence.xlsx") as f:
                df = pd.read_excel(f)
            std_col = "Standard Bangla Lanuguage"
            for dc in ["Chittagong Language", "Sylhet Language", "Barisal Language"]:
                if dc in df.columns:
                    _merge(*_align(df[std_col].dropna().tolist(),
                                   df[dc].dropna().tolist()))
        except Exception:
            pass

    # ── 3. BanglaRegionalTextCorpus (Rangpur + Barisal only) ──────────────
    # Region_Labels also contains Khulna and Narail, which KrishokAI does
    # not support as a dialect (input or output); those rows are excluded
    # rather than silently pooled in as unlabeled Rangpur/Barisal data.
    zp3 = _DATASETS_DIR / "BanglaRegionalTextCorpus A Curated Dataset for Fou.zip"
    if zp3.exists():
        try:
            import pandas as pd
            z = zipfile.ZipFile(str(zp3))
            target = next(n for n in z.namelist() if "BanglaRegionalTextCorpus-" in n)
            with z.open(target) as f:
                df = pd.read_excel(f)
            df = df[df["Region_Labels"].isin(["Rangpur", "Barisal"])]
            _merge(*_align(df["Standard_Bangla_Texts"].dropna().tolist(),
                           df["Regional_Texts"].dropna().tolist()))
        except Exception:
            pass

    # ── 4. BD-Dialect (clauses + words; Nowakhali/Sylheti/Chittagong/Rajshahi/Mymensingh) ──
    zp4 = _DATASETS_DIR / "BD-Dialect A Multiregional Bangla Language Dataset.zip"
    if zp4.exists():
        try:
            import pandas as pd
            z = zipfile.ZipFile(str(zp4))
            inner = next(n for n in z.namelist() if n.endswith("BD-Dialect 02.zip"))
            z2 = zipfile.ZipFile(io.BytesIO(z.read(inner)))
            std_col = "Standard Bangla Languge"
            dialect_cols = (
                "Nowakhali Language", "Sylheti Language", "Chittagong Language",
                "Rajshahi Language", "Mymensingh Language",
            )
            for csv_name in ("BD-Dialect 02/BD-Dialect_Clauses.csv", "BD-Dialect 02/BD-Dialect_Words.csv"):
                with z2.open(csv_name) as f:
                    df = pd.read_csv(f)
                for dc in dialect_cols:
                    if dc in df.columns:
                        _merge(*_align(df[std_col].dropna().tolist(),
                                       df[dc].dropna().tolist()))
        except Exception:
            pass

    return all_cands, all_std


# ── 4. BanglaDial: frequency ratio ────────────────────────────────────────────

# BanglaDial labels 11 dialects total; only these 7 are ones KrishokAI
# supports (Noakhali is input-only, per the module docstring). The other 4
# labelled dialects (Kishoreganj, Narail, Tangail, Narsingdi) are excluded
# so they don't silently inflate the dialect-frequency signal.
_SUPPORTED_BANGLADIAL_LANGS = frozenset({
    "Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet", "Noakhali",
})


@lru_cache(maxsize=1)
def _bangladial_ratios() -> dict[str, float]:
    """
    Compute per-word dialect_freq / max(std_freq, 1) from BanglaDial,
    restricted to the dialects KrishokAI supports.
    High ratio = confirmed dialect marker.
    Covers Rangpur + Rajshahi dialects not in parallel corpora.
    """
    zp = _DATASETS_DIR / "archive 1.zip"
    if not zp.exists():
        return {}
    try:
        import pandas as pd
        with zipfile.ZipFile(str(zp)).open("BanglaDial.csv") as f:
            df = pd.read_csv(f)
        dial_freq: Counter = Counter()
        std_freq: Counter = Counter()
        for _, row in df.iterrows():
            lang = str(row["Language"])
            words = [w.strip("।?!,‌").lower()
                     for w in str(row["Sentence"]).split() if w.strip()]
            if lang == "Standard_Bangla":
                std_freq.update(words)
            elif lang in _SUPPORTED_BANGLADIAL_LANGS:
                dial_freq.update(words)
        return {w: f / max(std_freq.get(w, 0), 1) for w, f in dial_freq.items()}
    except Exception:
        return {}


# ── 5. NER corpus: named-entity blocklist ─────────────────────────────────────

@lru_cache(maxsize=1)
def _ner_blocklist() -> frozenset[str]:
    """
    Collect words tagged B-*/I-* (non-O) from all 5 NER dialect corpora.
    These are named entities — never substitute them.
    """
    zp = _DATASETS_DIR / "17806539.zip"
    if not zp.exists():
        return frozenset()
    entities: set[str] = set()
    try:
        import pandas as pd
        z = zipfile.ZipFile(str(zp))
        for fname in z.namelist():
            if not fname.endswith("_NER.csv"):
                continue
            with z.open(fname) as f:
                try:
                    df = pd.read_csv(f)
                    word_col = [c for c in df.columns
                                if c not in ("Sentence #", "bio_tag")][0]
                    mask = (df["bio_tag"].notna()
                            & ~df["bio_tag"].str.upper().str.startswith("O"))
                    for w in df.loc[mask, word_col].dropna():
                        entities.add(str(w).strip("।?!,").lower())
                except Exception:
                    pass
    except Exception:
        pass
    return frozenset(entities)


# ── Final lookup ───────────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def _get_lookup() -> dict[str, str]:
    """
    Build substitution table from all 5 datasets:
      - Parallel corpora (1,2,3) -> candidate pairs + standard vocab
      - BanglaDial (4)           -> confirm / boost dialect markers
      - NER corpus (5)           -> block named entities
    """
    all_cands, all_std = _load_parallel_data()
    bd = _bangladial_ratios()
    blocklist = _ner_blocklist()

    lookup: dict[str, str] = {}
    for dw, std_counter in all_cands.items():
        if dw in blocklist:
            continue
        if all_std[dw] > MAX_STD_FREQ:
            continue
        best_std, best_count = std_counter.most_common(1)[0]
        if best_count < MIN_PAIR_COUNT:
            # Accept with BanglaDial confirmation
            if bd.get(dw, 0.0) < BD_BOOST_RATIO or best_count < BD_BOOST_MIN_COUNT:
                continue
        if all_std[best_std] < 2:
            continue
        lookup[dw] = best_std
    return lookup


# ── Public API ─────────────────────────────────────────────────────────────────

def normalize_dialect(text: str, dialect: Optional[str] = None) -> str:  # noqa: ARG001
    """
    Normalize Bengali dialect text to standard Bengali using all 5 datasets.
    Rakhine dialect passes through unchanged (no dataset coverage).
    """
    if not text or not text.strip():
        return text
    lookup = _get_lookup()
    tokens = text.split()
    out = []
    for token in tokens:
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


def build_normalization_stats() -> dict[str, int]:
    all_cands, all_std = _load_parallel_data()
    return {
        "parallel_candidates": len(all_cands),
        "standard_vocab": len(all_std),
        "bangladial_markers": len(_bangladial_ratios()),
        "ner_blocklist": len(_ner_blocklist()),
        "final_lookup": len(_get_lookup()),
    }
