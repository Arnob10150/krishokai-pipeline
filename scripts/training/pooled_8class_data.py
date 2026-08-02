"""
Shared builder for the pooled 8-class regional-dialect benchmark.

Class set (Rakhine dropped — only 185 samples, single source; Noakhali and
Khulna added). Because Noakhali and Khulna are absent from the Local Language
Dataset, the benchmark necessarily pools all six dialect corpora rather than
using the LLD-only split.

  0 Chittagong  1 Barisal  2 Mymensingh  3 Rangpur
  4 Rajshahi    5 Sylhet   6 Noakhali    7 Khulna

Honest handling:
  - within-class exact dedup, and any text that appears under >1 class is
    dropped entirely (label-ambiguous).
  - stratified 70/30 split (seed 42); test is never trained on / selected on.
  - source provenance is tracked so diagrams can show single-source classes
    (Khulna = BanglaRegionalTextCorpus only).

Returns pandas frames; no training here. English class names (display-safe).
"""
from __future__ import annotations

import io
import unicodedata
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
ADD = ROOT / "Additional Datasets"
SEED = 42

CLASSES = ["Chittagong", "Barisal", "Mymensingh", "Rangpur",
           "Rajshahi", "Sylhet", "Noakhali", "Khulna"]
LABEL2ID = {c: i for i, c in enumerate(CLASSES)}
BENGALI = {"Chittagong": "চিটাগং", "Barisal": "বরিশাল", "Mymensingh": "ময়মনসিংহ",
           "Rangpur": "রংপুর", "Rajshahi": "রাজশাহী", "Sylhet": "সিলেট",
           "Noakhali": "নোয়াখালী", "Khulna": "খুলনা"}


def NFC(t):
    return unicodedata.normalize("NFC", str(t))


def has_bengali(t):
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


def _rows(texts, cls, source, out):
    for t in texts:
        t = str(t).strip()
        if has_bengali(t) and len(t) >= 3:
            out.append((t, cls, source))


def collect():
    """Return DataFrame[text, dialect, source] pooled across all datasets."""
    out = []

    # 1) Local Language Dataset — 6 of the 8 (no Noakhali/Khulna; Rakhine dropped)
    df = pd.read_excel(ROOT / "data/raw/Datasets/Local Language Dataset.xlsx")
    colmap = {NFC(c).strip(): c for c in df.columns}
    for cls in ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet"]:
        col = colmap.get(NFC(BENGALI[cls]).strip())
        if col is not None:
            _rows(df[col].dropna(), cls, "LLD", out)

    # 2) BanglaDial
    with zipfile.ZipFile(ADD / "archive 1.zip") as z, z.open("BanglaDial.csv") as f:
        bd = pd.read_csv(f)
    bmap = {"Chittagong": "Chittagong", "Barisal": "Barisal", "Mymensingh": "Mymensingh",
            "Rangpur": "Rangpur", "Rajshahi": "Rajshahi", "Sylhet": "Sylhet",
            "Noakhali": "Noakhali", "Barishal": "Barisal"}
    for lang, cls in bmap.items():
        _rows(bd[bd["Language"] == lang]["Sentence"], cls, "BanglaDial", out)

    # 3) Vashantor (dialect side)
    outer = zipfile.ZipFile(ADD / "Vashantor.zip")
    nm = [n for n in outer.namelist() if n.endswith("Vashantor_CSV_Format.zip")][0]
    inner = zipfile.ZipFile(io.BytesIO(outer.read(nm)))
    vmap = {"Chittagong": "Chittagong", "Barishal": "Barisal",
            "Mymensingh": "Mymensingh", "Sylhet": "Sylhet", "Noakhali": "Noakhali"}
    for n in inner.namelist():
        if not n.endswith(".csv") or "/Test/" in n:
            continue
        region = Path(n).stem.split(" ")[0]
        if region not in vmap:
            continue
        d = pd.read_csv(io.BytesIO(inner.read(n)))
        d.columns = [c.strip() for c in d.columns]
        dia = [c for c in d.columns if c.endswith("_bangla_speech")
               and not c.startswith("bangla")][0]
        _rows(d[dia].dropna(), vmap[region], "Vashantor", out)

    # 4) BanglaRegionalTextCorpus — Rangpur, Barisal, Khulna (Narail unused)
    z = zipfile.ZipFile(ADD / "BanglaRegionalTextCorpus A Curated Dataset for Fou.zip")
    brc = pd.read_excel(io.BytesIO(z.read(
        "BanglaRegionalTextCorpus A Curated Dataset for Fou/BanglaRegionalTextCorpus/"
        "BanglaRegionalTextCorpus-tnQRMn.xlsx")))
    for lab, cls in {"Rangpur": "Rangpur", "Barisal": "Barisal", "Khulna": "Khulna"}.items():
        _rows(brc[brc["Region_Labels"] == lab]["Regional_Texts"].dropna(),
              cls, "BanglaRegionalTextCorpus", out)

    # 5) BD-Dialect clauses
    outer = zipfile.ZipFile(ADD / "BD-Dialect A Multiregional Bangla Language Dataset.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    dd = pd.read_csv(io.BytesIO(inner.read("BD-Dialect 02/BD-Dialect_Clauses.csv")))
    dmap = {"Chittagong Language": "Chittagong", "Sylheti Language": "Sylhet",
            "Rajshahi Language": "Rajshahi", "Mymensingh Language": "Mymensingh",
            "Nowakhali Language": "Noakhali"}
    for col, cls in dmap.items():
        if col in dd.columns:
            _rows(dd[col].dropna(), cls, "BD-Dialect", out)

    # 6) ONUBAD sentences + clauses
    outer = zipfile.ZipFile(ADD / "ONUBAD .zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    omap = {"Chittagong Language": "Chittagong", "Sylhet Language": "Sylhet",
            "Barisal Language": "Barisal"}
    for sheet in ["Sentence.xlsx", "Clause.xlsx"]:
        o = pd.read_excel(io.BytesIO(inner.read(sheet)))
        for col, cls in omap.items():
            if col in o.columns:
                _rows(o[col].dropna(), cls, "ONUBAD", out)

    frame = pd.DataFrame(out, columns=["text", "dialect", "source"])
    # drop label-ambiguous texts (same string under >1 dialect)
    nlab = frame.groupby("text")["dialect"].nunique()
    ambiguous = set(nlab[nlab > 1].index)
    frame = frame[~frame["text"].isin(ambiguous)]
    # within-class exact dedup (keep first source seen)
    frame = frame.drop_duplicates("text").reset_index(drop=True)
    frame["label"] = frame["dialect"].map(LABEL2ID)
    return frame, len(ambiguous)


def split():
    frame, n_ambig = collect()
    train, test = train_test_split(frame, test_size=0.30, stratify=frame["label"],
                                   random_state=SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True), frame, n_ambig


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    tr, te, frame, n_ambig = split()
    print(f"dropped {n_ambig} label-ambiguous texts")
    print(f"pooled total: {len(frame)}  | train {len(tr)} / test {len(te)}")
    print("\nper-class (total / train / test) + sources:")
    for cls in CLASSES:
        tot = (frame["dialect"] == cls).sum()
        trn = (tr["dialect"] == cls).sum()
        tst = (te["dialect"] == cls).sum()
        srcs = frame[frame["dialect"] == cls]["source"].value_counts().to_dict()
        print(f"  {cls:11s} {tot:6d} / {trn:5d} / {tst:5d}   {srcs}")
