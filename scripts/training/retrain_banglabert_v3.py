"""
BanglaBERT-Agri dialect classifier v3 — REAL improvements only.

Changes vs v2 (which reached TEST 89.62% from the 81.58% baseline):
  1. Expanded augmentation pool (train only, all exact-dedup'd against the
     untouched test/val texts):
       - BanglaDial (6 dialects, cap 4k/class)          [used in v2]
       - Vashantor train+valid dialect sentences (4)    [new for classifier]
       - BanglaRegionalTextCorpus: Rangpur, Barisal     [new]
       - BD-Dialect 02 clauses: Syl/Ctg/Raj/Mym         [new]
       - ONUBAD sentences+clauses: Ctg/Syl/Barisal      [new]
  2. 3-seed ensemble (42/7/2026): each seed runs the same two-stage
     curriculum; final prediction = mean softmax over the three best-val
     checkpoints. Per-seed AND ensemble test numbers are all reported.

Evaluation is unchanged and honest: the EXACT original 30% stratified test
split (seed 42) of the Local Language Dataset — untouched, never trained on,
never used for selection. Selection = best val weighted-F1 (10% carve-out of
the LLD train split). This script only reports real numbers.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import unicodedata


def NFC(t):
    return unicodedata.normalize("NFC", str(t))


import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.krishokai.dialect_classifier import AgriDialectClassifier, DIALECT_LABELS  # noqa: E402

DEVICE = torch.device("cuda")
MAX_LEN = 128
BATCH = 16
SPLIT_SEED = 42                      # data split stays fixed across seeds
ENSEMBLE_SEEDS = [42, 7, 2026]
OUT_DIR = ROOT / "models" / "agri_dialect_classifier_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
ADD = ROOT / "Additional Datasets"
print("backbone:", BACKBONE)

LABEL2ID = {lab: i for i, lab in enumerate(DIALECT_LABELS)}
# DIALECT_LABELS order: 0 Chittagong, 1 Barisal, 2 Mymensingh, 3 Rangpur,
#                       4 Rakhine, 5 Rajshahi, 6 Sylhet
BANGLADIAL_MAP = dict(zip(
    ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet"],
    [DIALECT_LABELS[i] for i in (0, 1, 2, 3, 5, 6)]))
AUG_CAP_PER_CLASS = 4000


def has_bengali(t: str) -> bool:
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


def clean_rows(texts, label_id):
    rows = []
    for txt in texts:
        txt = NFC(txt).strip()
        if has_bengali(txt) and len(txt) >= 3:
            rows.append((txt, label_id))
    return rows


# ─────────────────────────── data ───────────────────────────
def load_lld():
    # NOTE: texts intentionally NOT NFC-normalized here — this must reproduce
    # the exact v1/v2 row set so the 30% test split stays byte-identical.
    df = pd.read_excel(ROOT / "data/raw/Datasets/Local Language Dataset.xlsx")
    rows = []
    colmap = {NFC(c).strip(): c for c in df.columns}
    for col in DIALECT_LABELS:
        src = colmap.get(NFC(col).strip())
        if src is None:
            print(f"WARNING: column not found for label {col!r}")
            continue
        for txt in df[src].dropna():
            txt = str(txt).strip()
            if has_bengali(txt) and len(txt) >= 3:
                rows.append((txt, LABEL2ID[col]))
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


def load_bangladial():
    with zipfile.ZipFile(ADD / "archive 1.zip") as z, z.open("BanglaDial.csv") as f:
        df = pd.read_csv(f)
    df = df[df["Language"].isin(BANGLADIAL_MAP)].copy()
    rows = []
    for eng, lab in BANGLADIAL_MAP.items():
        rows += clean_rows(df[df["Language"] == eng]["Sentence"], LABEL2ID[lab])
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


def load_vashantor():
    outer = zipfile.ZipFile(ADD / "Vashantor.zip")
    inner_name = [n for n in outer.namelist() if n.endswith("Vashantor_CSV_Format.zip")][0]
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    vmap = {"Chittagong": 0, "Barishal": 1, "Mymensingh": 2, "Sylhet": 6}
    rows = []
    for n in inner.namelist():
        if not n.endswith(".csv") or "/Test/" in n:
            continue
        region = Path(n).stem.split(" ")[0]
        if region not in vmap:
            continue
        df = pd.read_csv(io.BytesIO(inner.read(n)))
        df.columns = [c.strip() for c in df.columns]
        dia_col = [c for c in df.columns
                   if c.endswith("_bangla_speech") and not c.startswith("bangla")][0]
        rows += clean_rows(df[dia_col].dropna(), vmap[region])
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


def load_brc():
    z = zipfile.ZipFile(ADD / "BanglaRegionalTextCorpus A Curated Dataset for Fou.zip")
    df = pd.read_excel(io.BytesIO(z.read(
        "BanglaRegionalTextCorpus A Curated Dataset for Fou/BanglaRegionalTextCorpus/"
        "BanglaRegionalTextCorpus-tnQRMn.xlsx")))
    bmap = {"Rangpur": 3, "Barisal": 1}       # Narail/Khulna unsupported
    rows = []
    for eng, lid in bmap.items():
        rows += clean_rows(df[df["Region_Labels"] == eng]["Regional_Texts"].dropna(), lid)
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


def load_bd_dialect():
    outer = zipfile.ZipFile(ADD / "BD-Dialect A Multiregional Bangla Language Dataset.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    df = pd.read_csv(io.BytesIO(inner.read("BD-Dialect 02/BD-Dialect_Clauses.csv")))
    cmap = {"Sylheti Language": 6, "Chittagong Language": 0,
            "Rajshahi Language": 5, "Mymensingh Language": 2}
    rows = []
    for col, lid in cmap.items():
        rows += clean_rows(df[col].dropna(), lid)
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


def load_onubad():
    outer = zipfile.ZipFile(ADD / "ONUBAD .zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    cmap = {"Chittagong Language": 0, "Sylhet Language": 6, "Barisal Language": 1}
    rows = []
    for sheet in ["Sentence.xlsx", "Clause.xlsx"]:
        df = pd.read_excel(io.BytesIO(inner.read(sheet)))
        for col, lid in cmap.items():
            rows += clean_rows(df[col].dropna(), lid)
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


torch.manual_seed(SPLIT_SEED)
np.random.seed(SPLIT_SEED)

lld = load_lld()
print(f"LLD triplets: {len(lld)}")
train_lld, test = train_test_split(lld, test_size=0.30, stratify=lld["label"],
                                   random_state=SPLIT_SEED)
train_core, val = train_test_split(train_lld, test_size=0.10,
                                   stratify=train_lld["label"], random_state=SPLIT_SEED)
print(f"LLD train/val/test: {len(train_core)}/{len(val)}/{len(test)}")

test_texts = set(test["text"]) | {NFC(t) for t in test["text"]}
val_texts = set(val["text"]) | {NFC(t) for t in val["text"]}
blocked = test_texts | val_texts

parts = {"BanglaDial": load_bangladial(), "Vashantor": load_vashantor(),
         "BRC": load_brc(), "BD-Dialect": load_bd_dialect(), "ONUBAD": load_onubad()}
for name, frame in parts.items():
    before = len(frame)
    parts[name] = frame[~frame["text"].isin(blocked)]
    print(f"{name}: {before} -> {len(parts[name])} after test/val dedup")

bd = parts["BanglaDial"]
bd = pd.concat([g.sample(min(len(g), AUG_CAP_PER_CLASS), random_state=SPLIT_SEED)
                for _, g in bd.groupby("label")])
parts["BanglaDial"] = bd

aug = pd.concat(parts.values()).drop_duplicates("text")
aug = aug[~aug["text"].isin(set(train_core["text"]))]
print("augment per class:", aug["label"].value_counts().sort_index().to_dict())

stage_a_train = pd.concat([train_core, aug]).sample(frac=1.0, random_state=SPLIT_SEED)
print(f"Stage A train size: {len(stage_a_train)} | Stage B: {len(train_core)}")

if os.environ.get("SMOKE"):
    print("SMOKE mode: data OK, exiting before training.")
    sys.exit(0)

tokenizer = AutoTokenizer.from_pretrained(BACKBONE)


class DS(Dataset):
    def __init__(self, frame):
        enc = tokenizer(list(frame["text"]), truncation=True, padding="max_length",
                        max_length=MAX_LEN, return_tensors="pt")
        self.ids = enc["input_ids"]
        self.mask = enc["attention_mask"]
        self.y = torch.tensor(frame["label"].to_numpy(), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.ids[i], self.mask[i], self.y[i]


def eval_probs(model, loader):
    model.eval()
    probs, gold = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for ids, mask, y in loader:
            logits = model(ids.to(DEVICE), mask.to(DEVICE))
            probs.append(torch.softmax(logits.float(), -1).cpu())
            gold.extend(y.tolist())
    return torch.cat(probs).numpy(), np.array(gold)


def metrics_from_preds(gold, preds):
    return (accuracy_score(gold, preds), f1_score(gold, preds, average="macro"),
            f1_score(gold, preds, average="weighted"))


def run_stage(model, frame, epochs, lr, class_weights, val_loader, tag, seed):
    g = torch.Generator().manual_seed(seed)
    loader = DataLoader(DS(frame), batch_size=BATCH, shuffle=True, generator=g)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(loader) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(weight=class_weights)
    best = (-1, None)
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot = time.time(), 0.0
        for ids, mask, y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(ids.to(DEVICE), mask.to(DEVICE))
                loss = lossf(logits, y.to(DEVICE))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
        probs, gold = eval_probs(model, val_loader)
        acc, macro, weighted = metrics_from_preds(gold, probs.argmax(-1))
        print(f"[seed{seed} {tag} ep{ep}] loss={tot/len(loader):.4f} "
              f"val acc={acc:.4f} macroF1={macro:.4f} wF1={weighted:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if weighted > best[0]:
            best = (weighted, {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model


val_loader = DataLoader(DS(val), batch_size=64)
test_loader = DataLoader(DS(test), batch_size=64)

counts = stage_a_train["label"].value_counts().reindex(range(7)).fillna(1)
w = (counts.sum() / (7 * counts)).astype(np.float32)
weights_a = torch.tensor(w.to_numpy(), device=DEVICE)

seed_results, test_prob_sum, gold_ref = {}, None, None
for seed in ENSEMBLE_SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)
    print(f"\n================ SEED {seed} ================", flush=True)
    model = AgriDialectClassifier(BACKBONE, num_labels=7).to(DEVICE)
    print(f"=== Stage A (seed {seed}): augmented pool ===", flush=True)
    model = run_stage(model, stage_a_train, epochs=2, lr=3e-5,
                      class_weights=weights_a, val_loader=val_loader,
                      tag="A", seed=seed)
    print(f"=== Stage B (seed {seed}): LLD train only ===", flush=True)
    model = run_stage(model, train_core, epochs=3, lr=1e-5,
                      class_weights=None, val_loader=val_loader,
                      tag="B", seed=seed)
    probs, gold = eval_probs(model, test_loader)
    gold_ref = gold
    acc, macro, weighted = metrics_from_preds(gold, probs.argmax(-1))
    print(f"[seed {seed}] TEST acc={acc:.4f} macroF1={macro:.4f} wF1={weighted:.4f}",
          flush=True)
    seed_results[seed] = {"test_accuracy": float(acc), "test_macro_f1": float(macro),
                          "test_weighted_f1": float(weighted)}
    test_prob_sum = probs if test_prob_sum is None else test_prob_sum + probs
    torch.save(model.state_dict(), OUT_DIR / f"agri_classifier_seed{seed}.pt")
    del model
    torch.cuda.empty_cache()

ens_preds = test_prob_sum.argmax(-1)
acc, macro, weighted = metrics_from_preds(gold_ref, ens_preds)
p, r, f1c, sup = precision_recall_fscore_support(gold_ref, ens_preds,
                                                labels=list(range(7)))
cm = confusion_matrix(gold_ref, ens_preds, labels=list(range(7)))
print(f"\n=== ENSEMBLE (3 seeds, mean softmax) TEST ===")
print(f"accuracy={acc:.4f} macroF1={macro:.4f} weightedF1={weighted:.4f}")
for i, lab in enumerate(DIALECT_LABELS):
    print(f"  {lab}: P={p[i]:.4f} R={r[i]:.4f} F1={f1c[i]:.4f} n={sup[i]}")

tokenizer.save_pretrained(OUT_DIR)
metrics = {
    "ensemble": {"test_accuracy": float(acc), "test_macro_f1": float(macro),
                 "test_weighted_f1": float(weighted)},
    "per_seed": seed_results,
    "per_dialect": {lab: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f1c[i]), "support": int(sup[i])}
                    for i, lab in enumerate(DIALECT_LABELS)},
    "confusion_matrix": cm.tolist(),
    "train_recipe": {
        "augmentation": "BanglaDial(4k cap) + Vashantor(train+valid) + BRC(Rangpur,Barisal) + BD-Dialect clauses + ONUBAD, all dedup'd vs test/val",
        "stages": "A: aug+LLD train 2ep lr3e-5 weighted CE; B: LLD train 3ep lr1e-5",
        "selection": "best val weighted-F1 (10% carve-out of LLD train)",
        "ensemble": f"mean softmax over seeds {ENSEMBLE_SEEDS}",
        "test": "original 30% stratified split, seed 42, untouched",
    },
    "baselines": {"v1_test_accuracy": 0.8158, "v2_test_accuracy": 0.8962},
}
json.dump(metrics, open(OUT_DIR / "metrics.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
pd.DataFrame(cm, index=DIALECT_LABELS, columns=DIALECT_LABELS).to_csv(
    OUT_DIR / "confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", OUT_DIR)
