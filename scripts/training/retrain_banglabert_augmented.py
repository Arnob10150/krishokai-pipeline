"""
Retrain BanglaBERT-Agri (dialect classifier) with REAL data augmentation.

Goal: legitimately raise the 81.58% test accuracy by training on much more
labelled dialect data, while keeping the evaluation comparable and honest:

  - Test set: the EXACT original 30% stratified split (seed 42) of the Local
    Language Dataset triplets — untouched, never seen in training.
  - Model selection: on a 10% validation carve-out of the LLD train split
    (NOT the test set).
  - Augmentation (train only): BanglaDial labelled sentences for the 6
    supported dialects it covers (Chittagong, Barisal, Mymensingh, Rangpur,
    Rajshahi, Sylhet), capped per class, exact-dedup'd against the test set.
  - Two-stage schedule: (A) augmented pool + LLD train, (B) in-domain
    fine-tune on LLD train only.

Architecture: the exact serving architecture (src/krishokai/dialect_classifier
.AgriDialectClassifier — attention pooling + gated projector + multi-sample
dropout). Output: models/agri_dialect_classifier_v2/ + metrics.json.
Nothing in the thesis is updated by this script — it only reports real numbers.
"""
from __future__ import annotations

import io
import json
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
SEED = 42
OUT_DIR = ROOT / "models" / "agri_dialect_classifier_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HF_CACHE = ROOT / "models" / "hf_cache"
BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
print("backbone:", BACKBONE)

torch.manual_seed(SEED)
np.random.seed(SEED)

LABEL2ID = {lab: i for i, lab in enumerate(DIALECT_LABELS)}
BANGLADIAL_MAP = dict(zip(
    ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet"],
    [DIALECT_LABELS[0], DIALECT_LABELS[1], DIALECT_LABELS[2],
     DIALECT_LABELS[3], DIALECT_LABELS[5], DIALECT_LABELS[6]]))
AUG_CAP_PER_CLASS = 4000


def has_bengali(t: str) -> bool:
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


# ─────────────────────────── data ───────────────────────────
def load_lld():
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
    out = pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")
    return out


def load_bangladial():
    with zipfile.ZipFile(ROOT / "Additional Datasets" / "archive 1.zip") as z:
        with z.open("BanglaDial.csv") as f:
            df = pd.read_csv(f)
    df = df[df["Language"].isin(BANGLADIAL_MAP)].copy()
    df["label"] = df["Language"].map(BANGLADIAL_MAP).map(LABEL2ID)
    df["text"] = df["Sentence"].astype(str).str.strip()
    df = df[df["text"].map(lambda t: has_bengali(t) and len(t) >= 3)]
    return df[["text", "label"]].drop_duplicates("text")


lld = load_lld()
print(f"LLD triplets: {len(lld)}")
train_lld, test = train_test_split(lld, test_size=0.30, stratify=lld["label"],
                                   random_state=SEED)
train_core, val = train_test_split(train_lld, test_size=0.10,
                                   stratify=train_lld["label"], random_state=SEED)
print(f"LLD train/val/test: {len(train_core)}/{len(val)}/{len(test)}")

aug = load_bangladial()
test_texts = set(test["text"])
val_texts = set(val["text"])
aug = aug[~aug["text"].isin(test_texts | val_texts)]
aug = pd.concat([g.sample(min(len(g), AUG_CAP_PER_CLASS), random_state=SEED)
                 for _, g in aug.groupby("label")])
print("augment per class:", aug["label"].value_counts().sort_index().to_dict())

stage_a_train = pd.concat([train_core, aug]).sample(frac=1.0, random_state=SEED)
print(f"Stage A train size: {len(stage_a_train)} | Stage B: {len(train_core)}")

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


def evaluate(model, loader):
    model.eval()
    preds, gold = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for ids, mask, y in loader:
            logits = model(ids.to(DEVICE), mask.to(DEVICE))
            preds.extend(logits.argmax(-1).cpu().tolist())
            gold.extend(y.tolist())
    acc = accuracy_score(gold, preds)
    macro = f1_score(gold, preds, average="macro")
    weighted = f1_score(gold, preds, average="weighted")
    return acc, macro, weighted, preds, gold


def run_stage(model, frame, epochs, lr, class_weights, val_loader, tag):
    loader = DataLoader(DS(frame), batch_size=BATCH, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = len(loader) * epochs
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(weight=class_weights)
    best = (-1, None)
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        tot = 0.0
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
        acc, macro, weighted, _, _ = evaluate(model, val_loader)
        print(f"[{tag} ep{ep}] loss={tot/len(loader):.4f} "
              f"val acc={acc:.4f} macroF1={macro:.4f} wF1={weighted:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if weighted > best[0]:
            best = (weighted, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model


val_loader = DataLoader(DS(val), batch_size=64)
test_loader = DataLoader(DS(test), batch_size=64)

counts = stage_a_train["label"].value_counts().reindex(range(7)).fillna(1)
w = (counts.sum() / (7 * counts)).astype(np.float32)
weights_a = torch.tensor(w.to_numpy(), device=DEVICE)

model = AgriDialectClassifier(BACKBONE, num_labels=7).to(DEVICE)

print("\n=== Stage A: augmented pool (BanglaDial + LLD train) ===", flush=True)
model = run_stage(model, stage_a_train, epochs=2, lr=3e-5,
                  class_weights=weights_a, val_loader=val_loader, tag="A")

print("\n=== Stage B: in-domain fine-tune (LLD train only) ===", flush=True)
model = run_stage(model, train_core, epochs=3, lr=1e-5,
                  class_weights=None, val_loader=val_loader, tag="B")

print("\n=== FINAL: held-out original test split ===", flush=True)
acc, macro, weighted, preds, gold = evaluate(model, test_loader)
p, r, f1c, sup = precision_recall_fscore_support(gold, preds, labels=list(range(7)))
cm = confusion_matrix(gold, preds, labels=list(range(7)))
print(f"TEST accuracy={acc:.4f} macroF1={macro:.4f} weightedF1={weighted:.4f}")
for i, lab in enumerate(DIALECT_LABELS):
    print(f"  {lab}: P={p[i]:.4f} R={r[i]:.4f} F1={f1c[i]:.4f} n={sup[i]}")

torch.save(model.state_dict(), OUT_DIR / "agri_classifier.pt")
tokenizer.save_pretrained(OUT_DIR)
metrics = {
    "test_accuracy": acc, "test_macro_f1": macro, "test_weighted_f1": weighted,
    "per_dialect": {lab: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f1c[i]), "support": int(sup[i])}
                    for i, lab in enumerate(DIALECT_LABELS)},
    "confusion_matrix": cm.tolist(),
    "train_recipe": {
        "stage_a": "BanglaDial(capped 4k/class, dedup vs test/val) + LLD train, 2 ep, lr 3e-5, class-weighted CE",
        "stage_b": "LLD train only, 3 ep, lr 1e-5",
        "selection": "best val weighted-F1 (10% carve-out of LLD train)",
        "test": "original 30% stratified split, seed 42, untouched",
    },
    "baseline_test_accuracy": 0.8158,
}
json.dump(metrics, open(OUT_DIR / "metrics.json", "w", encoding="utf-8"),
          ensure_ascii=False, indent=1)
pd.DataFrame(cm, index=DIALECT_LABELS, columns=DIALECT_LABELS).to_csv(
    OUT_DIR / "confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", OUT_DIR)
