"""
BanglaBERT-Agri dialect classifier — pooled 8-class benchmark (v4).

Rakhine dropped (185 samples, single source); Noakhali and Khulna added. Because
those two are absent from the LLD, this is a pooled benchmark over all six
dialect corpora (see pooled_8class_data.py), globally deduplicated.

Honest evaluation: stratified 30% test split (seed 42), never trained on, never
used for selection. Model selection = best val weighted-F1 on a 12% carve-out of
the train split. Class-weighted cross-entropy handles the residual imbalance.
Same serving architecture (AgriDialectClassifier). Reports real numbers only.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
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
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from src.krishokai.dialect_classifier import AgriDialectClassifier  # noqa: E402
from pooled_8class_data import CLASSES, split, SEED  # noqa: E402

DEVICE = torch.device("cuda")
MAX_LEN = 128
BATCH = 16
EPOCHS = 4
LR = 3e-5
OUT_DIR = ROOT / "models" / "agri_dialect_classifier_8class"
OUT_DIR.mkdir(parents=True, exist_ok=True)
BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
print("backbone:", BACKBONE)

torch.manual_seed(SEED)
np.random.seed(SEED)

train_full, test, frame, n_ambig = split()
train_core, val = train_test_split(train_full, test_size=0.12,
                                   stratify=train_full["label"], random_state=SEED)
print(f"pooled {len(frame)} (dropped {n_ambig} ambiguous) | "
      f"train {len(train_core)} / val {len(val)} / test {len(test)}")
for c in CLASSES:
    print(f"  {c:11s} test n={(test['dialect']==c).sum()}")

tokenizer = AutoTokenizer.from_pretrained(BACKBONE)


class DS(Dataset):
    def __init__(self, f):
        enc = tokenizer(list(f["text"]), truncation=True, padding="max_length",
                        max_length=MAX_LEN, return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(f["label"].to_numpy(), dtype=torch.long)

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
    return (accuracy_score(gold, preds), f1_score(gold, preds, average="macro"),
            f1_score(gold, preds, average="weighted"), preds, gold)


val_loader = DataLoader(DS(val), batch_size=64)
test_loader = DataLoader(DS(test), batch_size=64)

n = len(CLASSES)
counts = train_core["label"].value_counts().reindex(range(n)).fillna(1)
w = (counts.sum() / (n * counts)).astype(np.float32)
weights = torch.tensor(w.to_numpy(), device=DEVICE)

model = AgriDialectClassifier(BACKBONE, num_labels=n).to(DEVICE)
loader = DataLoader(DS(train_core), batch_size=BATCH, shuffle=True)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = len(loader) * EPOCHS
sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
scaler = torch.amp.GradScaler("cuda")
lossf = nn.CrossEntropyLoss(weight=weights)

best = (-1.0, None)
for ep in range(1, EPOCHS + 1):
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
    acc, macro, wf1, _, _ = evaluate(model, val_loader)
    print(f"[ep{ep}] loss={tot/len(loader):.4f} val acc={acc:.4f} "
          f"macroF1={macro:.4f} wF1={wf1:.4f} ({time.time()-t0:.0f}s)", flush=True)
    if wf1 > best[0]:
        best = (wf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

model.load_state_dict(best[1])
acc, macro, wf1, preds, gold = evaluate(model, test_loader)
p, r, f1c, sup = precision_recall_fscore_support(gold, preds, labels=list(range(n)))
cm = confusion_matrix(gold, preds, labels=list(range(n)))
print(f"\n=== TEST (8-class pooled) acc={acc:.4f} macroF1={macro:.4f} wF1={wf1:.4f} ===")
for i, c in enumerate(CLASSES):
    print(f"  {c:11s} P={p[i]:.4f} R={r[i]:.4f} F1={f1c[i]:.4f} n={sup[i]}")

torch.save(model.state_dict(), OUT_DIR / "agri_classifier.pt")
tokenizer.save_pretrained(OUT_DIR)
json.dump({
    "classes": CLASSES,
    "test_accuracy": float(acc), "test_macro_f1": float(macro),
    "test_weighted_f1": float(wf1),
    "per_dialect": {c: {"precision": float(p[i]), "recall": float(r[i]),
                        "f1": float(f1c[i]), "support": int(sup[i])}
                    for i, c in enumerate(CLASSES)},
    "confusion_matrix": cm.tolist(),
    "pooled_total": int(len(frame)), "dropped_ambiguous": int(n_ambig),
    "recipe": "pooled 6 corpora, global dedup, stratified 70/30 seed42, class-weighted CE, best val wF1",
    "note": "Rakhine removed; Noakhali + Khulna added. Khulna is single-source (BRC).",
}, open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
    OUT_DIR / "confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", OUT_DIR)
