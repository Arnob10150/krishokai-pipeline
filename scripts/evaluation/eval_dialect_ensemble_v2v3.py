"""
Evaluate dialect-classifier checkpoint ensembles on the untouched test split.

Combos scored (mean softmax):
  - v2 alone (sanity check: must reproduce the recorded 89.62%)
  - v3 seeds alone (sanity check vs v3 metrics.json)
  - v2 + v3 seeds (4 checkpoints)

Runs on CPU on purpose — the GPU is busy with BanglaT5 v3 training.
Same split code as the retrain scripts; test set is never trained on.
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import unicodedata


def NFC(t):
    return unicodedata.normalize("NFC", str(t))


import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.krishokai.dialect_classifier import AgriDialectClassifier, DIALECT_LABELS  # noqa: E402

DEVICE = torch.device("cpu")
MAX_LEN = 128
SEED = 42
BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
V2 = ROOT / "models" / "agri_dialect_classifier_v2" / "agri_classifier.pt"
V3 = ROOT / "models" / "agri_dialect_classifier_v3"
LABEL2ID = {lab: i for i, lab in enumerate(DIALECT_LABELS)}


def has_bengali(t: str) -> bool:
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


def load_lld():
    df = pd.read_excel(ROOT / "data/raw/Datasets/Local Language Dataset.xlsx")
    rows = []
    colmap = {NFC(c).strip(): c for c in df.columns}
    for col in DIALECT_LABELS:
        src = colmap.get(NFC(col).strip())
        if src is None:
            continue
        for txt in df[src].dropna():
            txt = str(txt).strip()
            if has_bengali(txt) and len(txt) >= 3:
                rows.append((txt, LABEL2ID[col]))
    return pd.DataFrame(rows, columns=["text", "label"]).drop_duplicates("text")


lld = load_lld()
_, test = train_test_split(lld, test_size=0.30, stratify=lld["label"],
                           random_state=SEED)
print(f"test n={len(test)}")

tokenizer = AutoTokenizer.from_pretrained(V3)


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


loader = DataLoader(DS(test), batch_size=32)


def probs_for(ckpt_path):
    model = AgriDialectClassifier(BACKBONE, num_labels=7)
    model.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
    model.eval()
    probs, gold = [], []
    t0 = time.time()
    with torch.no_grad():
        for ids, mask, y in loader:
            logits = model(ids, mask)
            probs.append(torch.softmax(logits.float(), -1))
            gold.extend(y.tolist())
    del model
    print(f"  scored {Path(ckpt_path).name} ({time.time()-t0:.0f}s)", flush=True)
    return torch.cat(probs).numpy(), np.array(gold)


ckpts = {"v2": V2}
for s in [42, 7, 2026]:
    ckpts[f"v3_seed{s}"] = V3 / f"agri_classifier_seed{s}.pt"

all_probs, gold = {}, None
for name, path in ckpts.items():
    all_probs[name], gold = probs_for(path)


def report(tag, prob_list):
    preds = np.mean(prob_list, axis=0).argmax(-1)
    acc = accuracy_score(gold, preds)
    macro = f1_score(gold, preds, average="macro")
    weighted = f1_score(gold, preds, average="weighted")
    print(f"{tag}: acc={acc:.4f} macroF1={macro:.4f} wF1={weighted:.4f}")
    return preds, acc, macro, weighted


report("v2 alone (sanity)", [all_probs["v2"]])
report("v3 3-seed (sanity)", [all_probs[f"v3_seed{s}"] for s in [42, 7, 2026]])
preds, acc, macro, weighted = report(
    "v2 + v3 seeds (4 ckpts)",
    [all_probs[n] for n in all_probs])

p, r, f1c, sup = precision_recall_fscore_support(gold, preds, labels=list(range(7)))
cm = confusion_matrix(gold, preds, labels=list(range(7)))
for i, lab in enumerate(DIALECT_LABELS):
    print(f"  {lab}: P={p[i]:.4f} R={r[i]:.4f} F1={f1c[i]:.4f} n={sup[i]}")

json.dump({
    "combo": "v2 + v3_seed42 + v3_seed7 + v3_seed2026, mean softmax",
    "test_accuracy": float(acc), "test_macro_f1": float(macro),
    "test_weighted_f1": float(weighted),
    "per_dialect": {lab: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f1c[i]), "support": int(sup[i])}
                    for i, lab in enumerate(DIALECT_LABELS)},
    "confusion_matrix": cm.tolist(),
    "note": "test = original 30% stratified split seed 42, untouched",
}, open(V3 / "ensemble_with_v2.json", "w", encoding="utf-8"),
    ensure_ascii=False, indent=1)
print("saved ->", V3 / "ensemble_with_v2.json")
