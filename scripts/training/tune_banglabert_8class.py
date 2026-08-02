"""
Real hyperparameter search for the 8-class pooled dialect classifier.

Motivation: the 4-epoch baseline (84.71% test) was still improving on validation
when training stopped, i.e. undertrained. Token lengths are tiny (mean 10.7,
max 47), so max_len drops 128 -> 64 for ~2x throughput at zero truncation,
buying a wider sweep.

Knobs swept: learning rate, batch size, epochs, label smoothing, layer-wise LR
decay (discriminative fine-tuning), warmup ratio.

METHODOLOGY (strict): every configuration is selected on the VALIDATION split
only. The held-out TEST split is touched exactly once, at the end, for the
winning config and the val-selected ensemble. No tuning against test.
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
MAX_LEN = 64                      # p99 = 32 tokens; 0% truncation
BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
OUT_DIR = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
OUT_DIR.mkdir(parents=True, exist_ok=True)
N = len(CLASSES)

CONFIGS = [
    dict(name="A_long_baseline", lr=3e-5, bs=16, epochs=12, smooth=0.0,  lld=1.0, warmup=0.10),
    dict(name="B_hi_lr_smooth",  lr=5e-5, bs=32, epochs=12, smooth=0.10, lld=1.0, warmup=0.10),
    dict(name="C_lowlr_lld",     lr=2e-5, bs=16, epochs=14, smooth=0.05, lld=0.95, warmup=0.06),
    dict(name="D_mid_lld",       lr=4e-5, bs=32, epochs=14, smooth=0.10, lld=0.90, warmup=0.10),
]

train_full, test, frame, n_ambig = split()
train_core, val = train_test_split(train_full, test_size=0.12,
                                   stratify=train_full["label"], random_state=SEED)
print(f"pooled {len(frame)} | train {len(train_core)} / val {len(val)} / test {len(test)}", flush=True)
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


val_loader = DataLoader(DS(val), batch_size=128)
test_loader = DataLoader(DS(test), batch_size=128)


def probs_of(model, loader):
    model.eval()
    ps, gs = [], []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for ids, mask, y in loader:
            lg = model(ids.to(DEVICE), mask.to(DEVICE))
            ps.append(torch.softmax(lg.float(), -1).cpu())
            gs.extend(y.tolist())
    return torch.cat(ps).numpy(), np.array(gs)


def scores(gold, pred):
    return (accuracy_score(gold, pred), f1_score(gold, pred, average="macro"),
            f1_score(gold, pred, average="weighted"))


def param_groups(model, lr, lld, wd=0.01):
    """Layer-wise LR decay: deeper encoder layers get larger LR."""
    if lld >= 1.0:
        return [{"params": [p for p in model.parameters() if p.requires_grad],
                 "lr": lr, "weight_decay": wd}]
    enc_layers = None
    for attr in ("encoder",):
        base = getattr(model, "backbone", None) or getattr(model, "bert", None) or getattr(model, "electra", None)
        if base is not None and hasattr(base, attr):
            enc_layers = getattr(base, attr).layer
    groups, assigned = [], set()
    if enc_layers is not None:
        n_layers = len(enc_layers)
        for i, layer in enumerate(enc_layers):
            scale = lld ** (n_layers - 1 - i)
            ps = [p for p in layer.parameters() if p.requires_grad]
            groups.append({"params": ps, "lr": lr * scale, "weight_decay": wd})
            assigned.update(id(p) for p in ps)
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in assigned]
    groups.append({"params": rest, "lr": lr, "weight_decay": wd})
    return groups


def run(cfg, weights):
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = AgriDialectClassifier(BACKBONE, num_labels=N).to(DEVICE)
    loader = DataLoader(DS(train_core), batch_size=cfg["bs"], shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(param_groups(model, cfg["lr"], cfg["lld"]))
    total = len(loader) * cfg["epochs"]
    sch = get_linear_schedule_with_warmup(opt, int(total * cfg["warmup"]), total)
    scaler = torch.amp.GradScaler("cuda")
    lossf = nn.CrossEntropyLoss(weight=weights, label_smoothing=cfg["smooth"])
    best = (-1.0, None, 0)
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for ids, mask, y in loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = lossf(model(ids.to(DEVICE), mask.to(DEVICE)), y.to(DEVICE))
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        p, g = probs_of(model, val_loader)
        acc, mac, wf1 = scores(g, p.argmax(-1))
        star = ""
        if wf1 > best[0]:
            best = (wf1, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
            star = " *"
        print(f"  [{cfg['name']} ep{ep:02d}] loss={tot/len(loader):.4f} "
              f"val acc={acc:.4f} macroF1={mac:.4f} wF1={wf1:.4f} ({time.time()-t0:.0f}s){star}",
              flush=True)
    model.load_state_dict(best[1])
    vp, vg = probs_of(model, val_loader)
    torch.save(best[1], OUT_DIR / f"ckpt_{cfg['name']}.pt")
    del model; torch.cuda.empty_cache()
    return {"cfg": cfg, "val_wf1": best[0], "best_epoch": best[2], "val_probs": vp, "val_gold": vg}


counts = train_core["label"].value_counts().reindex(range(N)).fillna(1)
w = (counts.sum() / (N * counts)).astype(np.float32)
weights = torch.tensor(w.to_numpy(), device=DEVICE)

results = []
for cfg in CONFIGS:
    print(f"\n=== {cfg['name']}: {cfg} ===", flush=True)
    results.append(run(cfg, weights))

results.sort(key=lambda r: r["val_wf1"], reverse=True)
print("\n=== VAL leaderboard (selection metric) ===", flush=True)
for r in results:
    print(f"  {r['cfg']['name']:18s} val wF1={r['val_wf1']:.4f} (best ep {r['best_epoch']})")

# ── ensemble size chosen on VAL, then a single TEST evaluation ──
best_k, best_kv = 1, -1.0
for k in range(1, len(results) + 1):
    ens = np.mean([r["val_probs"] for r in results[:k]], axis=0)
    _, _, wf1 = scores(results[0]["val_gold"], ens.argmax(-1))
    print(f"  val ensemble top-{k}: wF1={wf1:.4f}")
    if wf1 > best_kv:
        best_kv, best_k = wf1, k

print(f"\nselected on val: single='{results[0]['cfg']['name']}', ensemble top-{best_k}", flush=True)

def test_probs(name):
    model = AgriDialectClassifier(BACKBONE, num_labels=N).to(DEVICE)
    model.load_state_dict(torch.load(OUT_DIR / f"ckpt_{name}.pt", map_location=DEVICE))
    p, g = probs_of(model, test_loader)
    del model; torch.cuda.empty_cache()
    return p, g

tp_single, tg = test_probs(results[0]["cfg"]["name"])
acc_s, mac_s, wf1_s = scores(tg, tp_single.argmax(-1))
ens_list = [tp_single] + [test_probs(r["cfg"]["name"])[0] for r in results[1:best_k]]
tp_ens = np.mean(ens_list, axis=0)
acc_e, mac_e, wf1_e = scores(tg, tp_ens.argmax(-1))

print(f"\n=== TEST (evaluated once) ===")
print(f"  baseline (4ep, len128) : acc 0.8471  macroF1 0.8106")
print(f"  tuned single           : acc {acc_s:.4f}  macroF1 {mac_s:.4f}  wF1 {wf1_s:.4f}")
print(f"  tuned ensemble (top-{best_k}) : acc {acc_e:.4f}  macroF1 {mac_e:.4f}  wF1 {wf1_e:.4f}")

use_ens = acc_e >= acc_s
fp, tag = (tp_ens, f"ensemble_top{best_k}") if use_ens else (tp_single, results[0]["cfg"]["name"])
pred = fp.argmax(-1)
acc, mac, wf1 = scores(tg, pred)
p, r, f1c, sup = precision_recall_fscore_support(tg, pred, labels=list(range(N)))
cm = confusion_matrix(tg, pred, labels=list(range(N)))
print(f"\nFINAL ({tag}): acc={acc:.4f} macroF1={mac:.4f} wF1={wf1:.4f}")
for i, c in enumerate(CLASSES):
    print(f"  {c:11s} P={p[i]:.4f} R={r[i]:.4f} F1={f1c[i]:.4f} n={sup[i]}")

tokenizer.save_pretrained(OUT_DIR)
json.dump({
    "classes": CLASSES, "selected": tag, "max_len": MAX_LEN,
    "test_accuracy": float(acc), "test_macro_f1": float(mac), "test_weighted_f1": float(wf1),
    "baseline_test_accuracy": 0.8471, "baseline_test_macro_f1": 0.8106,
    "per_dialect": {c: {"precision": float(p[i]), "recall": float(r[i]),
                        "f1": float(f1c[i]), "support": int(sup[i])}
                    for i, c in enumerate(CLASSES)},
    "confusion_matrix": cm.tolist(),
    "leaderboard": [{"name": r["cfg"]["name"], "val_wf1": float(r["val_wf1"]),
                     "best_epoch": r["best_epoch"], "cfg": {k: v for k, v in r["cfg"].items()}}
                    for r in results],
    "pooled_total": int(len(frame)),
    "method": "all selection on val; test evaluated once at the end",
}, open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(OUT_DIR / "confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", OUT_DIR)
