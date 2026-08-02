"""
Hyperparameter + decoding search for the 8-class BanglaT5 dialect converter.

Diagnosis behind the search:
  * src/tgt token lengths max at 26/33, yet max_len was 128 and generation used
    max_new_tokens=128 -> ~4x wasted compute in both training and beam search.
    Dropping to 48 buys a much larger budget.
  * The baseline used LR 2e-5, which is low for T5-family fine-tuning (1e-4..3e-4
    is typical). Eval BLEU had nearly flattened (13.89 -> 13.92) while training
    loss was still falling steadily -- the signature of an LR that is too small.

METHODOLOGY (strict):
  * The reported TEST set is the SAME 10% stratified split (seed 42) used by
    retrain_banglat5_8class.py, so 13.92 BLEU stays directly comparable.
  * A separate VAL split is carved out of the remaining 90%. All training-config
    and decoding choices are made on VAL. TEST is decoded exactly once, at the end.
  * Fidelity is judged by the tuned 8-class classifier. No classifier-guided
    reranking is used, so the fidelity number stays an unbiased estimate rather
    than a metric optimised against its own judge.
"""
from __future__ import annotations

import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from src.krishokai.dialect_classifier import AgriDialectClassifier  # noqa: E402
from pooled_8class_data import CLASSES, BENGALI  # noqa: E402

DEVICE = torch.device("cuda")
SEED = 42
MAX_LEN = 48                 # p99 src 20 / tgt 23, max 33 -> zero truncation
GEN_MAX = 48
BASE = str(ROOT / "models" / "fine_tuned_banglat5_dialect")      # v1 checkpoint
CLS_DIR = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
CLS_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_tuned"
OUT_DIR.mkdir(parents=True, exist_ok=True)
NAME2ID = {c: i for i, c in enumerate(CLASSES)}
VAL_SUB = 1200               # per-epoch val subset (speed); full val for selection

CONFIGS = [
    dict(name="T_lr1e4", lr=1e-4, bs=32, epochs=8, warmup=0.06),
    dict(name="T_lr2e4", lr=2e-4, bs=32, epochs=8, warmup=0.06),
    dict(name="T_lr5e5", lr=5e-5, bs=32, epochs=8, warmup=0.06),
]

# ── rebuild the exact parallel-pair set from the training script ──
_src = (ROOT / "scripts/training/retrain_banglat5_8class.py").read_text(encoding="utf-8")
_head = _src.split("allp = build()")[0]
# Drop the module's stdout re-wrap: re-assigning sys.stdout here lets the previous
# TextIOWrapper be GC'd, which closes the shared buffer and breaks all later prints.
_head = "\n".join(l for l in _head.splitlines() if not l.strip().startswith("sys.stdout ="))
_g = {"__file__": str(ROOT / "scripts/training/retrain_banglat5_8class.py"), "__name__": "_bt5"}
exec(compile(_head, "build", "exec"), _g)
allp = _g["build"]()
train_all, test = train_test_split(allp, test_size=0.10, stratify=allp["dialect"],
                                   random_state=SEED)          # test == reported split
train_core, val = train_test_split(train_all, test_size=0.10, stratify=train_all["dialect"],
                                   random_state=SEED)
print(f"pairs {len(allp)} | train {len(train_core)} / val {len(val)} / test {len(test)}", flush=True)
val_small = val.sample(min(VAL_SUB, len(val)), random_state=0)

tok = AutoTokenizer.from_pretrained(BASE)


class S2S(Dataset):
    def __init__(self, f):
        self.src, self.tgt = list(f["src"]), list(f["tgt"])

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def collate(b):
    s, t = zip(*b)
    enc = tok(list(s), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt")
    lab = tok(list(t), truncation=True, padding=True, max_length=MAX_LEN, return_tensors="pt").input_ids
    lab[lab == tok.pad_token_id] = -100
    enc["labels"] = lab
    return enc


def generate(model, frame, beams=4, lp=1.0, bs=96):
    model.eval()
    preds, refs, dia = [], list(frame["tgt"]), list(frame["dialect"])
    srcs = list(frame["src"])
    with torch.no_grad():
        for i in range(0, len(srcs), bs):
            enc = tok(srcs[i:i + bs], truncation=True, padding=True,
                      max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            out = model.generate(**enc, num_beams=beams, length_penalty=lp,
                                 max_new_tokens=GEN_MAX, early_stopping=True)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
    return preds, refs, dia


def run(cfg):
    torch.manual_seed(SEED); np.random.seed(SEED)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(DEVICE)
    loader = DataLoader(S2S(train_core), batch_size=cfg["bs"], shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total = len(loader) * cfg["epochs"]
    sch = get_linear_schedule_with_warmup(opt, int(total * cfg["warmup"]), total)
    best = (-1.0, None, 0)
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for enc in loader:
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            opt.zero_grad(set_to_none=True)
            out = model(**enc)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); tot += out.loss.item()
        p, r, _ = generate(model, val_small)
        bleu = sacrebleu.corpus_bleu(p, [r]).score
        star = ""
        if bleu > best[0]:
            best = (bleu, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
            star = " *"
        print(f"  [{cfg['name']} ep{ep:02d}] loss={tot/len(loader):.4f} "
              f"valBLEU={bleu:.2f} ({time.time()-t0:.0f}s){star}", flush=True)
    model.load_state_dict(best[1])
    torch.save(best[1], OUT_DIR / f"state_{cfg['name']}.pt")
    p, r, _ = generate(model, val)
    full = sacrebleu.corpus_bleu(p, [r]).score
    print(f"  {cfg['name']}: full-val BLEU={full:.2f} (best ep {best[2]})", flush=True)
    del model; torch.cuda.empty_cache()
    return {"cfg": cfg, "val_bleu": full, "best_epoch": best[2]}


results = [run(c) for c in CONFIGS]
results.sort(key=lambda r: r["val_bleu"], reverse=True)
print("\n=== VAL leaderboard (BLEU) ===", flush=True)
for r in results:
    print(f"  {r['cfg']['name']:10s} lr={r['cfg']['lr']:.0e} val BLEU={r['val_bleu']:.2f} (ep {r['best_epoch']})")

# ── decoding sweep on VAL with the winning checkpoint ──
win = results[0]["cfg"]["name"]
model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(DEVICE)
model.load_state_dict(torch.load(OUT_DIR / f"state_{win}.pt", map_location=DEVICE))
print(f"\n=== decoding sweep on VAL ({win}) ===", flush=True)
best_dec, best_db = (4, 1.0), -1.0
for beams in (1, 4, 8):
    for lp in (0.6, 1.0, 1.4):
        if beams == 1 and lp != 1.0:
            continue
        p, r, _ = generate(model, val_small, beams=beams, lp=lp)
        b = sacrebleu.corpus_bleu(p, [r]).score
        print(f"  beams={beams} lp={lp}: valBLEU={b:.2f}", flush=True)
        if b > best_db:
            best_db, best_dec = b, (beams, lp)
print(f"selected decoding: beams={best_dec[0]} length_penalty={best_dec[1]}", flush=True)

# ── single TEST evaluation ──
preds, refs, dia = generate(model, test, beams=best_dec[0], lp=best_dec[1])
final_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
chrf = sacrebleu.corpus_chrf(preds, [refs]).score

cls_tok = AutoTokenizer.from_pretrained(CLS_DIR)
# use exactly the deployed judge: the val-selected top-3 ensemble, in leaderboard order
_cm = json.loads((CLS_DIR / "metrics.json").read_text(encoding="utf-8"))
_topk = 3 if _cm["selected"].startswith("ensemble_top") else 1
if _cm["selected"].startswith("ensemble_top"):
    _topk = int(_cm["selected"].rsplit("top", 1)[1])
CKPTS = [CLS_DIR / f"ckpt_{e['name']}.pt" for e in _cm["leaderboard"][:_topk]]
print("fidelity judge:", [c.name for c in CKPTS], flush=True)


def classify(texts, bs=128):
    ckpts = CKPTS
    probs = None
    for ck in ckpts:
        m = AgriDialectClassifier(CLS_BACKBONE, num_labels=len(CLASSES)).to(DEVICE)
        m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
        ps = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(texts), bs):
                enc = cls_tok(texts[i:i + bs], truncation=True, padding=True,
                              max_length=64, return_tensors="pt").to(DEVICE)
                ps.append(torch.softmax(m(enc["input_ids"], enc["attention_mask"]).float(), -1).cpu())
        p = torch.cat(ps).numpy()
        probs = p if probs is None else probs + p
        del m; torch.cuda.empty_cache()
    return probs.argmax(-1)

pred_ids = classify(preds)
want = np.array([NAME2ID[d] for d in dia])
fid = float((pred_ids == want).mean()) * 100
outcm = confusion_matrix(want, pred_ids, labels=list(range(len(CLASSES))))

per = {}
for c in CLASSES:
    idx = [i for i, d in enumerate(dia) if d == c]
    if not idx:
        continue
    pb = sacrebleu.corpus_bleu([preds[i] for i in idx], [[refs[i] for i in idx]]).score
    pf = float(np.mean([pred_ids[i] == NAME2ID[c] for i in idx])) * 100
    per[c] = {"n": len(idx), "bleu": round(pb, 2), "fidelity_pct": round(pf, 1)}

print(f"\n=== TEST (evaluated once) ===")
print(f"  baseline (lr2e-5, len128, beam4): BLEU 13.92  fidelity 51.9%")
print(f"  tuned  : BLEU {final_bleu:.2f}  chrF {chrf:.2f}  fidelity {fid:.1f}%")
for c, r in per.items():
    print(f"    {c:11s} n={r['n']} BLEU={r['bleu']} fidelity={r['fidelity_pct']}%")

model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
json.dump({"classes": CLASSES, "final_bleu": final_bleu, "chrf": chrf,
           "dialect_fidelity_pct": fid, "per_dialect": per,
           "baseline_bleu": 13.92, "baseline_fidelity_pct": 51.9,
           "decoding": {"num_beams": best_dec[0], "length_penalty": best_dec[1]},
           "winning_config": results[0]["cfg"], "max_len": MAX_LEN,
           "leaderboard": [{"name": r["cfg"]["name"], "lr": r["cfg"]["lr"],
                            "val_bleu": r["val_bleu"], "best_epoch": r["best_epoch"]}
                           for r in results],
           "train_pairs": int(len(train_core)), "val_pairs": int(len(val)),
           "eval_pairs": int(len(test)),
           "output_confusion_matrix": outcm.tolist(),
           "method": "config+decoding selected on val; test decoded once; fidelity judged by tuned classifier (no reranking)"},
          open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(outcm, index=CLASSES, columns=CLASSES).to_csv(
    OUT_DIR / "output_confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", OUT_DIR)
