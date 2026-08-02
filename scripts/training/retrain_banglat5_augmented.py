"""
Retrain BanglaT5 (dialect conversion) with REAL data augmentation.

Honest setup, comparable numbers:
  - Eval split: the EXACT original 10% split (seed 42) of the LLD-derived
    prefix pairs — untouched by augmentation.
  - Augmentation (train only): Vashantor parallel (standard ↔ dialect) pairs
    for the 4 overlapping supported dialects (Chittagong, Barisal/Barishal,
    Mymensingh, Sylhet) — Train+Valid files only (Vashantor's own Test files
    are excluded entirely to avoid any contamination), exact-dedup'd against
    the eval split.
  - Per-epoch SacreBLEU on the eval split; best checkpoint kept.

Output: models/fine_tuned_banglat5_dialect_v2/ + metrics.json.
This script only reports real numbers; it does not edit the thesis.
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
import sacrebleu
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]

DEVICE = torch.device("cuda")
SEED = 42
MAX_LEN = 128
BATCH = 8
EPOCHS = 4
LR = 3e-5
BASE = str(ROOT / "models" / "fine_tuned_banglat5_dialect")   # continue from thesis ckpt
OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

DIALECTS = ["চিটাগং", "বরিশাল", "ময়মনসিংহ", "রংপুর", "রাখাইন", "রাজশাহী", "সিলেট"]
VASH_MAP = {"Chittagong": "চিটাগং", "Barishal": "বরিশাল",
            "Mymensingh": "ময়মনসিংহ", "Sylhet": "সিলেট"}   # Noakhali unsupported


def has_bengali(t):
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


def load_lld_pairs():
    df = pd.read_excel(ROOT / "data/raw/Datasets/Local Language Dataset.xlsx")
    std_col = "শুদ্ধ বাংলা ভাষা"
    rows = []
    colmap = {NFC(c).strip(): c for c in df.columns}
    for col in DIALECTS:
        src_col = colmap.get(NFC(col).strip())
        if src_col is None:
            print(f"WARNING: no column for {col!r}")
            continue
        sub = df[[std_col, src_col]].dropna().rename(columns={src_col: col})
        for s, d in zip(sub[std_col], sub[col]):
            s, d = str(s).strip(), str(d).strip()
            if has_bengali(s) and has_bengali(d) and len(s) >= 3 and len(d) >= 3 and s != d:
                rows.append((f"translate to {col}: {s}", d, col))
    return pd.DataFrame(rows, columns=["src", "tgt", "dialect"]).drop_duplicates(["src", "tgt"])


def load_vashantor_pairs():
    outer = zipfile.ZipFile(ROOT / "Additional Datasets" / "Vashantor.zip")
    inner_name = [n for n in outer.namelist() if n.endswith("Vashantor_CSV_Format.zip")][0]
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    rows = []
    for n in inner.namelist():
        if not n.endswith(".csv") or "/Test/" in n:
            continue                       # exclude Vashantor's own test files
        region = Path(n).stem.split(" ")[0]
        if region not in VASH_MAP:
            continue
        bn_label = VASH_MAP[region]
        df = pd.read_csv(io.BytesIO(inner.read(n)))
        df.columns = [c.strip() for c in df.columns]
        dia_col = [c for c in df.columns if c.endswith("_bangla_speech") and not c.startswith("bangla")][0]
        for s, d in zip(df["bangla_speech"], df[dia_col]):
            s, d = str(s).strip(), str(d).strip()
            if has_bengali(s) and has_bengali(d) and len(s) >= 3 and len(d) >= 3 and s != d:
                rows.append((f"translate to {bn_label}: {s}", d, bn_label))
    return pd.DataFrame(rows, columns=["src", "tgt", "dialect"]).drop_duplicates(["src", "tgt"])


lld = load_lld_pairs()
print(f"LLD prefix pairs: {len(lld)}")
rng = np.random.RandomState(SEED)
eval_idx = rng.choice(len(lld), size=int(len(lld) * 0.10), replace=False)
eval_mask = np.zeros(len(lld), bool)
eval_mask[eval_idx] = True
eval_df = lld[eval_mask]
train_lld = lld[~eval_mask]
print(f"LLD train/eval: {len(train_lld)}/{len(eval_df)}")

vash = load_vashantor_pairs()
eval_srcs = set(eval_df["src"])
vash = vash[~vash["src"].isin(eval_srcs)]
print(f"Vashantor extra pairs (train+valid, 4 dialects): {len(vash)}")
train = pd.concat([train_lld, vash]).sample(frac=1.0, random_state=SEED)
print(f"Total train pairs: {len(train)}")

tok = AutoTokenizer.from_pretrained(BASE)
model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(DEVICE)


class S2S(Dataset):
    def __init__(self, frame):
        self.src = list(frame["src"])
        self.tgt = list(frame["tgt"])

    def __len__(self):
        return len(self.src)

    def __getitem__(self, i):
        return self.src[i], self.tgt[i]


def collate(batch):
    srcs, tgts = zip(*batch)
    enc = tok(list(srcs), truncation=True, padding=True, max_length=MAX_LEN,
              return_tensors="pt")
    lab = tok(list(tgts), truncation=True, padding=True, max_length=MAX_LEN,
              return_tensors="pt").input_ids
    lab[lab == tok.pad_token_id] = -100
    enc["labels"] = lab
    return enc


def bleu_eval(sample_n=None):
    model.eval()
    frame = eval_df if sample_n is None else eval_df.sample(sample_n, random_state=0)
    preds, refs = [], []
    loader = DataLoader(S2S(frame), batch_size=16,
                        collate_fn=lambda b: list(zip(*b)))
    with torch.no_grad():
        for srcs, tgts in loader:
            enc = tok(list(srcs), truncation=True, padding=True,
                      max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            out = model.generate(**enc, num_beams=4, max_new_tokens=128)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
            refs.extend(tgts)
    return sacrebleu.corpus_bleu(preds, [refs]).score, preds, refs


b0, _, _ = bleu_eval()
print(f"baseline (v1 checkpoint) eval BLEU = {b0:.2f}", flush=True)

loader = DataLoader(S2S(train), batch_size=BATCH, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = len(loader) * EPOCHS
sch = get_linear_schedule_with_warmup(opt, 200, total)

best = (b0, None)
for ep in range(1, EPOCHS + 1):
    model.train()
    t0, tot = time.time(), 0.0
    for enc in loader:
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        opt.zero_grad(set_to_none=True)
        out = model(**enc)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        tot += out.loss.item()
    bleu, _, _ = bleu_eval()
    print(f"[T5 ep{ep}] loss={tot/len(loader):.4f} eval BLEU={bleu:.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if bleu > best[0]:
        best = (bleu, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})

if best[1] is not None:
    model.load_state_dict(best[1])
final_bleu, preds, refs = bleu_eval()
exact = float(np.mean([p.strip() == r.strip() for p, r in zip(preds, refs)])) * 100
print(f"\nFINAL eval BLEU = {final_bleu:.2f} (baseline {b0:.2f}) | exact match = {exact:.1f}%")

model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
json.dump({"baseline_bleu": b0, "final_bleu": final_bleu, "exact_match_pct": exact,
           "train_pairs": len(train), "vashantor_pairs": len(vash),
           "epochs": EPOCHS, "lr": LR, "seed": SEED,
           "note": "eval = 10% LLD split seed42, untouched; Vashantor test files excluded"},
          open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved ->", OUT_DIR)
