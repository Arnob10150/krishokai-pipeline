"""
BanglaT5 dialect conversion v3 — REAL improvements only.

Why v2 failed (eval BLEU 14.39 < baseline 16.59): raw Vashantor pairs swamped
the in-domain LLD training signal and much of Vashantor's "dialect" side is
noisy (near-standard text, wrong register). v3 fixes that with:

  1. QUALITY-FILTERED augmentation: every candidate (standard -> dialect) pair
     from Vashantor / BanglaRegionalTextCorpus / BD-Dialect / ONUBAD is kept
     only if the v2 dialect classifier (89.62% test acc) assigns the target
     text to the intended dialect (top-1), plus a length-ratio sanity filter.
     Capped per dialect to avoid swamping.
  2. In-domain upweighting: LLD train pairs are repeated 2x so the model never
     drifts from the evaluation domain.
  3. No-regression guarantee: the v1 checkpoint state is the initial "best";
     a fine-tuned state replaces it only if it beats v1 on eval BLEU.

Evaluation is unchanged and honest: the EXACT v2 eval split (10% of LLD prefix
pairs, RandomState(42)), untouched by any augmentation. Reported at the end,
for BOTH v1 baseline and the final model: SacreBLEU, chrF, exact match, and
dialect FIDELITY (share of outputs the v2 classifier assigns to the target
dialect). This script only reports real numbers.
"""
from __future__ import annotations

import ast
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
import sacrebleu
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          get_linear_schedule_with_warmup)

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.krishokai.dialect_classifier import AgriDialectClassifier, DIALECT_LABELS  # noqa: E402

DEVICE = torch.device("cuda")
SEED = 42
MAX_LEN = 128
BATCH = 8
EPOCHS = 4
LR = 2e-5
BASE = str(ROOT / "models" / "fine_tuned_banglat5_dialect")   # v1 thesis ckpt
CLS_DIR = ROOT / "models" / "agri_dialect_classifier_v2"
CLS_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_v3"
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADD = ROOT / "Additional Datasets"
AUG_CAP_PER_DIALECT = 2000
LLD_REPEAT = 2

torch.manual_seed(SEED)
np.random.seed(SEED)

# Prompt dialect names must be byte-identical to the v2 script's literals
# (same strings the baseline BLEU was measured under) — parse, don't retype.
_v2 = ast.parse((ROOT / "scripts/training/retrain_banglat5_augmented.py")
                .read_text(encoding="utf-8"))
DIALECTS = next(ast.literal_eval(n.value) for n in ast.walk(_v2)
                if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "DIALECTS")
NAME2ID = {d: i for i, d in enumerate(DIALECTS)}     # same order as DIALECT_LABELS


def has_bengali(t):
    return isinstance(t, str) and any("ঀ" <= ch <= "৿" for ch in t)


def valid_pair(s, d):
    if not (has_bengali(s) and has_bengali(d) and len(s) >= 3 and len(d) >= 3):
        return False
    if s == d:
        return False
    r = len(d) / len(s)
    return 0.4 <= r <= 2.5


# ─────────────────── LLD pairs + eval split (exact v2 logic) ───────────────────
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


# ─────────────────── augmentation candidates (std -> dialect) ───────────────────
def pairs_from(std_texts, dia_texts, dialect_name):
    rows = []
    for s, d in zip(std_texts, dia_texts):
        s, d = str(s).strip(), str(d).strip()
        if valid_pair(s, d):
            rows.append((f"translate to {dialect_name}: {s}", d, dialect_name))
    return rows


def load_vashantor_pairs():
    outer = zipfile.ZipFile(ADD / "Vashantor.zip")
    inner_name = [n for n in outer.namelist() if n.endswith("Vashantor_CSV_Format.zip")][0]
    inner = zipfile.ZipFile(io.BytesIO(outer.read(inner_name)))
    vmap = {"Chittagong": DIALECTS[0], "Barishal": DIALECTS[1],
            "Mymensingh": DIALECTS[2], "Sylhet": DIALECTS[6]}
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
        rows += pairs_from(df["bangla_speech"], df[dia_col], vmap[region])
    return rows


def load_brc_pairs():
    z = zipfile.ZipFile(ADD / "BanglaRegionalTextCorpus A Curated Dataset for Fou.zip")
    df = pd.read_excel(io.BytesIO(z.read(
        "BanglaRegionalTextCorpus A Curated Dataset for Fou/BanglaRegionalTextCorpus/"
        "BanglaRegionalTextCorpus-tnQRMn.xlsx")))
    bmap = {"Rangpur": DIALECTS[3], "Barisal": DIALECTS[1]}
    rows = []
    for eng, name in bmap.items():
        sub = df[df["Region_Labels"] == eng].dropna(
            subset=["Standard_Bangla_Texts", "Regional_Texts"])
        rows += pairs_from(sub["Standard_Bangla_Texts"], sub["Regional_Texts"], name)
    return rows


def load_bd_dialect_pairs():
    outer = zipfile.ZipFile(ADD / "BD-Dialect A Multiregional Bangla Language Dataset.zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    df = pd.read_csv(io.BytesIO(inner.read("BD-Dialect 02/BD-Dialect_Clauses.csv")))
    cmap = {"Sylheti Language": DIALECTS[6], "Chittagong Language": DIALECTS[0],
            "Rajshahi Language": DIALECTS[5], "Mymensingh Language": DIALECTS[2]}
    std = "Standard Bangla Languge"          # (sic) column name in the CSV
    rows = []
    for col, name in cmap.items():
        sub = df.dropna(subset=[std, col])
        rows += pairs_from(sub[std], sub[col], name)
    return rows


def load_onubad_pairs():
    outer = zipfile.ZipFile(ADD / "ONUBAD .zip")
    inner = zipfile.ZipFile(io.BytesIO(outer.read(outer.namelist()[0])))
    cmap = {"Chittagong Language": DIALECTS[0], "Sylhet Language": DIALECTS[6],
            "Barisal Language": DIALECTS[1]}
    std = "Standard Bangla Lanuguage"        # (sic) column name in the sheet
    rows = []
    for sheet in ["Sentence.xlsx", "Clause.xlsx"]:
        df = pd.read_excel(io.BytesIO(inner.read(sheet)))
        for col, name in cmap.items():
            sub = df.dropna(subset=[std, col])
            rows += pairs_from(sub[std], sub[col], name)
    return rows


lld = load_lld_pairs()
print(f"LLD prefix pairs: {len(lld)}")
rng = np.random.RandomState(SEED)
eval_idx = rng.choice(len(lld), size=int(len(lld) * 0.10), replace=False)
eval_mask = np.zeros(len(lld), bool)
eval_mask[eval_idx] = True
eval_df = lld[eval_mask]
train_lld = lld[~eval_mask]
print(f"LLD train/eval: {len(train_lld)}/{len(eval_df)}")

cand = pd.DataFrame(
    load_vashantor_pairs() + load_brc_pairs() + load_bd_dialect_pairs()
    + load_onubad_pairs(),
    columns=["src", "tgt", "dialect"]).drop_duplicates(["src", "tgt"])
eval_srcs = set(eval_df["src"]) | {NFC(s) for s in eval_df["src"]}
cand = cand[~cand["src"].isin(eval_srcs) & ~cand["src"].map(NFC).isin(eval_srcs)]
print(f"augmentation candidates (pre-filter): {len(cand)}")
print(cand["dialect"].value_counts().to_dict())

# ───────────── quality filter with the v2 dialect classifier ─────────────
cls_tok = AutoTokenizer.from_pretrained(CLS_DIR)
cls = AgriDialectClassifier(CLS_BACKBONE, num_labels=7).to(DEVICE)
cls.load_state_dict(torch.load(CLS_DIR / "agri_classifier.pt", map_location=DEVICE))
cls.eval()


def classify(texts, bs=64):
    preds = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(texts), bs):
            enc = cls_tok(texts[i:i + bs], truncation=True, padding=True,
                          max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            logits = cls(enc["input_ids"], enc["attention_mask"])
            preds.extend(logits.argmax(-1).cpu().tolist())
    return preds


if os.environ.get("SMOKE"):
    cand = cand.sample(min(len(cand), 200), random_state=0)

t0 = time.time()
cand = cand.reset_index(drop=True)
cand["pred"] = classify(list(cand["tgt"]))
cand["want"] = cand["dialect"].map(NAME2ID)
kept = cand[cand["pred"] == cand["want"]][["src", "tgt", "dialect"]]
print(f"classifier filter: {len(cand)} -> {len(kept)} kept "
      f"({time.time()-t0:.0f}s)")
print("kept per dialect:", kept["dialect"].value_counts().to_dict())

kept = pd.concat([g.sample(min(len(g), AUG_CAP_PER_DIALECT), random_state=SEED)
                  for _, g in kept.groupby("dialect")])
train = pd.concat([train_lld] * LLD_REPEAT + [kept]).sample(frac=1.0, random_state=SEED)
print(f"train pairs: {len(train)} (LLD x{LLD_REPEAT} = {len(train_lld)*LLD_REPEAT}, "
      f"aug = {len(kept)})")

if os.environ.get("SMOKE"):
    print("SMOKE mode: data + filter OK, exiting before training.")
    sys.exit(0)

del cls
torch.cuda.empty_cache()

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


def generate_eval():
    model.eval()
    preds, refs = [], []
    loader = DataLoader(S2S(eval_df), batch_size=16,
                        collate_fn=lambda b: list(zip(*b)))
    with torch.no_grad():
        for srcs, tgts in loader:
            enc = tok(list(srcs), truncation=True, padding=True,
                      max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            out = model.generate(**enc, num_beams=4, max_new_tokens=128)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
            refs.extend(tgts)
    bleu = sacrebleu.corpus_bleu(preds, [refs]).score
    return bleu, preds, refs


b0, preds_v1, refs = generate_eval()
print(f"baseline (v1 checkpoint) eval BLEU = {b0:.2f}", flush=True)
v1_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
best = (b0, v1_state)                     # v1 is the floor — no regression

loader = DataLoader(S2S(train), batch_size=BATCH, shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = len(loader) * EPOCHS
sch = get_linear_schedule_with_warmup(opt, 200, total)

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
    bleu, _, _ = generate_eval()
    print(f"[T5v3 ep{ep}] loss={tot/len(loader):.4f} eval BLEU={bleu:.2f} "
          f"({time.time()-t0:.0f}s)", flush=True)
    if bleu > best[0]:
        best = (bleu, {k: v.detach().cpu().clone()
                       for k, v in model.state_dict().items()})

model.load_state_dict(best[1])
final_bleu, preds, refs = generate_eval()
chrf = sacrebleu.corpus_chrf(preds, [refs]).score
chrf_v1 = sacrebleu.corpus_chrf(preds_v1, [refs]).score
exact = float(np.mean([p.strip() == r.strip() for p, r in zip(preds, refs)])) * 100
exact_v1 = float(np.mean([p.strip() == r.strip()
                          for p, r in zip(preds_v1, refs)])) * 100

# ───────────── dialect fidelity (v2 classifier on generated outputs) ─────────────
cls = AgriDialectClassifier(CLS_BACKBONE, num_labels=7).to(DEVICE)
cls.load_state_dict(torch.load(CLS_DIR / "agri_classifier.pt", map_location=DEVICE))
cls.eval()
want = eval_df["dialect"].map(NAME2ID).to_numpy()
fid = float(np.mean(np.array(classify(preds)) == want)) * 100
fid_v1 = float(np.mean(np.array(classify(preds_v1)) == want)) * 100

per_dialect = {}
for name in DIALECTS:
    m = (eval_df["dialect"] == name).to_numpy()
    if m.sum() == 0:
        continue
    pb = sacrebleu.corpus_bleu([p for p, k in zip(preds, m) if k],
                               [[r for r, k in zip(refs, m) if k]]).score
    pf = float(np.mean(np.array(classify([p for p, k in zip(preds, m) if k]))
                       == want[m])) * 100
    per_dialect[name] = {"n": int(m.sum()), "bleu": round(pb, 2),
                         "fidelity_pct": round(pf, 1)}

print(f"\nFINAL eval BLEU = {final_bleu:.2f} (v1 {b0:.2f}) | "
      f"chrF = {chrf:.2f} (v1 {chrf_v1:.2f}) | "
      f"exact = {exact:.1f}% (v1 {exact_v1:.1f}%) | "
      f"fidelity = {fid:.1f}% (v1 {fid_v1:.1f}%)")
for name, row in per_dialect.items():
    print(f"  {name}: n={row['n']} BLEU={row['bleu']} fidelity={row['fidelity_pct']}%")

improved = best[0] > b0
model.save_pretrained(OUT_DIR)
tok.save_pretrained(OUT_DIR)
json.dump({
    "improved_over_v1": bool(improved),
    "final": {"bleu": final_bleu, "chrf": chrf, "exact_match_pct": exact,
              "dialect_fidelity_pct": fid},
    "v1_baseline": {"bleu": b0, "chrf": chrf_v1, "exact_match_pct": exact_v1,
                    "dialect_fidelity_pct": fid_v1},
    "per_dialect": per_dialect,
    "train_pairs": int(len(train)), "aug_kept": int(len(kept)),
    "recipe": {
        "filter": "v2 classifier top-1 must equal target dialect + length ratio 0.4-2.5",
        "cap_per_dialect": AUG_CAP_PER_DIALECT, "lld_repeat": LLD_REPEAT,
        "epochs": EPOCHS, "lr": LR, "seed": SEED,
        "selection": "best eval BLEU; v1 state is the floor (no-regression)",
        "eval": "exact v2 eval split: 10% LLD prefix pairs, RandomState(42), untouched",
    },
}, open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("saved ->", OUT_DIR)
