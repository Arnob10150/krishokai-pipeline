"""
Review revision (Q1-003): BanglaT5 dialect converter retrained cleanly.

Differences from the reported converter:
  * starts from the public csebuetnlp/banglat5 weights (not the earlier v1
    checkpoint, which had seen pairs that later fell into the test split);
  * the split is by standard-Bengali SOURCE sentence (GroupShuffleSplit), so no
    test source sentence occurs in training or validation;
  * checkpoint (early stopping on validation SacreBLEU) and decoding (beam x
    length penalty grid) are selected on validation only; TEST is decoded once.

Writes models/fine_tuned_banglat5_dialect_clean/ and outputs/kbs/review/t5_clean_*.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import OUT, utf8_stdout  # noqa: E402

utf8_stdout()
# Reuse the reported converter's pair builder, tokenisation and generation code verbatim.
_src = (ROOT / "scripts/training/tune_banglat5_8class.py").read_text(encoding="utf-8")
_head = _src.split("results = [run(c) for c in CONFIGS]")[0]
_head = "\n".join(l for l in _head.splitlines() if not l.strip().startswith("sys.stdout ="))
S1: dict = {"__file__": str(ROOT / "scripts/training/tune_banglat5_8class.py"), "__name__": "_s1setup"}
exec(compile(_head, "s1setup", "exec"), S1)
DEVICE, CLASSES, S2S, collate, generate = S1["DEVICE"], S1["CLASSES"], S1["S2S"], S1["collate"], S1["generate"]

PRETRAINED = str(ROOT / "models" / "backbones" / "banglat5")   # public csebuetnlp/banglat5 weights
# the local converter's tokenizer is BanglaT5's; check it matches the public model's vocabulary
from transformers import AutoConfig  # noqa: E402
assert AutoConfig.from_pretrained(PRETRAINED).vocab_size == AutoConfig.from_pretrained(S1["BASE"]).vocab_size
SEED = 42
CFG = dict(lr=3e-4, bs=32, max_epochs=30, patience=4, warmup=0.06)
OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_clean"
RDIR = OUT / "review"
RDIR.mkdir(parents=True, exist_ok=True)

allp = S1["allp"].reset_index(drop=True)
allp["source"] = allp["src"].str.split(": ", n=1).str[1]
gss = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
tr_idx, te_idx = next(gss.split(allp, groups=allp["source"]))
train_all, test = allp.iloc[tr_idx], allp.iloc[te_idx]
gss2 = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=SEED)
c_idx, v_idx = next(gss2.split(train_all, groups=train_all["source"]))
train_core, val = train_all.iloc[c_idx], train_all.iloc[v_idx]
assert not set(test["source"]) & set(train_all["source"])
assert not set(val["source"]) & set(train_core["source"])
val_small = val.sample(min(1200, len(val)), random_state=0)
counts = {d: {"train": int((train_core.dialect == d).sum()), "val": int((val.dialect == d).sum()),
              "test": int((test.dialect == d).sum())} for d in CLASSES}
print(f"pairs {len(allp)} | train {len(train_core)} / val {len(val)} / test {len(test)}", flush=True)
print(json.dumps(counts), flush=True)


def bleu(p, r):
    return sacrebleu.corpus_bleu(p, [r]).score


torch.manual_seed(SEED); np.random.seed(SEED)
model = AutoModelForSeq2SeqLM.from_pretrained(PRETRAINED).to(DEVICE)
loader = DataLoader(S2S(train_core), batch_size=CFG["bs"], shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.01)
total = len(loader) * CFG["max_epochs"]
sch = get_linear_schedule_with_warmup(opt, int(total * CFG["warmup"]), total)
best, best_ep, bad, hist = -1.0, 0, 0, []
OUT_DIR.mkdir(parents=True, exist_ok=True)
for ep in range(1, CFG["max_epochs"] + 1):
    model.train(); t0 = time.time(); tot = 0.0
    for enc in loader:
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        opt.zero_grad(set_to_none=True)
        out = model(**enc)
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sch.step(); tot += out.loss.item()
    p, r, _ = generate(model, val_small)
    vb = bleu(p, r)
    hist.append(dict(epoch=ep, train_loss=tot / len(loader), val_bleu=vb, secs=time.time() - t0))
    star = ""
    if vb > best:
        best, best_ep, bad = vb, ep, 0
        model.save_pretrained(OUT_DIR); S1["tok"].save_pretrained(OUT_DIR); star = " *"
    else:
        bad += 1
    print(f"  ep{ep} loss={tot/len(loader):.4f} valBLEU={vb:.2f} ({time.time()-t0:.0f}s){star}", flush=True)
    json.dump(hist, open(RDIR / "t5_clean_history.json", "w"), indent=1)
    if bad >= CFG["patience"]:
        break

model = AutoModelForSeq2SeqLM.from_pretrained(OUT_DIR).to(DEVICE)
grid = {}
for beams in (4, 8):
    for lp in (0.6, 1.0):
        p, r, _ = generate(model, val, beams=beams, lp=lp)
        grid[f"{beams}|{lp}"] = bleu(p, r)
        print(f"  val beams={beams} lp={lp}: BLEU {grid[f'{beams}|{lp}']:.2f}", flush=True)
beams, lp = max(grid, key=grid.get).split("|")
beams, lp = int(beams), float(lp)

preds, refs, dia = generate(model, test, beams=beams, lp=lp)        # TEST, once
res = dict(split="group-by-source 90/10, then 90/10", counts=counts, best_epoch=best_ep,
           decoding=dict(beams=beams, length_penalty=lp), val_grid=grid,
           test=dict(bleu=bleu(preds, refs), chrf=sacrebleu.corpus_chrf(preds, [refs]).score,
                     exact=float(np.mean([a.strip() == b.strip() for a, b in zip(preds, refs)]) * 100)),
           per_dialect={d: bleu([p for p, x in zip(preds, dia) if x == d], [t for t, x in zip(refs, dia) if x == d])
                        for d in CLASSES})
pd.DataFrame(dict(source=test["source"].values, dialect=dia, ref=refs, pred=preds)).to_csv(
    RDIR / "t5_clean_test_predictions.csv", index=False, encoding="utf-8")
json.dump(res, open(RDIR / "t5_clean_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps(res["test"]), flush=True)
