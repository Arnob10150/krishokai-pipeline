"""
Assemble the MuRIL ensemble from the checkpoints that exp11 saved before the
process ran out of memory on the fourth config. Runs one model at a time in a
fresh process, so nothing accumulates. Protocol unchanged: ensemble size chosen
on validation, TEST scored once.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import (DEVICE, DS, OUT, ROOT, DialectHead, extended_metrics,  # noqa: E402
                            load_splits, run_probs, utf8_stdout)

utf8_stdout()
CEIL = OUT / "ceiling"
BACKBONE = str(ROOT / "models" / "backbones" / "muril")
train_core, val, test, _, _ = load_splits()
tok = AutoTokenizer.from_pretrained(BACKBONE)
val_loader = DataLoader(DS(val, tok, 64), batch_size=128)
test_loader = DataLoader(DS(test, tok, 64), batch_size=128)

ckpts = sorted(CEIL.glob("ckpt_muril_M_*.pt"))
print(f"members found: {[c.name for c in ckpts]}", flush=True)
members = []
for ck in ckpts:
    m = DialectHead(BACKBONE).to(DEVICE)
    m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
    vp, vg, _ = run_probs(m, val_loader)
    tp, tg, _ = run_probs(m, test_loader)
    vwf1 = f1_score(vg, vp.argmax(1), average="weighted")
    members.append({"tag": ck.stem.replace("ckpt_", ""), "val_wf1": float(vwf1),
                    "val_probs": vp, "test_probs": tp})
    print(f"  {ck.stem}: val wF1 {vwf1:.4f}  test acc {(tp.argmax(1) == tg).mean():.4f}", flush=True)
    del m; gc.collect(); torch.cuda.empty_cache()

members.sort(key=lambda r: -r["val_wf1"])
best_k, best_v = 1, -1.0
for k in range(1, len(members) + 1):
    v = f1_score(vg, np.mean([r["val_probs"] for r in members[:k]], 0).argmax(1), average="weighted")
    print(f"  val ensemble top-{k}: wF1={v:.4f}", flush=True)
    if v > best_v:
        best_v, best_k = v, k

tp = np.mean([r["test_probs"] for r in members[:best_k]], 0)
met = extended_metrics(tg, tp)
np.save(CEIL / "muril_ens.test_probs.npy", tp); np.save(CEIL / "muril_ens.test_gold.npy", tg)
json.dump({"members": [r["tag"] for r in members[:best_k]], "ensemble_size": best_k,
           "val_wf1": best_v, "test": met,
           "singles": [{"tag": r["tag"], "val_wf1": r["val_wf1"],
                        "test_acc": float((r["test_probs"].argmax(1) == tg).mean())} for r in members],
           "note": "4th config (M_d) lost to a memory crash at epoch 3; ensemble built from the 3 completed members"},
          open(CEIL / "opt1_muril.json", "w"), indent=1, default=float)
print(f"\nOPTION 1  MuRIL top-{best_k} ensemble: acc {met['accuracy']*100:.2f}%  "
      f"macro-F1 {met['macro_f1']*100:.2f}%  kappa {met['cohen_kappa']:.3f}")
