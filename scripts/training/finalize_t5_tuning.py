"""
Finalize the BanglaT5 tuning run without retraining.

Stage 1 trained all three configs and saved their state dicts, but crashed in the
final fidelity step: the T5 model was still resident when the classifier
checkpoints were loaded, exhausting the Windows paging file. This script does the
remaining work in a fresh process and, critically, releases T5 before any
classifier is loaded, then loads the ensemble members one at a time.

Protocol is unchanged: the winning config and decoding settings were selected on
VAL during stage 1; here TEST is decoded exactly once and scored.

Usage:  python scripts/training/finalize_t5_tuning.py [state_name] [beams] [lp]
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
from sklearn.metrics import confusion_matrix
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "training"))

STATE_NAME = sys.argv[1] if len(sys.argv) > 1 else "T_lr2e4"
BEAMS = int(sys.argv[2]) if len(sys.argv) > 2 else 8
LP = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6

# reuse the stage-1 setup (split, tokenizer, generate) without re-running training
_s1 = (ROOT / "scripts/training/tune_banglat5_8class.py").read_text(encoding="utf-8")
_head = _s1.split("results = [run(c) for c in CONFIGS]")[0]
_head = "\n".join(l for l in _head.splitlines() if not l.strip().startswith("sys.stdout ="))
NS: dict = {"__file__": str(ROOT / "scripts/training/tune_banglat5_8class.py"),
            "__name__": "_s1setup"}
exec(compile(_head, "s1setup", "exec"), NS)

DEVICE, CLASSES, NAME2ID = NS["DEVICE"], NS["CLASSES"], NS["NAME2ID"]
tok, generate, test = NS["tok"], NS["generate"], NS["test"]
TUNED = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_tuned"
print(f"finalizing '{STATE_NAME}' | beams={BEAMS} lp={LP} | test={len(test)}", flush=True)

# ── 1) decode TEST, then release T5 completely ──
model = AutoModelForSeq2SeqLM.from_pretrained(NS["BASE"]).to(DEVICE)
model.load_state_dict(torch.load(TUNED / f"state_{STATE_NAME}.pt", map_location=DEVICE))
preds, refs, dia = generate(model, test, beams=BEAMS, lp=LP)
model.save_pretrained(TUNED); tok.save_pretrained(TUNED)
(TUNED / "test_predictions.json").write_text(
    json.dumps({"preds": preds, "refs": refs, "dialect": dia}, ensure_ascii=False), encoding="utf-8")
del model
gc.collect(); torch.cuda.empty_cache()
print("T5 released; decoded and cached predictions", flush=True)

final_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
chrf = sacrebleu.corpus_chrf(preds, [refs]).score

# ── 2) fidelity via the deployed top-3 ensemble, one checkpoint at a time ──
from src.krishokai.dialect_classifier import AgriDialectClassifier  # noqa: E402

CLS_DIR = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
CLS_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
cm = json.loads((CLS_DIR / "metrics.json").read_text(encoding="utf-8"))
topk = int(cm["selected"].rsplit("top", 1)[1]) if cm["selected"].startswith("ensemble_top") else 1
ckpts = [CLS_DIR / f"ckpt_{e['name']}.pt" for e in cm["leaderboard"][:topk]]
print("fidelity judge:", [c.name for c in ckpts], flush=True)
cls_tok = AutoTokenizer.from_pretrained(CLS_DIR)

probs = None
for ck in ckpts:
    m = AgriDialectClassifier(CLS_BACKBONE, num_labels=len(CLASSES)).to(DEVICE)
    m.load_state_dict(torch.load(ck, map_location=DEVICE)); m.eval()
    ps = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(preds), 128):
            enc = cls_tok(preds[i:i + 128], truncation=True, padding=True,
                          max_length=64, return_tensors="pt").to(DEVICE)
            ps.append(torch.softmax(m(enc["input_ids"], enc["attention_mask"]).float(), -1).cpu())
    p = torch.cat(ps).numpy()
    probs = p if probs is None else probs + p
    del m, ps
    gc.collect(); torch.cuda.empty_cache()
    print(f"  scored with {ck.name}", flush=True)

pred_ids = probs.argmax(-1)
want = np.array([NAME2ID[d] for d in dia])
fid = float((pred_ids == want).mean()) * 100
outcm = confusion_matrix(want, pred_ids, labels=list(range(len(CLASSES))))

per = {}
for c in CLASSES:
    idx = [i for i, d in enumerate(dia) if d == c]
    if not idx:
        continue
    per[c] = {"n": len(idx),
              "bleu": round(sacrebleu.corpus_bleu([preds[i] for i in idx],
                                                  [[refs[i] for i in idx]]).score, 2),
              "fidelity_pct": round(float(np.mean([pred_ids[i] == NAME2ID[c] for i in idx])) * 100, 1)}

print(f"\n=== TEST (evaluated once) ===")
print(f"  baseline (lr2e-5, len128, beam4) : BLEU 13.92  fidelity 51.9%")
print(f"  tuned ({STATE_NAME}, beams={BEAMS}, lp={LP}) : BLEU {final_bleu:.2f}  "
      f"chrF {chrf:.2f}  fidelity {fid:.1f}%")
for c, r in per.items():
    print(f"    {c:11s} n={r['n']} BLEU={r['bleu']} fidelity={r['fidelity_pct']}%")

json.dump({"classes": CLASSES, "final_bleu": final_bleu, "chrf": chrf,
           "dialect_fidelity_pct": fid, "per_dialect": per,
           "baseline_bleu": 13.92, "baseline_fidelity_pct": 51.9,
           "decoding": {"num_beams": BEAMS, "length_penalty": LP},
           "winning_config": STATE_NAME, "max_len": NS["MAX_LEN"],
           "eval_pairs": int(len(test)),
           "val_leaderboard": {"T_lr2e4": 21.41, "T_lr1e4": 18.84, "T_lr5e5": 16.28},
           "output_confusion_matrix": outcm.tolist(),
           "method": "config+decoding selected on val (stage 1); test decoded once; "
                     "fidelity judged by deployed top-3 classifier ensemble, no reranking"},
          open(TUNED / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(outcm, index=CLASSES, columns=CLASSES).to_csv(
    TUNED / "output_confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", TUNED)
