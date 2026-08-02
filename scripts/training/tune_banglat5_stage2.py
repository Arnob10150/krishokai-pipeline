"""
Stage-2 BanglaT5 search: find where the learning curve actually plateaus.

Stage 1 established that the original LR (2e-5) was ~10x too low: 1e-4 reached
full-val BLEU 18.84 and 2e-4 reached 21.41 — and BOTH were still improving at
their final epoch, i.e. the 8-epoch budget was itself the binding constraint.

Stage 2 therefore pushes the schedule out and probes one step higher on LR:
  * 2e-4 for 18 epochs  (does the stage-1 winner keep climbing?)
  * 3e-4 for 18 epochs  (is 2e-4 still on the low side?)

Same strict protocol as stage 1: identical TEST split (10%, seed 42) so numbers
stay comparable to the 13.92 baseline; all selection on VAL; TEST decoded once,
at the end; fidelity judged by the deployed top-3 classifier ensemble with no
reranking. Reuses stage-1 machinery by importing it as a module.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSeq2SeqLM, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "training"))

# Self-contained on purpose: importing the stage-1 module would re-execute its
# whole sweep (it has no __main__ guard). Only its *setup* section is reused, by
# exec'ing the file up to the point where training begins.
_s1_src = (ROOT / "scripts/training/tune_banglat5_8class.py").read_text(encoding="utf-8")
_s1_head = _s1_src.split("results = [run(c) for c in CONFIGS]")[0]
_s1_head = "\n".join(l for l in _s1_head.splitlines()
                     if not l.strip().startswith("sys.stdout ="))
S1ns: dict = {"__file__": str(ROOT / "scripts/training/tune_banglat5_8class.py"),
              "__name__": "_s1setup"}
exec(compile(_s1_head, "s1setup", "exec"), S1ns)


class S1:  # thin namespace shim over the exec'd setup
    DEVICE = S1ns["DEVICE"]; SEED = S1ns["SEED"]; BASE = S1ns["BASE"]
    MAX_LEN = S1ns["MAX_LEN"]; CLASSES = S1ns["CLASSES"]; NAME2ID = S1ns["NAME2ID"]
    tok = S1ns["tok"]; S2S = S1ns["S2S"]; collate = staticmethod(S1ns["collate"])
    generate = staticmethod(S1ns["generate"])
    train_core = S1ns["train_core"]; val = S1ns["val"]; test = S1ns["test"]
    val_small = S1ns["val_small"]


DEVICE = S1.DEVICE
OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_tuned2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── fidelity judge: exactly the deployed top-3 classifier ensemble, score-only ──
from transformers import AutoTokenizer  # noqa: E402
from src.krishokai.dialect_classifier import AgriDialectClassifier  # noqa: E402

CLS_DIR = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
CLS_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
_cm = json.loads((CLS_DIR / "metrics.json").read_text(encoding="utf-8"))
_topk = int(_cm["selected"].rsplit("top", 1)[1]) if _cm["selected"].startswith("ensemble_top") else 1
CKPTS = [CLS_DIR / f"ckpt_{e['name']}.pt" for e in _cm["leaderboard"][:_topk]]
cls_tok = AutoTokenizer.from_pretrained(CLS_DIR)


def classify(texts, bs=128):
    probs = None
    for ck in CKPTS:
        m = AgriDialectClassifier(CLS_BACKBONE, num_labels=len(S1.CLASSES)).to(DEVICE)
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

CONFIGS = [
    dict(name="S2_lr2e4_long", lr=2e-4, bs=32, epochs=18, warmup=0.06),
    dict(name="S2_lr3e4_long", lr=3e-4, bs=32, epochs=18, warmup=0.06),
]


def run(cfg):
    torch.manual_seed(S1.SEED); np.random.seed(S1.SEED)
    model = AutoModelForSeq2SeqLM.from_pretrained(S1.BASE).to(DEVICE)
    loader = DataLoader(S1.S2S(S1.train_core), batch_size=cfg["bs"], shuffle=True,
                        collate_fn=S1.collate)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    total = len(loader) * cfg["epochs"]
    sch = get_linear_schedule_with_warmup(opt, int(total * cfg["warmup"]), total)
    best = (-1.0, None, 0)
    since = 0
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for enc in loader:
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            opt.zero_grad(set_to_none=True)
            out = model(**enc)
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); tot += out.loss.item()
        p, r, _ = S1.generate(model, S1.val_small)
        bleu = sacrebleu.corpus_bleu(p, [r]).score
        star = ""
        if bleu > best[0]:
            best = (bleu, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, ep)
            star = " *"; since = 0
        else:
            since += 1
        print(f"  [{cfg['name']} ep{ep:02d}] loss={tot/len(loader):.4f} "
              f"valBLEU={bleu:.2f} ({time.time()-t0:.0f}s){star}", flush=True)
        if since >= 5:                      # plateau reached; stop early
            print(f"  early stop: no val gain for {since} epochs", flush=True)
            break
    model.load_state_dict(best[1])
    torch.save(best[1], OUT_DIR / f"state_{cfg['name']}.pt")
    p, r, _ = S1.generate(model, S1.val)
    full = sacrebleu.corpus_bleu(p, [r]).score
    print(f"  {cfg['name']}: full-val BLEU={full:.2f} (best ep {best[2]})", flush=True)
    del model; torch.cuda.empty_cache()
    return {"cfg": cfg, "val_bleu": full, "best_epoch": best[2]}


print(f"stage2 | train {len(S1.train_core)} / val {len(S1.val)} / test {len(S1.test)}", flush=True)
results = [run(c) for c in CONFIGS]

# carry stage-1's winner into the comparison so the best overall model wins.
# NOTE: finalize_t5_tuning.py writes winning_config as a plain string and the
# leaderboard as {name: val_bleu}, so parse that shape.
_S1DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_tuned"
s1 = json.loads((_S1DIR / "metrics.json").read_text(encoding="utf-8"))
_s1_name = s1["winning_config"]
if isinstance(_s1_name, dict):
    _s1_name = _s1_name["name"]
_s1_lb = s1.get("val_leaderboard") or {}
s1_best = {"cfg": {"name": _s1_name + "_stage1"},
           "val_bleu": max(_s1_lb.values()) if _s1_lb else 21.41,
           "best_epoch": None,
           "state": _S1DIR / f"state_{_s1_name}.pt"}
for r in results:
    r["state"] = OUT_DIR / f"state_{r['cfg']['name']}.pt"
allr = sorted(results + [s1_best], key=lambda r: r["val_bleu"], reverse=True)
print("\n=== VAL leaderboard (stage1 + stage2) ===", flush=True)
for r in allr:
    print(f"  {r['cfg']['name']:18s} val BLEU={r['val_bleu']:.2f}")

win = allr[0]
model = AutoModelForSeq2SeqLM.from_pretrained(S1.BASE).to(DEVICE)
model.load_state_dict(torch.load(win["state"], map_location=DEVICE))

print(f"\n=== decoding sweep on VAL ({win['cfg']['name']}) ===", flush=True)
best_dec, best_db = (4, 1.0), -1.0
for beams in (1, 4, 8):
    for lp in (0.6, 1.0, 1.4):
        if beams == 1 and lp != 1.0:
            continue
        p, r, _ = S1.generate(model, S1.val_small, beams=beams, lp=lp)
        b = sacrebleu.corpus_bleu(p, [r]).score
        print(f"  beams={beams} lp={lp}: valBLEU={b:.2f}", flush=True)
        if b > best_db:
            best_db, best_dec = b, (beams, lp)
print(f"selected decoding: beams={best_dec[0]} length_penalty={best_dec[1]}", flush=True)

preds, refs, dia = S1.generate(model, S1.test, beams=best_dec[0], lp=best_dec[1])
final_bleu = sacrebleu.corpus_bleu(preds, [refs]).score
chrf = sacrebleu.corpus_chrf(preds, [refs]).score
# Release T5 BEFORE loading any classifier: holding both exhausts the Windows
# paging file (os error 1455), which killed the stage-1 run at this exact point.
model.save_pretrained(OUT_DIR); S1.tok.save_pretrained(OUT_DIR)
(OUT_DIR / "test_predictions.json").write_text(
    json.dumps({"preds": preds, "refs": refs, "dialect": dia}, ensure_ascii=False), encoding="utf-8")
del model
gc.collect(); torch.cuda.empty_cache()
pred_ids = classify(preds)
want = np.array([S1.NAME2ID[d] for d in dia])
fid = float((pred_ids == want).mean()) * 100
outcm = confusion_matrix(want, pred_ids, labels=list(range(len(S1.CLASSES))))
per = {}
for c in S1.CLASSES:
    idx = [i for i, d in enumerate(dia) if d == c]
    if not idx:
        continue
    per[c] = {"n": len(idx),
              "bleu": round(sacrebleu.corpus_bleu([preds[i] for i in idx],
                                                  [[refs[i] for i in idx]]).score, 2),
              "fidelity_pct": round(float(np.mean([pred_ids[i] == S1.NAME2ID[c] for i in idx])) * 100, 1)}

print(f"\n=== TEST (evaluated once) ===")
print(f"  baseline (lr2e-5, len128) : BLEU 13.92  fidelity 51.9%")
print(f"  tuned ({win['cfg']['name']}) : BLEU {final_bleu:.2f}  chrF {chrf:.2f}  fidelity {fid:.1f}%")
for c, r in per.items():
    print(f"    {c:11s} n={r['n']} BLEU={r['bleu']} fidelity={r['fidelity_pct']}%")

json.dump({"classes": S1.CLASSES, "final_bleu": final_bleu, "chrf": chrf,
           "dialect_fidelity_pct": fid, "per_dialect": per,
           "baseline_bleu": 13.92, "baseline_fidelity_pct": 51.9,
           "decoding": {"num_beams": best_dec[0], "length_penalty": best_dec[1]},
           "winning_config": win["cfg"], "max_len": S1.MAX_LEN,
           "leaderboard": [{"name": r["cfg"]["name"], "val_bleu": r["val_bleu"]} for r in allr],
           "eval_pairs": int(len(S1.test)),
           "output_confusion_matrix": outcm.tolist(),
           "method": "stage1+stage2 configs compared on val; test decoded once; fidelity judged by deployed top-3 classifier ensemble, no reranking"},
          open(OUT_DIR / "metrics.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
pd.DataFrame(outcm, index=S1.CLASSES, columns=S1.CLASSES).to_csv(
    OUT_DIR / "output_confusion_matrix.csv", encoding="utf-8")
print("\nsaved ->", OUT_DIR)
