"""
Experiment 6 - BanglaT5 dialect converter trained with a 50-epoch budget and
early stopping (patience 5 on validation SacreBLEU), as requested by the
review. Same parallel-pair split, same validation carve-out, same decoding
(beam 8, length penalty 0.6) as the thesis model so the only change is the
schedule. Records the full learning curve and the extended generation metric
suite (BLEU, chrF, chrF++, TER, exact match, dialect fidelity, per-dialect
breakdown, output-dialect confusion matrix).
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
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import OUT, utf8_stdout  # noqa: E402

utf8_stdout()
# Reuse the stage-1 data/tokeniser/generation setup exactly (see tune_banglat5_stage2.py).
_s1_src = (ROOT / "scripts/training/tune_banglat5_8class.py").read_text(encoding="utf-8")
_s1_head = _s1_src.split("results = [run(c) for c in CONFIGS]")[0]
_s1_head = "\n".join(l for l in _s1_head.splitlines() if not l.strip().startswith("sys.stdout ="))
S1: dict = {"__file__": str(ROOT / "scripts/training/tune_banglat5_8class.py"), "__name__": "_s1setup"}
exec(compile(_s1_head, "s1setup", "exec"), S1)

DEVICE = S1["DEVICE"]; SEED = S1["SEED"]; BASE = S1["BASE"]; CLASSES = S1["CLASSES"]
NAME2ID = S1["NAME2ID"]; tok = S1["tok"]; S2S = S1["S2S"]; collate = S1["collate"]
generate = S1["generate"]; train_core = S1["train_core"]; val = S1["val"]
test = S1["test"]; val_small = S1["val_small"]

OUT_DIR = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_50ep"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CFG = dict(lr=3e-4, bs=32, max_epochs=50, patience=5, warmup=0.06, beams=8, lp=0.6)

CLS_DIR = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
CLS_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")
_cm = json.loads((CLS_DIR / "metrics.json").read_text(encoding="utf-8"))
_topk = int(_cm["selected"].rsplit("top", 1)[1]) if _cm["selected"].startswith("ensemble_top") else 1
CKPTS = [CLS_DIR / f"ckpt_{e['name']}.pt" for e in _cm["leaderboard"][:_topk]]
cls_tok = AutoTokenizer.from_pretrained(CLS_DIR)


def classify(texts, bs=128):
    from src.krishokai.dialect_classifier import AgriDialectClassifier  # imported late, see above
    probs = None
    for ck in CKPTS:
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


def val_loss(model, frame, bs=64):
    model.eval(); tot, n = 0.0, 0
    loader = DataLoader(S2S(frame), batch_size=bs, collate_fn=collate)
    with torch.no_grad():
        for enc in loader:
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            tot += model(**enc).loss.item() * enc["input_ids"].size(0); n += enc["input_ids"].size(0)
    return tot / n


torch.manual_seed(SEED); np.random.seed(SEED)
model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(DEVICE)
loader = DataLoader(S2S(train_core), batch_size=CFG["bs"], shuffle=True, collate_fn=collate)
opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=0.01)
total = len(loader) * CFG["max_epochs"]
sch = get_linear_schedule_with_warmup(opt, int(total * CFG["warmup"]), total)
best, since, history = (-1.0, None, 0), 0, []
print(f"50-epoch/early-stop run | train {len(train_core)} / val {len(val)} / test {len(test)}", flush=True)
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
    bleu = sacrebleu.corpus_bleu(p, [r]).score
    chrf = sacrebleu.corpus_chrf(p, [r]).score
    vl = val_loss(model, val_small)
    star = ""
    if bleu > best[0]:
        # Persist to disk rather than cloning 247M params into RAM: holding the
        # state dict in memory beside the live CUDA context crashes this box.
        torch.save(model.state_dict(), OUT_DIR / "best_state.pt")
        best = (bleu, str(OUT_DIR / "best_state.pt"), ep)
        star = " *"; since = 0
    else:
        since += 1
    history.append(dict(epoch=ep, train_loss=tot / len(loader), val_loss=vl, val_bleu=bleu,
                        val_chrf=chrf, secs=time.time() - t0))
    print(f"  [t5_50ep ep{ep:02d}] loss={tot/len(loader):.4f} vloss={vl:.4f} "
          f"valBLEU={bleu:.2f} chrF={chrf:.2f} ({time.time()-t0:.0f}s){star}", flush=True)
    json.dump(history, open(OUT / "t5_50ep_history.json", "w"), indent=1)
    gc.collect(); torch.cuda.empty_cache()
    if since >= CFG["patience"]:
        print(f"  early stop at epoch {ep}: no val gain for {since} epochs", flush=True)
        break

model.load_state_dict(torch.load(best[1], map_location=DEVICE))
p, r, _ = generate(model, val, beams=CFG["beams"], lp=CFG["lp"])
full_val_bleu = sacrebleu.corpus_bleu(p, [r]).score
preds, refs, dia = generate(model, test, beams=CFG["beams"], lp=CFG["lp"])
model.save_pretrained(OUT_DIR); tok.save_pretrained(OUT_DIR)
(OUT_DIR / "test_predictions.json").write_text(
    json.dumps({"preds": preds, "refs": refs, "dialect": dia}, ensure_ascii=False), encoding="utf-8")
del model; gc.collect(); torch.cuda.empty_cache()

bleu = sacrebleu.corpus_bleu(preds, [refs]).score
chrf = sacrebleu.corpus_chrf(preds, [refs]).score
chrfpp = sacrebleu.corpus_chrf(preds, [refs], word_order=2).score
ter = sacrebleu.corpus_ter(preds, [refs]).score
exact = float(np.mean([a.strip() == b.strip() for a, b in zip(preds, refs)])) * 100
pred_ids = classify(preds)
want = np.array([NAME2ID[d] for d in dia])
fid = float((pred_ids == want).mean()) * 100
outcm = confusion_matrix(want, pred_ids, labels=list(range(len(CLASSES))))
per = {}
for c in CLASSES:
    idx = [i for i, d in enumerate(dia) if d == c]
    if idx:
        pp, rr = [preds[i] for i in idx], [refs[i] for i in idx]
        per[c] = {"n": len(idx), "bleu": sacrebleu.corpus_bleu(pp, [rr]).score,
                  "chrf": sacrebleu.corpus_chrf(pp, [rr]).score,
                  "chrfpp": sacrebleu.corpus_chrf(pp, [rr], word_order=2).score,
                  "ter": sacrebleu.corpus_ter(pp, [rr]).score,
                  "exact_pct": float(np.mean([a.strip() == b.strip() for a, b in zip(pp, rr)])) * 100,
                  "fidelity_pct": float(np.mean([pred_ids[i] == NAME2ID[c] for i in idx])) * 100}
res = {"cfg": CFG, "stopped_epoch": len(history), "best_epoch": best[2],
       "best_val_small_bleu": best[0], "full_val_bleu": full_val_bleu,
       "test": {"bleu": bleu, "chrf": chrf, "chrfpp": chrfpp, "ter": ter, "exact_pct": exact,
                "fidelity_pct": fid, "n": len(preds)},
       "per_dialect": per, "output_confusion_matrix": outcm.tolist(), "classes": CLASSES,
       "history": history, "thesis_reference": {"bleu": 24.91, "chrf": 56.73, "fidelity_pct": 83.8,
                                                "epochs": 18, "best_epoch": 15}}
json.dump(res, open(OUT / "t5_50ep_summary.json", "w", encoding="utf-8"), indent=1,
          ensure_ascii=False, default=float)
pd.DataFrame(outcm, index=CLASSES, columns=CLASSES).to_csv(OUT / "t5_50ep_output_cm.csv")
print(f"\nTEST: BLEU {bleu:.2f} chrF {chrf:.2f} chrF++ {chrfpp:.2f} TER {ter:.2f} "
      f"exact {exact:.1f}% fidelity {fid:.1f}%  (best ep {best[2]}, stopped {len(history)})")
print("saved ->", OUT / "t5_50ep_summary.json")
