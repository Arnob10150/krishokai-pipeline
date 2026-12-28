"""
Experiments 3-5 on the dialect classifier, one controlled comparison per mode:

  python exp3_dialect_comparisons.py optimizers   # optimizer-to-optimizer
  python exp3_dialect_comparisons.py backbones    # base-model-to-base-model
  python exp3_dialect_comparisons.py ablation     # head-component ablation

Every run shares the same split, the same 6-epoch budget, the same head and
the same evaluation; only the factor under study changes. TEST is evaluated
once per run so that pairwise McNemar tests can be computed afterwards
(exp9_stats.py). Learning rates in the optimizer study follow each
optimizer's conventional scale for transformer fine-tuning.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import (BANGLABERT_AGRI_BACKBONE, BANGLABERT_STOCK, OUT,  # noqa: E402
                            dump, train_eval, utf8_stdout)

utf8_stdout()
MODE = sys.argv[1]
EPOCHS = 6
BASE = dict(lr=5e-5, bs=32, epochs=EPOCHS, smooth=0.10, lld=1.0, warmup=0.10, patience=100)

if MODE == "optimizers":
    RUNS = {
        "AdamW":        dict(optimizer="adamw",   lr=5e-5),
        "Adam (L2 0.01)": dict(optimizer="adam",  lr=5e-5),
        "Adam (no decay)": dict(optimizer="adam", lr=5e-5, wd=0.0),
        "RAdam":        dict(optimizer="radam",   lr=5e-5),
        "NAdam":        dict(optimizer="nadam",   lr=5e-5),
        "SGD-Nesterov": dict(optimizer="sgd",     lr=2e-3),
        "RMSprop (L2 0.01)": dict(optimizer="rmsprop", lr=1e-5),
        "RMSprop (no decay)": dict(optimizer="rmsprop", lr=1e-5, wd=0.0),
        "Adagrad (L2 0.01)": dict(optimizer="adagrad", lr=5e-4),
        "Adagrad (no decay)": dict(optimizer="adagrad", lr=5e-4, wd=0.0),
        "Lion":         dict(optimizer="lion",    lr=1e-5),
    }
elif MODE == "backbones":
    from common_dialect import ROOT
    LOCAL = ROOT / "models" / "backbones"          # filled by scripts/kbs/fetch_backbones.sh

    def bb(local, hub):
        d = LOCAL / local
        return str(d) if (d / "config.json").exists() and any(
            (d / w).exists() for w in ("model.safetensors", "pytorch_model.bin")) else hub

    RUNS = {
        "BanglaBERT-Agri":  dict(backbone=BANGLABERT_AGRI_BACKBONE),
        "BanglaBERT":       dict(backbone=bb("banglabert", BANGLABERT_STOCK)),
        "BanglishBERT":     dict(backbone=bb("banglishbert", "csebuetnlp/banglishbert")),
        "Bangla-BERT-Base": dict(backbone=bb("bangla-bert-base", "sagorsarker/bangla-bert-base")),
        "mBERT":            dict(backbone=bb("mbert", "bert-base-multilingual-cased")),
        "XLM-R-Base":       dict(backbone=bb("xlm-roberta-base", "xlm-roberta-base")),
        "MuRIL":            dict(backbone=bb("muril", "google/muril-base-cased")),
        "DistilmBERT":      dict(backbone=bb("distilmbert", "distilbert-base-multilingual-cased")),
    }
elif MODE == "ablation":
    RUNS = {
        "Full head":                 dict(),
        "- attention pooling":       dict(use_attn=False),
        "- gated fusion":            dict(use_gate=False),
        "- multi-sample dropout":    dict(n_dropout=1),
        "- class weighting":         dict(class_weighted=False),
        "- label smoothing":         dict(smooth=0.0),
        "Stock CLS head":            dict(use_attn=False, use_gate=False, n_dropout=1),
    }
else:
    raise SystemExit("mode must be optimizers | backbones | ablation")

SUMMARY_PATH = OUT / f"{MODE}_summary.json"
summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}
only = set(sys.argv[2:])                     # optional: run/re-run only the named variants
for name, over in RUNS.items():
    if only and name not in only:
        continue
    cfg = {**BASE, **over}
    tag = f"{MODE}_" + "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
    print(f"\n=== {MODE}: {name} -> {over}", flush=True)
    try:
        res = train_eval(cfg, tag, eval_test=True)
    except Exception as exc:                     # one failing backbone must not kill the study
        print(f"  !! {name} failed: {exc}", flush=True)
        summary[name] = {"error": str(exc)}
        continue
    dump(res, OUT / f"{tag}.json")
    summary[name] = {"tag": tag, "cfg": over, "best_epoch": res["best_epoch"],
                     "val_wf1": res["val_wf1"], "test": res["test_metrics"],
                     "history": res["history"]}
    json.dump(summary, open(SUMMARY_PATH, "w", encoding="utf-8"), indent=1, default=float)
json.dump(summary, open(SUMMARY_PATH, "w", encoding="utf-8"), indent=1, default=float)
print("saved ->", OUT / f"{MODE}_summary.json")
