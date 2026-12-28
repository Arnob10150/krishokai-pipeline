"""
Review revision (Q1-011, Q1-013): training-seed repeats and an Adam L2 sweep.

  python exp15_review_seeds.py seeds   # seeds 1, 2 for the key comparisons (seed 42 already exists)
  python exp15_review_seeds.py adam    # Adam with coupled L2 in {0, 1e-4, 1e-3} at lr 5e-5

The data split is fixed (seed 42 inside load_splits); only initialisation and
data order change with the training seed. TEST is evaluated once per run.
Results: outputs/kbs/review/<mode>_summary.json (resumable).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import BANGLABERT_AGRI_BACKBONE, OUT, ROOT, dump, train_eval, utf8_stdout  # noqa: E402

utf8_stdout()
MODE = sys.argv[1]
SIX = dict(lr=5e-5, bs=32, epochs=6, smooth=0.10, lld=1.0, warmup=0.10, patience=100)
MURIL = str(ROOT / "models" / "backbones" / "muril")
OPTUNA = dict(lr=5.7962577693810904e-05, bs=16, smooth=0.1, lld=1.0, warmup=0.03, wd=0.0, dropout=0.4,
              epochs=14, patience=4)
PSO = dict(lr=9.371232704691017e-05, bs=16, smooth=0.11, lld=0.964, warmup=0.03, wd=0.1, dropout=0.348,
           epochs=14, patience=4)

if MODE == "seeds":
    RUNS = {}
    for s in (1, 2):
        RUNS[f"Full head|{s}"] = {**SIX, "backbone": BANGLABERT_AGRI_BACKBONE, "seed": s}
        RUNS[f"Stock CLS head|{s}"] = {**SIX, "use_attn": False, "use_gate": False, "n_dropout": 1, "seed": s}
        RUNS[f"MuRIL|{s}"] = {**SIX, "backbone": MURIL, "seed": s}
        RUNS[f"Optuna winner|{s}"] = {**OPTUNA, "seed": s}
        RUNS[f"PSO winner|{s}"] = {**PSO, "seed": s}
elif MODE == "adam":
    RUNS = {f"Adam (L2 {wd:g})": {**SIX, "optimizer": "adam", "wd": wd} for wd in (0.0, 1e-4, 1e-3)}
else:
    raise SystemExit("mode must be seeds | adam")

RDIR = OUT / "review"
RDIR.mkdir(parents=True, exist_ok=True)
SUMMARY = RDIR / f"{MODE}_summary.json"
summary = json.loads(SUMMARY.read_text(encoding="utf-8")) if SUMMARY.exists() else {}
for name, cfg in RUNS.items():
    if name in summary and "error" not in summary[name]:
        continue                                        # resumable
    tag = f"review_{MODE}_" + "".join(ch if ch.isalnum() else "_" for ch in name).strip("_")
    print(f"\n=== {name} -> {cfg}", flush=True)
    try:
        res = train_eval(cfg, tag, eval_test=True)
    except Exception as exc:
        print(f"  !! {name} failed: {exc}", flush=True)
        summary[name] = {"error": str(exc)}
        continue
    dump(res, RDIR / f"{tag}.json")
    summary[name] = {"tag": tag, "cfg": {k: v for k, v in cfg.items() if k != "backbone"},
                     "best_epoch": res["best_epoch"], "val_wf1": res["val_wf1"], "test": res["test_metrics"]}
    json.dump(summary, open(SUMMARY, "w", encoding="utf-8"), indent=1, default=float)
print("saved ->", SUMMARY)
