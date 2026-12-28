"""
Experiment 1 - Bayesian hyper-parameter optimisation (Optuna / TPE) of the
BanglaBERT-Agri dialect classifier.

Protocol
  * search phase: N_TRIALS TPE trials, each trained on a stratified 35 % slice
    of the training share for 4 epochs, scored on the untouched validation
    split; MedianPruner stops unpromising trials after epoch 1.
  * exploit phase: the best trial's configuration is retrained on the full
    training share (<= 14 epochs, early-stopping patience 4) and the held-out
    TEST split is evaluated exactly once.
Outputs -> outputs/kbs/optuna_*.json / .csv
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import optuna
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import OUT, dump, train_eval, utf8_stdout  # noqa: E402

utf8_stdout()
N_TRIALS = 20
SEARCH_FRAC = 0.35
SEARCH_EPOCHS = 4


def suggest(trial):
    return dict(
        lr=trial.suggest_float("lr", 1e-5, 1.2e-4, log=True),
        bs=trial.suggest_categorical("bs", [16, 32]),
        smooth=trial.suggest_float("smooth", 0.0, 0.15, step=0.05),
        lld=trial.suggest_float("lld", 0.85, 1.0, step=0.05),
        warmup=trial.suggest_float("warmup", 0.03, 0.15, step=0.03),
        wd=trial.suggest_float("wd", 0.0, 0.1, step=0.02),
        dropout=trial.suggest_float("dropout", 0.1, 0.4, step=0.1),
    )


def objective(trial):
    cfg = suggest(trial)
    cfg.update(epochs=SEARCH_EPOCHS, patience=100)
    res = train_eval(cfg, f"optuna_t{trial.number:02d}", train_frac=SEARCH_FRAC, trial=trial)
    trial.set_user_attr("val_macro_f1", res["val_metrics"]["macro_f1"])
    trial.set_user_attr("val_acc", res["val_metrics"]["accuracy"])
    trial.set_user_attr("history", res["history"])
    return res["val_wf1"]


t0 = time.time()
study = optuna.create_study(direction="maximize", study_name="banglabert_agri_tpe",
                            sampler=optuna.samplers.TPESampler(seed=42, n_startup_trials=6),
                            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1))
study.optimize(objective, n_trials=N_TRIALS, gc_after_trial=True)
search_secs = time.time() - t0

rows = []
for t in study.trials:
    rows.append({"trial": t.number, "state": str(t.state).split(".")[-1], "value": t.value,
                 **t.params, "val_macro_f1": t.user_attrs.get("val_macro_f1"),
                 "val_acc": t.user_attrs.get("val_acc"),
                 "secs": (t.datetime_complete - t.datetime_start).total_seconds()
                 if t.datetime_complete else None})
pd.DataFrame(rows).to_csv(OUT / "optuna_trials.csv", index=False)
try:
    imp = optuna.importance.get_param_importances(study)
except Exception:
    imp = {}
print("\nbest trial:", study.best_trial.number, study.best_value, study.best_params, flush=True)
print("importance:", imp, flush=True)

# ── exploit: full-data retrain of the winner, TEST once ──
best_cfg = dict(study.best_params)
best_cfg.update(epochs=14, patience=4)
final = train_eval(best_cfg, "optuna_best_full", save_dir=OUT / "ckpt", eval_test=True)
dump(final, OUT / "optuna_best_full.json")
json.dump({"best_trial": study.best_trial.number, "best_val_wf1_search": study.best_value,
           "best_params": study.best_params, "param_importance": imp,
           "n_trials": N_TRIALS, "search_frac": SEARCH_FRAC, "search_epochs": SEARCH_EPOCHS,
           "search_seconds": search_secs, "pruned": sum(str(t.state).endswith("PRUNED") for t in study.trials),
           "final_test": final["test_metrics"], "final_best_epoch": final["best_epoch"],
           "final_val_wf1": final["val_wf1"]},
          open(OUT / "optuna_summary.json", "w", encoding="utf-8"), indent=1, default=float)
print("saved ->", OUT / "optuna_summary.json")
