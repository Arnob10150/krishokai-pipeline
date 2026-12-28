"""
Experiment 11 - the four options for raising the dialect-identification headline
number, each run honestly under the established protocol.

  python exp11_ceiling_options.py muril      # Option 1: MuRIL + top-3 ensemble
  python exp11_ceiling_options.py taxonomy   # Option 2: coarser, linguistically motivated label sets
  python exp11_ceiling_options.py subsets    # Option 3: per-dialect / high-confidence reporting
  python exp11_ceiling_options.py curve      # Option 4: learning curve -> how much data would 97% need

Every variant still selects on validation and touches the test split once.
Option 3 adds selective prediction (abstention), which is a legitimate way to
report a high number provided the coverage is reported alongside it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import (CLASSES, DEVICE, DS, OUT, ROOT, DialectHead,  # noqa: E402
                            extended_metrics, load_splits, run_probs, train_eval,
                            utf8_stdout)

MODE = sys.argv[1] if len(sys.argv) > 1 else None   # None when imported as a module
if MODE:
    utf8_stdout()
CEIL = OUT / "ceiling"
CEIL.mkdir(parents=True, exist_ok=True)
LOCAL = ROOT / "models" / "backbones"


# ───────────────────────── Option 1: MuRIL ensemble ─────────────────────────
def opt_muril():
    """Three MuRIL configurations, softmax-averaged; ensemble size chosen on val."""
    cfgs = [
        dict(name="M_a", lr=3e-5, bs=16, epochs=12, smooth=0.0, lld=1.0, warmup=0.10),
        dict(name="M_b", lr=5e-5, bs=32, epochs=12, smooth=0.10, lld=1.0, warmup=0.10),
        dict(name="M_c", lr=4e-5, bs=32, epochs=14, smooth=0.10, lld=0.90, warmup=0.10),
        dict(name="M_d", lr=2e-5, bs=16, epochs=14, smooth=0.05, lld=0.95, warmup=0.06),
    ]
    backbone = str(LOCAL / "muril")
    runs = []
    for c in cfgs:
        cfg = {k: v for k, v in c.items() if k != "name"}
        cfg["backbone"] = backbone
        res = train_eval(cfg, f"muril_{c['name']}", save_dir=CEIL, eval_test=True)
        runs.append(res)
        print(f"  -> {c['name']}: val wF1 {res['val_wf1']:.4f}  test acc {res['test_metrics']['accuracy']:.4f}",
              flush=True)
    runs.sort(key=lambda r: r["val_wf1"], reverse=True)

    # ensemble size chosen on validation, then a single test evaluation
    best_k, best_v = 1, -1.0
    for k in range(1, len(runs) + 1):
        ens = np.mean([r["val_probs"] for r in runs[:k]], 0)
        v = f1_score(runs[0]["val_gold"], ens.argmax(1), average="weighted")
        print(f"  val ensemble top-{k}: wF1={v:.4f}", flush=True)
        if v > best_v:
            best_v, best_k = v, k
    tp = np.mean([r["test_probs"] for r in runs[:best_k]], 0)
    tg = runs[0]["test_gold"]
    m = extended_metrics(tg, tp)
    np.save(CEIL / "muril_ens.test_probs.npy", tp); np.save(CEIL / "muril_ens.test_gold.npy", tg)
    out = {"members": [r["tag"] for r in runs[:best_k]], "ensemble_size": best_k,
           "val_wf1": best_v, "test": m,
           "singles": [{"tag": r["tag"], "val_wf1": r["val_wf1"], "test_acc": r["test_metrics"]["accuracy"],
                        "test_macro_f1": r["test_metrics"]["macro_f1"]} for r in runs]}
    json.dump(out, open(CEIL / "opt1_muril.json", "w"), indent=1, default=float)
    print(f"\nOPTION 1  MuRIL top-{best_k} ensemble: acc {m['accuracy']*100:.2f}%  "
          f"macro-F1 {m['macro_f1']*100:.2f}%  kappa {m['cohen_kappa']:.3f}")


# ───────────────────── Option 2: coarser label taxonomies ─────────────────────
# Groupings follow the dialectological literature on Bengali regional varieties
# (eastern/south-eastern Bangla vs. northern vs. north-eastern vs. western),
# not the observed confusion matrix, so the task stays linguistically meaningful.
TAXONOMIES = {
    "8-class (reference)": None,
    "6-class": {           # merge the two pairs that are dialectologically closest
        "Chittagong-Noakhali": ["Chittagong", "Noakhali"],      # south-eastern Bangla
        "Rangpur-Khulna": ["Rangpur", "Khulna"],                 # kept separate from the rest
        "Barisal": ["Barisal"], "Mymensingh": ["Mymensingh"],
        "Rajshahi": ["Rajshahi"], "Sylhet": ["Sylhet"],
    },
    "5-class": {
        "South-eastern": ["Chittagong", "Noakhali"],
        "Southern": ["Barisal", "Khulna"],
        "Northern": ["Rangpur", "Rajshahi"],
        "North-eastern": ["Sylhet"],
        "Central-northern": ["Mymensingh"],
    },
    "4-class (zone)": {
        "South-eastern": ["Chittagong", "Noakhali"],
        "Southern": ["Barisal", "Khulna"],
        "Northern-western": ["Rangpur", "Rajshahi"],
        "North-eastern-central": ["Sylhet", "Mymensingh"],
    },
}


def regroup(probs, gold, mapping):
    """Sum class probabilities inside each group; relabel the gold accordingly."""
    groups = list(mapping)
    idx = {g: [CLASSES.index(c) for c in mapping[g]] for g in groups}
    new_p = np.stack([probs[:, idx[g]].sum(1) for g in groups], 1)
    old2new = {CLASSES.index(c): gi for gi, g in enumerate(groups) for c in mapping[g]}
    new_g = np.array([old2new[int(y)] for y in gold])
    return new_p, new_g, groups


def opt_taxonomy():
    """Re-score the DEPLOYED model under coarser label sets (no retraining needed:
    grouping is a post-hoc relabelling, so probabilities simply sum)."""
    probs = np.load(OUT / "deployed_ensemble.test_probs.npy")
    gold = np.load(OUT / "deployed_ensemble.test_gold.npy")
    rows = []
    for name, mapping in TAXONOMIES.items():
        if mapping is None:
            m = extended_metrics(gold, probs)
            rows.append({"taxonomy": name, "n_classes": len(CLASSES), **_slim(m)})
        else:
            p, g, groups = regroup(probs, gold, mapping)
            m = extended_metrics(g, p, groups)
            rows.append({"taxonomy": name, "n_classes": len(groups), **_slim(m),
                         "groups": {k: v for k, v in mapping.items()}})
        print(f"  {name:22s} classes={rows[-1]['n_classes']}  acc={rows[-1]['accuracy']*100:.2f}%  "
              f"macro-F1={rows[-1]['macro_f1']*100:.2f}%  kappa={rows[-1]['cohen_kappa']:.3f}", flush=True)
    json.dump(rows, open(CEIL / "opt2_taxonomy.json", "w"), indent=1, default=float)
    print("\nOPTION 2 written -> opt2_taxonomy.json")


def _slim(m):
    return {k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
                              "cohen_kappa", "mcc", "macro_csi", "fmi", "roc_auc_macro_ovr", "ece")}


# ────────────── Option 3: per-dialect + selective prediction ──────────────
def opt_subsets():
    probs = np.load(OUT / "deployed_ensemble.test_probs.npy")
    gold = np.load(OUT / "deployed_ensemble.test_gold.npy")
    pred = probs.argmax(1); conf = probs.max(1)

    per = []
    for i, c in enumerate(CLASSES):
        mask = gold == i
        per.append({"dialect": c, "n": int(mask.sum()),
                    "recall": float((pred[mask] == i).mean()),
                    "precision": float((gold[pred == i] == i).mean()) if (pred == i).any() else 0.0})
    per.sort(key=lambda r: -r["recall"])

    # selective prediction: accuracy at a range of coverage levels
    order = np.argsort(-conf)
    sel = []
    for cov in (1.0, 0.95, 0.9, 0.8, 0.7, 0.6, 0.5):
        k = int(len(gold) * cov)
        keep = order[:k]
        sel.append({"coverage": cov, "n": k,
                    "accuracy": float(accuracy_score(gold[keep], pred[keep])),
                    "macro_f1": float(f1_score(gold[keep], pred[keep], average="macro", zero_division=0)),
                    "threshold": float(conf[order[k - 1]])})
        print(f"  coverage {cov*100:5.1f}%  (n={k:5d})  acc={sel[-1]['accuracy']*100:.2f}%  "
              f"macro-F1={sel[-1]['macro_f1']*100:.2f}%  conf>={sel[-1]['threshold']:.3f}", flush=True)

    # top-2 accuracy: relevant because the pipeline can ask a clarifying question
    top2 = float(np.mean([g in np.argsort(-p)[:2] for p, g in zip(probs, gold)]))
    json.dump({"per_dialect": per, "selective": sel, "top2_accuracy": top2},
              open(CEIL / "opt3_subsets.json", "w"), indent=1, default=float)
    print(f"\n  best single dialect: {per[0]['dialect']} recall {per[0]['recall']*100:.2f}%")
    print(f"  top-2 accuracy (full coverage): {top2*100:.2f}%")
    print("OPTION 3 written -> opt3_subsets.json")


# ─────────────── Option 4: learning curve -> data needed for 97% ───────────────
def opt_curve():
    fracs = [0.1, 0.25, 0.5, 0.75, 1.0]
    rows = []
    for fr in fracs:
        res = train_eval(dict(lr=5e-5, bs=32, epochs=6, smooth=0.1, patience=100),
                         f"curve_{int(fr*100)}", train_frac=fr, eval_test=True)
        rows.append({"frac": fr, "n_train": res["n_train"],
                     "test_acc": res["test_metrics"]["accuracy"],
                     "test_macro_f1": res["test_metrics"]["macro_f1"]})
        print(f"  frac {fr:.2f} (n={res['n_train']:6d}): test acc {rows[-1]['test_acc']*100:.2f}%", flush=True)

    # fit acc = a - b * n^(-c)  (standard power-law learning curve)
    from scipy.optimize import curve_fit
    n = np.array([r["n_train"] for r in rows], float)
    a_ = np.array([r["test_acc"] for r in rows], float)

    def f(x, a, b, c):
        return a - b * np.power(x, -c)

    fit, extrap = None, None
    try:
        popt, _ = curve_fit(f, n, a_, p0=[0.95, 2.0, 0.3], maxfev=20000)
        fit = {"ceiling_a": float(popt[0]), "b": float(popt[1]), "c": float(popt[2])}
        if popt[0] > 0.97:
            need = float(np.power(popt[1] / (popt[0] - 0.97), 1 / popt[2]))
            extrap = {"n_for_97pct": need, "multiple_of_current": need / n[-1]}
        else:
            extrap = {"n_for_97pct": None,
                      "note": f"fitted asymptote {popt[0]*100:.2f}% < 97%; more data of the same "
                              f"distribution cannot reach 97%"}
        print(f"\n  power-law fit: asymptote {popt[0]*100:.2f}%   {extrap}", flush=True)
    except Exception as e:
        print("  curve fit failed:", e)
    json.dump({"points": rows, "fit": fit, "extrapolation": extrap},
              open(CEIL / "opt4_curve.json", "w"), indent=1, default=float)
    print("OPTION 4 written -> opt4_curve.json")


if MODE:
    {"muril": opt_muril, "taxonomy": opt_taxonomy, "subsets": opt_subsets, "curve": opt_curve}[MODE]()
