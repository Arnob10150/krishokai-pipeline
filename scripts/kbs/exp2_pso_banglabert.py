"""
Experiment 2 - bio-inspired hyper-parameter optimisation with Particle Swarm
Optimisation (Kennedy & Eberhart, 1995) on the same search space, budget and
proxy protocol as the Optuna study (exp1), so the two optimisers can be
compared head-to-head:

  * 5 particles x 4 iterations = 20 fitness evaluations (== 20 TPE trials)
  * fitness = validation weighted-F1 after 4 epochs on the 35 % training slice
  * global-best configuration is retrained on the full training share and the
    TEST split is evaluated once.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import OUT, dump, train_eval, utf8_stdout  # noqa: E402

utf8_stdout()
N_PARTICLES, N_ITERS = 5, 4
SEARCH_FRAC, SEARCH_EPOCHS = 0.35, 4
W, C1, C2 = 0.7, 1.5, 1.5
rng = np.random.default_rng(42)

# continuous genome -> hyper-parameters
BOUNDS = np.array([[-5.0, np.log10(1.2e-4)],   # log10 lr
                   [0.0, 1.0],                   # batch-size switch (<0.5 -> 16 else 32)
                   [0.0, 0.15],                  # label smoothing
                   [0.85, 1.0],                  # layer-wise LR decay
                   [0.03, 0.15],                 # warm-up ratio
                   [0.0, 0.1],                   # weight decay
                   [0.1, 0.4]])                  # dropout
LO, HI = BOUNDS[:, 0], BOUNDS[:, 1]


def decode(x):
    return dict(lr=float(10 ** x[0]), bs=16 if x[1] < 0.5 else 32,
                smooth=round(float(x[2]), 3), lld=round(float(x[3]), 3),
                warmup=round(float(x[4]), 3), wd=round(float(x[5]), 3),
                dropout=round(float(x[6]), 3))


evals = []


def fitness(x, tag):
    cfg = decode(x)
    cfg.update(epochs=SEARCH_EPOCHS, patience=100)
    res = train_eval(cfg, tag, train_frac=SEARCH_FRAC)
    evals.append({"tag": tag, "fitness": res["val_wf1"], "val_macro_f1": res["val_metrics"]["macro_f1"],
                  "val_acc": res["val_metrics"]["accuracy"], **cfg})
    return res["val_wf1"]


t0 = time.time()
pos = LO + rng.random((N_PARTICLES, len(LO))) * (HI - LO)
vel = (rng.random((N_PARTICLES, len(LO))) - 0.5) * (HI - LO) * 0.2
pbest, pbest_val = pos.copy(), np.full(N_PARTICLES, -1.0)
gbest, gbest_val = None, -1.0
convergence = []
for it in range(N_ITERS):
    for i in range(N_PARTICLES):
        f = fitness(pos[i], f"pso_i{it}_p{i}")
        if f > pbest_val[i]:
            pbest_val[i], pbest[i] = f, pos[i].copy()
        if f > gbest_val:
            gbest_val, gbest = f, pos[i].copy()
    convergence.append({"iteration": it, "gbest": float(gbest_val),
                        "mean_fitness": float(np.mean([e["fitness"] for e in evals[-N_PARTICLES:]]))})
    print(f"=== PSO iter {it}: gbest={gbest_val:.4f} {decode(gbest)}", flush=True)
    r1, r2 = rng.random(pos.shape), rng.random(pos.shape)
    vel = W * vel + C1 * r1 * (pbest - pos) + C2 * r2 * (gbest - pos)
    pos = np.clip(pos + vel, LO, HI)
search_secs = time.time() - t0

pd.DataFrame(evals).to_csv(OUT / "pso_evals.csv", index=False)
best_cfg = decode(gbest)
best_cfg.update(epochs=14, patience=4)
final = train_eval(best_cfg, "pso_best_full", save_dir=OUT / "ckpt", eval_test=True)
dump(final, OUT / "pso_best_full.json")
json.dump({"best_params": decode(gbest), "best_val_wf1_search": float(gbest_val),
           "n_evals": len(evals), "particles": N_PARTICLES, "iterations": N_ITERS,
           "inertia": W, "c1": C1, "c2": C2, "convergence": convergence,
           "search_seconds": search_secs, "final_test": final["test_metrics"],
           "final_best_epoch": final["best_epoch"], "final_val_wf1": final["val_wf1"]},
          open(OUT / "pso_summary.json", "w", encoding="utf-8"), indent=1, default=float)
print("saved ->", OUT / "pso_summary.json")
