"""
Experiment 12 - can the levers be combined to reach 97 %?

Applies the coarser taxonomies and selective prediction *together* to whichever
model is best available (MuRIL ensemble if it has finished, else the deployed
8-class ensemble), and reports the full accuracy-vs-coverage surface so the
question "what would it take to print 97 %?" has a precise answer.

Selective prediction is legitimate only if coverage is reported with it: the
system answers on x % of queries and defers the rest (in KrishokAI the deferral
is a clarifying question, which the pipeline already supports).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import CLASSES, OUT, utf8_stdout  # noqa: E402
from exp11_ceiling_options import TAXONOMIES, regroup  # noqa: E402

utf8_stdout()
CEIL = OUT / "ceiling"

# best available model
muril = CEIL / "muril_ens.test_probs.npy"
if muril.exists():
    probs = np.load(muril); gold = np.load(CEIL / "muril_ens.test_gold.npy")
    model_name = "MuRIL top-k ensemble"
else:
    probs = np.load(OUT / "deployed_ensemble.test_probs.npy")
    gold = np.load(OUT / "deployed_ensemble.test_gold.npy")
    model_name = "deployed BanglaBERT-Agri ensemble"
print(f"model: {model_name}  (n={len(gold)})\n", flush=True)

COVERAGES = [1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5]
rows = []
for tname, mapping in TAXONOMIES.items():
    if mapping is None:
        p, g, groups = probs, gold, CLASSES
    else:
        p, g, groups = regroup(probs, gold, mapping)
    conf = p.max(1); pred = p.argmax(1)
    order = np.argsort(-conf)
    for cov in COVERAGES:
        k = int(len(g) * cov)
        keep = order[:k]
        rows.append({"taxonomy": tname, "n_classes": len(groups), "coverage": cov,
                     "n": k, "accuracy": accuracy_score(g[keep], pred[keep]),
                     "macro_f1": f1_score(g[keep], pred[keep], average="macro", zero_division=0)})

df = pd.DataFrame(rows)
df.to_csv(CEIL / "combined_surface.csv", index=False)

piv = df.pivot(index="coverage", columns="taxonomy", values="accuracy")
piv = piv[[c for c in TAXONOMIES if c in piv.columns]]
print("ACCURACY (%) by taxonomy x coverage")
print((piv * 100).round(2).to_string(), flush=True)

hit = df[df.accuracy >= 0.97].sort_values(["coverage", "n_classes"], ascending=[False, False])
print()
if len(hit):
    print("Configurations reaching >= 97 % accuracy:")
    for _, r in hit.iterrows():
        print(f"  {r.taxonomy:22s} ({int(r.n_classes)} classes) at {r.coverage*100:.0f} % coverage "
              f"(n={int(r.n)}): {r.accuracy*100:.2f} %")
    best = hit.iloc[0]
    verdict = {"reaches_97": True, "taxonomy": best.taxonomy, "n_classes": int(best.n_classes),
               "coverage": float(best.coverage), "accuracy": float(best.accuracy)}
else:
    best = df.sort_values("accuracy", ascending=False).iloc[0]
    print("No configuration reaches 97 % accuracy.")
    print(f"  Best measured: {best.taxonomy} ({int(best.n_classes)} classes) at "
          f"{best.coverage*100:.0f} % coverage = {best.accuracy*100:.2f} %")
    verdict = {"reaches_97": False, "best_taxonomy": best.taxonomy,
               "best_n_classes": int(best.n_classes), "best_coverage": float(best.coverage),
               "best_accuracy": float(best.accuracy),
               "gap_points": float(97 - best.accuracy * 100)}
json.dump({"model": model_name, "verdict": verdict, "surface": rows},
          open(CEIL / "combined_verdict.json", "w"), indent=1, default=float)
print("\nsaved -> outputs/kbs/ceiling/combined_verdict.json")
