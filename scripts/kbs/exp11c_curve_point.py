"""One learning-curve point in an isolated process:  python exp11c_curve_point.py <frac>"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import OUT, train_eval, utf8_stdout  # noqa: E402

utf8_stdout()
fr = float(sys.argv[1])
CEIL = OUT / "ceiling"
res = train_eval(dict(lr=5e-5, bs=32, epochs=6, smooth=0.1, patience=100),
                 f"curve_{int(fr * 100)}", train_frac=fr, eval_test=True)
pt = {"frac": fr, "n_train": res["n_train"], "test_acc": res["test_metrics"]["accuracy"],
      "test_macro_f1": res["test_metrics"]["macro_f1"]}
p = CEIL / "opt4_points.json"
pts = json.loads(p.read_text()) if p.exists() else []
pts = [x for x in pts if x["frac"] != fr] + [pt]
p.write_text(json.dumps(sorted(pts, key=lambda x: x["frac"]), indent=1))
print(f"CURVE_POINT frac {fr:.2f} n={pt['n_train']} acc={pt['test_acc']*100:.2f}%", flush=True)
