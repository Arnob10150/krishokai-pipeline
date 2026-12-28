"""
Fit a power-law learning curve  acc(n) = a - b * n^(-c)  to the measured points
and extrapolate how many training sentences 97 % would need. The asymptote a is
the accuracy that unlimited data *of the same distribution* would reach.

Also fits the two-parameter variant with a pinned at 1.0 (the most optimistic
possible assumption) so the extrapolation is bracketed rather than a single
point estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

CEIL = Path(__file__).resolve().parents[2] / "outputs" / "kbs" / "ceiling"
pts = json.loads((CEIL / "opt4_points.json").read_text())
n = np.array([p["n_train"] for p in pts], float)
a = np.array([p["test_acc"] for p in pts], float)
print("measured points:")
for p in pts:
    print(f"  n={p['n_train']:6d}  acc={p['test_acc']*100:.2f}%")


def pl(x, A, B, C):
    return A - B * np.power(x, -C)


def pl_fixed(x, B, C):          # asymptote pinned at 100 %: the most optimistic case
    return 1.0 - B * np.power(x, -C)


out = {"points": pts}
# free asymptote
try:
    popt, pcov = curve_fit(pl, n, a, p0=[0.92, 3.0, 0.4], bounds=([0.5, 0, 0.01], [1.0, 100, 3]), maxfev=50000)
    A, B, C = map(float, popt)
    sd = np.sqrt(np.diag(pcov))
    out["fit"] = {"ceiling_a": A, "b": B, "c": C, "ceiling_a_sd": float(sd[0])}
    if A > 0.97:
        need = float(np.power(B / (A - 0.97), 1 / C))
        out["extrapolation"] = {"n_for_97pct": need, "multiple_of_current": need / n.max()}
    else:
        out["extrapolation"] = {"n_for_97pct": None, "reason": f"asymptote {A*100:.2f}% is below 97%"}
    print(f"\nfree-asymptote fit:  a={A*100:.2f}% (±{sd[0]*100:.2f})  b={B:.3f}  c={C:.3f}")
    print(" ", out["extrapolation"])
except Exception as e:
    print("free fit failed:", e); out["fit"] = None

# optimistic bound: asymptote = 100 %
try:
    popt2, _ = curve_fit(pl_fixed, n, a, p0=[3.0, 0.4], bounds=([0, 0.01], [100, 3]), maxfev=50000)
    B2, C2 = map(float, popt2)
    need2 = float(np.power(B2 / (1.0 - 0.97), 1 / C2))
    out["optimistic_fit"] = {"ceiling_a": 1.0, "b": B2, "c": C2, "n_for_97pct": need2,
                             "multiple_of_current": need2 / n.max()}
    print(f"\noptimistic fit (a pinned at 100%): b={B2:.3f} c={C2:.3f}")
    print(f"  97% would need n ~ {need2:,.0f} sentences = {need2/n.max():.1f}x the current training set")
except Exception as e:
    print("optimistic fit failed:", e)

(CEIL / "opt4_curve.json").write_text(json.dumps(out, indent=1, default=float))
print("\nsaved -> opt4_curve.json")
