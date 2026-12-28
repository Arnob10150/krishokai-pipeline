"""
Re-run an existing figure generator with every savefig forced to 600 dpi and
redirected into a staging folder (so the original outputs are never touched).

    python scripts/kbs/regen600.py <generator.py> [stage_dir]

The generator runs unchanged; only matplotlib's Figure.savefig is wrapped.
"""
from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure as mfig

ROOT = Path(__file__).resolve().parents[2]
script = Path(sys.argv[1]).resolve()
stage = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "outputs" / "kbs" / "fig600"
stage.mkdir(parents=True, exist_ok=True)
_orig = mfig.Figure.savefig
written = []


def savefig600(self, fname, *a, **kw):
    kw["dpi"] = 600
    if isinstance(fname, (str, os.PathLike)):
        p = Path(fname)
        if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
            fname = stage / p.name
            written.append(p.name)
        else:                                   # pdf/svg etc.: skip, raster only matters here
            return None
    return _orig(self, fname, *a, **kw)


mfig.Figure.savefig = savefig600
sys.argv = [str(script)]
os.chdir(ROOT)
sys.path.insert(0, str(script.parent))
sys.path.insert(0, str(ROOT))
runpy.run_path(str(script), run_name="__main__")
print("REGEN600 wrote:", sorted(set(written)))
