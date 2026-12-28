"""Writes defaults.tex: \\providecommand fallbacks for every result macro used in main.tex."""
import re
from pathlib import Path

M = Path(__file__).resolve().parents[2] / "release" / "kbs_manuscript"
s = (M / "main.tex").read_text(encoding="utf-8")
pat = r"\\((?:Dial|Hpo|TFive|Rag|Img|Gradcam|Fried|Optimizers|Backbones|Ablation)[A-Za-z]+|[A-Z]{2,}INTERP)"
names = sorted(set(re.findall(pat, s)))
with open(M / "defaults.tex", "w", encoding="utf-8") as f:
    f.write("% fallbacks for macros not (yet) produced by make_tables.py\n")
    for n in names:
        f.write("\\providecommand{\\%s}{%s}\n" % (n, "" if n.endswith("INTERP") else "??"))
print(len(names), "defaults:", names)
