"""Appends the derived macros that interp.tex needs to tables/macros.tex."""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "kbs"
TAB = ROOT / "release" / "kbs_manuscript" / "tables"


def j(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


fam = {(r["family"], r["model"]): r for r in j(OUT / "stats_model_families.json")["families"]}


def p_of(family, model):
    mc = fam[(family, model)].get("mcnemar_vs_ref")
    if not isinstance(mc, dict):
        return "ref."
    return "$<$0.001" if mc["p"] < 0.001 else f"{mc['p']:.3f}"


o, p = j(OUT / "optuna_summary.json"), j(OUT / "pso_summary.json")
ow, ab = j(OUT / "optimizers_summary.json"), j(OUT / "ablation_summary.json")

g = j(OUT / "image" / "gradcam_global_summary.json")

extra = {
    "GradcamCornR": f"{g['Corn__Common_Rust']['cross_model_r']['Grad-CAM']:.2f}",
    "HpoLrImportance": f"{o['param_importance']['lr'] * 100:.0f}",
    "HpoOptunaPruned": str(o["pruned"]),
    "HpoOptunaP": p_of("hpo", "Optuna-TPE"),
    "HpoPSOP": p_of("hpo", "PSO"),
    "HpoPSOConvergence": ", ".join(f"{c['gbest']:.4f}" for c in p["convergence"]),
    "OptLionP": p_of("optimizers", "Lion"),
    "OptAdamGap": f"{(ow['AdamW']['test']['accuracy'] - ow['Adam (L2 0.01)']['test']['accuracy']) * 100:.1f}",
    "BBMurilP": p_of("backbones", "MuRIL"),
    "AblStockGap": f"{(ab['Full head']['test']['accuracy'] - ab['Stock CLS head']['test']['accuracy']) * 100:.2f}",
    "AblStockP": p_of("ablation", "Stock CLS head"),
}

m = (TAB / "macros.tex").read_text(encoding="utf-8")
# LaTeX control sequences cannot contain digits -- rename any that slipped through.
fixed, renames = [], {}
for line in m.splitlines():
    mt = re.match(r"\\newcommand\{\\(\w+)\}\{(.*)\}$", line)
    if mt and any(ch.isdigit() for ch in mt.group(1)):
        words = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four",
                 "5": "Five", "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
        new = "".join(words.get(ch, ch) for ch in mt.group(1))
        renames[mt.group(1)] = new
        fixed.append(f"\\newcommand{{\\{new}}}{{{mt.group(2)}}}")
    else:
        fixed.append(line)
have = set(re.findall(r"\\newcommand\{\\(\w+)\}", "\n".join(fixed)))
fixed += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in extra.items() if k not in have]
(TAB / "macros.tex").write_text("\n".join(fixed) + "\n", encoding="utf-8")
print("renamed (digits):", renames)
print("added:", [k for k in extra if k not in have])
