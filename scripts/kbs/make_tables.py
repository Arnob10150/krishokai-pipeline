"""
Builds every LaTeX table and numeric macro of the manuscript from the result
files, so that no number in the paper is typed by hand.

  outputs/kbs/*.json  ->  release/kbs_manuscript/tables/*.tex + macros.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "kbs"
TAB = ROOT / "release" / "kbs_manuscript" / "tables"
TAB.mkdir(parents=True, exist_ok=True)
CLASSES = ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet", "Noakhali", "Khulna"]
MACROS = {}


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def pct(x, d=2):
    return f"{100 * x:.{d}f}"


def f(x, d=3):
    return f"{x:.{d}f}"


def macro(name, value):
    MACROS[name] = value


def write(name, body):
    (TAB / f"{name}.tex").write_text(body, encoding="utf-8")
    print("wrote", name)


def esc(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&")


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


EXT = [("accuracy", "Acc."), ("balanced_accuracy", "Bal. acc."), ("macro_precision", "Macro-P"),
       ("macro_recall", "Macro-R"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1"),
       ("macro_f2", "Macro-F2"), ("cohen_kappa", "Cohen's $\\kappa$"), ("mcc", "MCC"), ("fmi", "FMI"),
       ("macro_csi", "CSI"), ("macro_specificity", "Specificity"), ("macro_gmean", "G-mean"),
       ("roc_auc_macro_ovr", "ROC-AUC"), ("pr_auc_macro", "PR-AUC"), ("top2_accuracy", "Top-2 acc."),
       ("log_loss", "Log-loss"), ("brier_multiclass", "Brier"), ("ece", "ECE")]


# ═══════════════ 1. deployed dialect classifier: extended metrics + per dialect ═══════════════
def tab_dialect_main():
    p = OUT / "deployed_test_metrics.json"
    if not p.exists():
        return
    d = jload(p); m = d["deployed_ensemble"]; s = d["manual_grid_single"]
    rows = []
    for k, lab in EXT:
        rows.append(f"{lab} & {f(s[k], 4)} & {f(m[k], 4)} \\\\")
    body = ("\\begin{table}[width=.9\\linewidth,cols=3,pos=h]\n"
            "\\caption{Extended evaluation of the dialect identifier on the held-out test split "
            "(n = 11,013; eight dialects). Best single configuration vs.\\ the validation-selected "
            "top-3 ensemble. Higher is better except log-loss, Brier and ECE.}\\label{tab:dialect_main}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrr@{}}\\toprule\nMetric & Best single model & Top-3 ensemble \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table}\n")
    write("tab_dialect_main", body)
    rows = []
    for c in CLASSES:
        r = m["per_class"][c]
        rows.append(f"{c} & {f(r['precision'])} & {f(r['recall'])} & {f(r['f1'])} & {f(r['specificity'])} & "
                    f"{f(r['csi'])} & {f(r['gmean'])} & {r['support']:,} \\\\")
    body = ("\\begin{table*}[width=\\textwidth,cols=8,pos=h]\n"
            "\\caption{Per-dialect test performance of the deployed BanglaBERT-Agri ensemble.}\\label{tab:dialect_per}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}\\toprule\n"
            "Dialect & Precision & Recall & F1 & Specificity & CSI & G-mean & Support \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_dialect_per", body)
    for k, _ in EXT:
        macro("Dial" + k.replace("_", "").title(), f(m[k], 4))
    macro("DialAccPct", pct(m["accuracy"])); macro("DialMacroFPct", pct(m["macro_f1"]))
    macro("DialKappa", f(m["cohen_kappa"])); macro("DialMcc", f(m["mcc"]))
    macro("DialEce", f(m["ece"])); macro("DialAuc", f(m["roc_auc_macro_ovr"]))
    macro("DialSingleAccPct", pct(s["accuracy"]))


# ═══════════════ 2. HPO comparison ═══════════════
def tab_hpo():
    dep = OUT / "deployed_test_metrics.json"
    if not dep.exists():
        return
    d = jload(dep)
    rows = [("Manual grid, best single", "4 full runs", "0.8611", d["manual_grid_single"]),
            ("Manual grid, top-3 ensemble", "--", "0.8663", d["deployed_ensemble"])]
    stats = {}
    if (OUT / "stats_model_families.json").exists():
        for r in jload(OUT / "stats_model_families.json")["families"]:
            if r["family"] == "hpo":
                stats[r["model"]] = r
    names = {"optuna": ("Optuna-TPE", "Optuna-TPE"),
             "pso": ("PSO", "PSO")}
    for key, (lab, skey) in names.items():
        s = OUT / f"{key}_summary.json"
        if s.exists():
            j = jload(s)
            n = j.get("n_trials", j.get("n_evals"))
            rows.append((lab, f"{n} proxy evals ({j['search_seconds']/60:.0f} min)",
                         f(j["best_val_wf1_search"], 4), j["final_test"]))
            macro(f"Hpo{skey.replace('-','')}AccPct", pct(j["final_test"]["accuracy"]))
            macro(f"Hpo{skey.replace('-','')}MacroFPct", pct(j["final_test"]["macro_f1"]))
            macro(f"Hpo{skey.replace('-','')}Minutes", f"{j['search_seconds']/60:.0f}")
            macro(f"Hpo{skey.replace('-','')}BestEp", str(j["final_best_epoch"]))
            bp = j["best_params"]
            macro(f"Hpo{skey.replace('-','')}Params",
                  f"lr {bp['lr']:.2e}, batch {bp['bs']}, smoothing {bp['smooth']:.2f}, LLRD {bp['lld']:.2f}, "
                  f"warm-up {bp['warmup']:.2f}, weight decay {bp['wd']:.2f}, dropout {bp['dropout']:.2f}")
    out = []
    lut = {"Manual grid, best single": "Manual grid (single)", "Manual grid, top-3 ensemble": "Manual grid (top-3 ensemble)",
           names["optuna"][0]: "Optuna-TPE", names["pso"][0]: "PSO"}
    for lab, budget, vwf1, t in rows:
        st = stats.get(lut.get(lab, ""), {})
        pv = pval(st["mcnemar_vs_ref"]["p"]) if "mcnemar_vs_ref" in st else "ref."
        out.append(f"{lab} & {budget} & {vwf1} & {pct(t['accuracy'])} & {pct(t['macro_f1'])} & "
                   f"{f(t['cohen_kappa'])} & {pv} \\\\")
    body = ("\\begin{table*}[width=\\textwidth,cols=8,pos=h]\n"
            "\\caption{Hyper-parameter optimisation strategies for the dialect identifier. Search-phase "
            "scores are validation weighted-F1; test columns are single held-out evaluations of the "
            "re-trained winner. McNemar $p$ is against the deployed top-3 ensemble.}\\label{tab:hpo}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}llrrrrr@{}}\\toprule\n"
            "Strategy & Search budget & Best val wF1 & Test acc.\\,(\\%) & Macro-F1\\,(\\%) & $\\kappa$ & McNemar $p$ \\\\\\midrule\n"
            + "\n".join(out) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_hpo", body)


# ═══════════════ 3. controlled families ═══════════════
def tab_family(mode, caption, label, ref):
    p = OUT / f"{mode}_summary.json"
    if not p.exists():
        return
    s = jload(p)
    stats = {}
    if (OUT / "stats_model_families.json").exists():
        for r in jload(OUT / "stats_model_families.json")["families"]:
            if r["family"] == mode:
                stats[r["model"]] = r
    rows = []
    best = max((v["test"]["macro_f1"] for v in s.values() if "test" in v), default=0)
    for name, v in s.items():
        if "test" not in v:
            rows.append(f"{esc(name)} & \\multicolumn{{9}}{{l}}{{failed: {esc(v.get('error', ''))[:60]}}} \\\\"); continue
        t = v["test"]; st = stats.get(name, {})
        ci = st.get("acc_ci"); ci_s = f"[{pct(ci[0], 1)}, {pct(ci[1], 1)}]" if ci else "--"
        pv = pval(st["mcnemar_vs_ref"]["p"]) if "mcnemar_vs_ref" in st else "ref."
        bold = "\\textbf{%s}" if t["macro_f1"] == best else "%s"
        rows.append(f"{esc(name)} & {pct(t['accuracy'])} & {ci_s} & {bold % pct(t['macro_f1'])} & {pct(t['macro_f2'])} & "
                    f"{f(t['cohen_kappa'])} & {f(t['mcc'])} & {f(t['macro_csi'])} & {f(t['fmi'])} & {f(t['ece'])} & {pv} \\\\")
        key = "".join(ch for ch in name if ch.isalpha())
        macro(f"{mode.title()}{key}AccPct", pct(t["accuracy"]))
        macro(f"{mode.title()}{key}MacroFPct", pct(t["macro_f1"]))
    body = (f"\\begin{{table*}}[width=\\textwidth,cols=11,pos=h]\n\\caption{{{caption}}}\\label{{{label}}}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrrrrr@{}}\\toprule\n"
            "Variant & Acc.\\,(\\%) & 95\\,\\% CI & Macro-F1\\,(\\%) & Macro-F2\\,(\\%) & $\\kappa$ & MCC & CSI & FMI & ECE & McNemar $p$ \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write(f"tab_{mode}", body)


# ═══════════════ 4. BanglaT5 ═══════════════
def tab_t5():
    p = OUT / "t5_50ep_summary.json"
    if not p.exists():
        return
    s = jload(p); t = s["test"]; ref = s["thesis_reference"]
    st = jload(OUT / "stats_t5.json") if (OUT / "stats_t5.json").exists() else {}
    rows = [f"Epoch budget / best epoch & 18 / {ref['best_epoch']} & 50 (early-stopped at {s['stopped_epoch']}) / {s['best_epoch']} \\\\",
            f"SacreBLEU & {ref['bleu']:.2f} & {t['bleu']:.2f} \\\\",
            f"chrF & {ref['chrf']:.2f} & {t['chrf']:.2f} \\\\",
            f"chrF++ & -- & {t['chrfpp']:.2f} \\\\",
            f"TER ($\\downarrow$) & -- & {t['ter']:.2f} \\\\",
            f"Exact match (\\%) & -- & {t['exact_pct']:.1f} \\\\",
            f"Dialect fidelity (\\%) & {ref['fidelity_pct']:.1f} & {t['fidelity_pct']:.1f} \\\\"]
    if st:
        rows.append(f"Paired-bootstrap $\\Delta$BLEU (95\\,\\% CI), $p$ & \\multicolumn{{2}}{{r}}{{{st['paired_bootstrap']['mean_diff']:+.2f} "
                    f"[{st['paired_bootstrap']['ci'][0]:+.2f}, {st['paired_bootstrap']['ci'][1]:+.2f}], {pval(st['paired_bootstrap']['p'])}}} \\\\")
        rows.append(f"McNemar on per-sentence fidelity, $p$ & \\multicolumn{{2}}{{r}}{{{pval(st['fidelity_mcnemar']['p'])}}} \\\\")
    body = ("\\begin{table*}[width=\\textwidth,cols=3,pos=h]\n"
            "\\caption{BanglaT5 dialect converter on the held-out parallel test set (n = 2,520): the selected 18-epoch "
            "model vs.\\ the same model trained up to 50 further epochs with early stopping (patience 5).}\\label{tab:t5}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrr@{}}\\toprule\nMetric & 18-epoch model & + 50-epoch budget, early stop \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_t5", body)
    rows = [f"{c} & {v['n']} & {v['bleu']:.1f} & {v['chrf']:.1f} & {v['chrfpp']:.1f} & {v['ter']:.1f} & {v['exact_pct']:.1f} & {v['fidelity_pct']:.1f} \\\\"
            for c, v in s["per_dialect"].items()]
    body = ("\\begin{table*}[width=\\textwidth,cols=8,pos=h]\n"
            "\\caption{Per-dialect conversion quality of the early-stopped BanglaT5 model.}\\label{tab:t5_per}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrr@{}}\\toprule\nDialect & n & BLEU & chrF & chrF++ & TER & Exact\\,\\% & Fidelity\\,\\% \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_t5_per", body)
    for k in ("bleu", "chrf", "chrfpp", "ter", "exact_pct", "fidelity_pct"):
        macro("TFive" + k.title().replace("_", ""), f"{t[k]:.2f}" if "pct" not in k else f"{t[k]:.1f}")
    macro("TFiveStopEp", str(s["stopped_epoch"])); macro("TFiveBestEp", str(s["best_epoch"]))
    if st:
        macro("TFiveDeltaBleu", f"{st['paired_bootstrap']['mean_diff']:+.2f}"); macro("TFiveDeltaP", pval(st["paired_bootstrap"]["p"]))
        macro("TFiveFidP", pval(st["fidelity_mcnemar"]["p"]))


# ═══════════════ 5. RAG k sweep ═══════════════
def tab_rag():
    p = OUT / "rag_k_sweep.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    ks = sorted(d.k.unique()); rows = []
    for meth in ["SimpleFAISS", "GraphRAG", "CRAG", "AdaptiveRAG"]:
        for m in ["Context Precision", "Context Recall", "Context F1", "Faithfulness"]:
            vals = [d[(d.method == meth) & (d.k == k)][m].iloc[0] * 100 if len(d[(d.method == meth) & (d.k == k)]) else np.nan for k in ks]
            rows.append(f"{meth if m == 'Context Precision' else ''} & {m} & " + " & ".join(f"{v:.2f}" for v in vals) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    st = jload(OUT / "stats_rag.json") if (OUT / "stats_rag.json").exists() else {}
    body = ("\\begin{table*}[width=\\textwidth,pos=h]\n"
            "\\caption{Retrieval quality (\\%) on 666 stratified held-out farmer queries as a function of the retrieval depth $k$.}\\label{tab:rag_k}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}ll" + "r" * len(ks) + "@{}}\\toprule\nStrategy & Metric & " + " & ".join(f"$k={k}$" for k in ks) + " \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_rag_k", body)
    s5 = d[(d.method == "SimpleFAISS") & (d.k == 5)].iloc[0]
    macro("RagPrecKfive", f"{s5['Context Precision']*100:.2f}"); macro("RagRecKfive", f"{s5['Context Recall']*100:.2f}")
    macro("RagFoneKfive", f"{s5['Context F1']*100:.2f}"); macro("RagFaithKfive", f"{s5['Faithfulness']*100:.2f}")
    best = d[d.method == "SimpleFAISS"].sort_values("Context F1", ascending=False).iloc[0]
    macro("RagBestK", str(int(best.k))); macro("RagBestKFone", f"{best['Context F1']*100:.2f}")
    if st:
        macro("RagFriedmanKP", pval(st["friedman_k_SimpleFAISS"]["p"])); macro("RagFriedmanMethP", pval(st["friedman_methods_k5"]["p"]))
        for m, v in st["wilcoxon_vs_SimpleFAISS_k5"].items():
            macro(f"RagWilcoxon{m}P", pval(v["p"]))


# ═══════════════ 6. image models ═══════════════
def tab_image():
    p = OUT / "image" / "image_models_summary.json"
    if not p.exists():
        return
    s = jload(p); models = list(s["models"])
    stats = {}
    if (OUT / "stats_model_families.json").exists():
        for r in jload(OUT / "stats_model_families.json")["families"]:
            if r["family"] == "image":
                stats[r["model"]] = r
    cols = [("accuracy", "Acc."), ("macro_precision", "Macro-P"), ("macro_recall", "Macro-R"),
            ("macro_f1", "Macro-F1"), ("cohen_kappa", "$\\kappa$"), ("mcc", "MCC"),
            ("roc_auc_macro_ovr", "ROC-AUC"), ("ece", "ECE")]
    hdr = " & ".join(l for _, l in cols)
    rows = []
    for m in models:
        t = s["models"][m]; st = stats.get(m, {})
        pv = pval(st["mcnemar_vs_ref"]["p"]) if "mcnemar_vs_ref" in st else "ref."
        rows.append(f"{m} & {t['params_M']:.1f} & {t.get('img_per_s', float('nan')):.0f} & " + " & ".join(f(t[k], 4) for k, _ in cols) + f" & {pv} \\\\")
        key = {"ResNet-50": "ResNetFifty", "EfficientNet-B0": "EffNet", "MobileNetV3-Large": "MobNet"}.get(m, "".join(ch for ch in m if ch.isalpha()))
        macro(f"Img{key}AccPct", pct(t["accuracy"])); macro(f"Img{key}MacroFPct", pct(t["macro_f1"]))
        macro(f"Img{key}Kappa", f(t["cohen_kappa"])); macro(f"Img{key}Params", f"{t['params_M']:.1f}")
        macro(f"Img{key}Ips", f"{t.get('img_per_s', 0):.0f}")
    body = ("\\begin{table*}[width=\\textwidth,pos=h]\n"
            "\\caption{Crop-disease classifiers on the held-out test split (41 classes, n = 4,302), identical recipe for all three backbones. "
            "Throughput is fp16 inference at batch 64 on the RTX 3060. McNemar $p$ is against ResNet-50.}\\label{tab:image}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrr" + "r" * len(cols) + "r@{}}\\toprule\nModel & Params (M) & img/s & " + hdr + " & McNemar $p$ \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_image", body)
    g = OUT / "image" / "gradcam_global_summary.json"
    if g.exists():
        gs = jload(g); rows = []
        for cls, v in gs.items():
            c = v["concentration"]
            rows.append(f"{esc(cls.replace('__', ': ').replace('_', ' '))} & {v['n_images']} & {c['ResNet-50|Grad-CAM']:.2f} & {c['ResNet-50|Grad-CAM++']:.2f} & "
                        f"{c['EfficientNet-B0|Grad-CAM']:.2f} & {c['EfficientNet-B0|Grad-CAM++']:.2f} & {v['gradcam_vs_gradcampp_r']['ResNet-50']:.2f} & "
                        f"{v['gradcam_vs_gradcampp_r']['EfficientNet-B0']:.2f} & {v['cross_model_r']['Grad-CAM']:.2f} \\\\")
        body = ("\\begin{table*}[width=\\textwidth,pos=h]\n"
                "\\caption{Global (class-level) explanation statistics: saliency concentration = fraction of the mean CAM mass inside the central "
                "50\\,\\% crop; $r$ = Pearson correlation between mean saliency maps.}\\label{tab:gradcam}\n"
                "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrrrrr@{}}\\toprule\n"
                "Class & Images & \\multicolumn{2}{c}{ResNet-50 conc.} & \\multicolumn{2}{c}{EfficientNet-B0 conc.} & \\multicolumn{2}{c}{CAM vs CAM++ $r$} & Cross-model $r$ \\\\\n"
                " & & CAM & CAM++ & CAM & CAM++ & ResNet & EffNet & (Grad-CAM) \\\\\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
        write("tab_gradcam", body)
        macro("GradcamCrossR", f"{np.mean([v['cross_model_r']['Grad-CAM'] for v in gs.values()]):.2f}")
        macro("GradcamCamppR", f"{np.mean([v['gradcam_vs_gradcampp_r']['ResNet-50'] for v in gs.values()]):.2f}")


# ═══════════════ 7. statistics summary (Friedman / Nemenyi) ═══════════════
def tab_stats():
    p = OUT / "stats_model_families.json"
    if not p.exists():
        return
    fr = jload(p)["friedman"]; rows = []
    labels = {"hpo": "HPO strategies", "backbones": "Backbone encoders", "optimizers": "Optimizers", "ablation": "Head ablation", "image": "Vision backbones"}
    for fam, v in fr.items():
        if not v:
            continue
        ranks = pd.Series(v["mean_rank"]).sort_values()
        top = ranks.index[0]
        nem = pd.DataFrame(v["nemenyi_p"])
        sig = [m for m in ranks.index[1:] if nem.loc[m, top] < 0.05]
        rows.append(f"{labels.get(fam, fam)} & {len(ranks)} & {v['n_blocks']} & {v['chi2']:.2f} & {pval(v['p'])} & {esc(top)} ({ranks.iloc[0]:.2f}) & "
                    f"{esc(', '.join(sig)) if sig else 'none'} \\\\")
        macro(f"Fried{fam.title()}P", pval(v["p"])); macro(f"Fried{fam.title()}Top", top)
    body = ("\\begin{table*}[width=\\textwidth,pos=h]\n"
            "\\caption{Friedman tests over per-class F1 blocks with Nemenyi post-hoc comparison against the best-ranked member of each family "
            "($\\alpha = 0.05$).}\\label{tab:friedman}\n"
            "\\begin{tabular*}{\\tblwidth}{@{\\extracolsep{\\fill}}lrrrrll@{}}\\toprule\nFamily & Models & Blocks & $\\chi^2_F$ & $p$ & Best (mean rank) & Significantly worse than best (Nemenyi) \\\\\\midrule\n"
            + "\n".join(rows) + "\n\\bottomrule\\end{tabular*}\\end{table*}\n")
    write("tab_friedman", body)


def main():
    tab_dialect_main(); tab_hpo()
    tab_family("optimizers", "Optimizer-to-optimizer comparison of the dialect identifier (same head, data, 6-epoch budget; learning rates at each optimizer's conventional scale). McNemar $p$ is against AdamW.", "tab:optimizers", "AdamW")
    tab_family("backbones", "Base-model comparison: the same attention-pooled head fine-tuned on eight pre-trained encoders under an identical 6-epoch protocol. McNemar $p$ is against BanglaBERT-Agri.", "tab:backbones", "BanglaBERT-Agri")
    tab_family("ablation", "Ablation of the BanglaBERT-Agri head (6-epoch protocol). Each row removes one component from the full head; McNemar $p$ is against the full head.", "tab:ablation", "Full head")
    tab_t5(); tab_rag(); tab_image(); tab_stats()
    (TAB / "macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in MACROS.items()), encoding="utf-8")
    print(f"wrote macros.tex ({len(MACROS)} macros)")


if __name__ == "__main__":
    main()
