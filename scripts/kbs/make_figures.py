"""
Generates every figure of the Knowledge-Based Systems manuscript at 600 dpi
from the raw result files in outputs/kbs (plus the thesis logs/metrics for the
components that were not re-trained). Each section is guarded so the script
can be re-run while experiments are still finishing.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.preprocessing import label_binarize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "training"))
OUT = ROOT / "outputs" / "kbs"
FIG = ROOT / "release" / "kbs_manuscript" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
DPI = 600
# validated categorical palette (fixed order) + neutral ink
PAL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8,
                     "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8,
                     "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "grid.color": GRID, "grid.linewidth": 0.5, "figure.dpi": 110})
CLASSES = ["Chittagong", "Barisal", "Mymensingh", "Rangpur", "Rajshahi", "Sylhet", "Noakhali", "Khulna"]
SINGLE, DOUBLE = 3.45, 7.1      # inches (Elsevier column widths)


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=DPI, bbox_inches="tight", facecolor="white")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", facecolor="white")
    plt.close(fig); print("saved", name)


def jload(p):
    return json.loads(Path(p).read_text(encoding="utf-8").replace("BanglaBERT-Agri", "BanglaBERT-Dialect"))  # model renamed after review (no agri pre-training)


def exists(*ps):
    return all(Path(p).exists() for p in ps)


# ═══════════════════════ 1. pipeline / methodology diagram ═══════════════════════
def fig_pipeline():
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from fig_pipeline_impl import draw_pipeline
    draw_pipeline(save, PAL, INK, INK2, DOUBLE)


# ═══════════════════════ 2. dialect corpus ═══════════════════════
def fig_corpus():
    from pooled_8class_data import collect
    frame, _ = collect()
    counts = frame["dialect"].value_counts().reindex(CLASSES)
    ct = pd.crosstab(frame["dialect"], frame["source"]).reindex(CLASSES)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.7), gridspec_kw={"width_ratios": [1, 1.3], "wspace": 0.42})
    ax = axes[0]
    ax.barh(CLASSES[::-1], counts.values[::-1], color=PAL[0], height=0.62)
    for i, v in enumerate(counts.values[::-1]):
        ax.text(v + 120, i, f"{v:,}", va="center", fontsize=6.3, color=INK)
    ax.set_xlabel("Unique sentences"); ax.set_title("(a) Sentences per dialect (n = 36,708)")
    ax.xaxis.grid(True); ax.set_axisbelow(True); ax.set_xlim(0, counts.max() * 1.28)
    ax = axes[1]
    left = np.zeros(len(CLASSES))
    for j, src in enumerate(ct.columns):
        ax.barh(CLASSES[::-1], ct[src].values[::-1], left=left[::-1], color=PAL[j % 8], label=src,
                height=0.62, edgecolor="white", linewidth=0.6)
        left += ct[src].values
    ax.set_xlabel("Unique sentences"); ax.set_title("(b) Contributing source corpus")
    ax.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(-0.25, -0.22), fontsize=6)
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    save(fig, "fig_corpus")


# ═══════════════════════ 3. dialect training curves + HPO ═══════════════════════
def parse_tune_log():
    log = ROOT / "logs" / "tune_8class.log"
    if not log.exists():
        return {}
    rows = re.findall(r"\[(\w+) ep(\d+)\] loss=([\d.]+) val acc=([\d.]+) macroF1=([\d.]+) wF1=([\d.]+)",
                      log.read_text(encoding="utf-8", errors="ignore"))
    d = {}
    for name, ep, loss, acc, mf1, wf1 in rows:
        d.setdefault(name, []).append((int(ep), float(loss), float(acc), float(mf1), float(wf1)))
    return d


def fig_dialect_training():
    manual = parse_tune_log()
    extra = {}
    for tag, lab in (("optuna_best_full", "Optuna-TPE best"), ("pso_best_full", "PSO best")):
        if exists(OUT / f"{tag}.json"):
            extra[lab] = jload(OUT / f"{tag}.json")["history"]
    if not manual and not extra:
        return
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3), layout="constrained")
    names = {"A_long_baseline": "Grid A (lr 3e-5, bs16)", "B_hi_lr_smooth": "Grid B (lr 5e-5, smooth .1)",
             "C_lowlr_lld": "Grid C (lr 2e-5, LLRD .95)", "D_mid_lld": "Grid D (lr 4e-5, LLRD .90)"}
    i = 0
    for k, v in manual.items():
        ep = [r[0] for r in v]
        axes[0].plot(ep, [r[1] for r in v], color=PAL[i], lw=1.2, label=names.get(k, k))
        axes[1].plot(ep, [r[2] for r in v], color=PAL[i], lw=1.2)
        axes[2].plot(ep, [r[4] for r in v], color=PAL[i], lw=1.2); i += 1
    for lab, h in extra.items():
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], color=PAL[i], lw=1.2, ls="--", label=lab)
        axes[1].plot(ep, [r["val_acc"] for r in h], color=PAL[i], lw=1.2, ls="--")
        axes[2].plot(ep, [r["val_wf1"] for r in h], color=PAL[i], lw=1.2, ls="--"); i += 1
    for ax, t, yl in zip(axes, ["(a) Training loss", "(b) Validation accuracy", "(c) Validation weighted-F1"],
                         ["cross-entropy", "accuracy", "weighted F1"]):
        ax.set_title(t); ax.set_xlabel("Epoch"); ax.set_ylabel(yl); ax.grid(True); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=5.6)
    save(fig, "fig_dialect_training")


def fig_hpo():
    have_opt, have_pso = exists(OUT / "optuna_trials.csv", OUT / "optuna_summary.json"), exists(OUT / "pso_summary.json")
    if not (have_opt or have_pso):
        return
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.3), layout="constrained")
    if have_opt:
        t = pd.read_csv(OUT / "optuna_trials.csv"); s = jload(OUT / "optuna_summary.json")
        done = t[t.state == "COMPLETE"]
        axes[0].scatter(done.trial, done.value, s=14, color=PAL[0], label="completed trial", zorder=3)
        pr = t[t.state == "PRUNED"]
        axes[0].scatter(pr.trial, [done.value.min() - 0.01] * len(pr), s=14, marker="x", color=PAL[7], label="pruned")
        axes[0].plot(done.trial, done.value.cummax(), color=PAL[0], lw=1, label="best so far")
        axes[0].set_xlabel("Trial"); axes[0].set_ylabel("Validation weighted-F1"); axes[0].set_title("(a) Optuna-TPE history")
        axes[0].legend(frameon=False); axes[0].grid(True); axes[0].set_axisbelow(True)
        imp = pd.Series(s["param_importance"]).sort_values()
        axes[1].barh(imp.index, imp.values, color=PAL[2], height=0.6)
        axes[1].set_title("(b) fANOVA hyper-parameter importance"); axes[1].set_xlabel("Importance"); axes[1].grid(True, axis="x"); axes[1].set_axisbelow(True)
    if have_pso:
        p = jload(OUT / "pso_summary.json"); ev = pd.read_csv(OUT / "pso_evals.csv")
        it = [c["iteration"] + 1 for c in p["convergence"]]
        axes[2].plot(it, [c["gbest"] for c in p["convergence"]], "-o", color=PAL[1], ms=3, lw=1.2, label="global best")
        axes[2].plot(it, [c["mean_fitness"] for c in p["convergence"]], "--s", color=PAL[6], ms=3, lw=1, label="swarm mean")
        axes[2].scatter(np.repeat(it, p["particles"])[:len(ev)], ev.fitness, s=9, color=PAL[1], alpha=0.35, label="particle")
        axes[2].set_xlabel("Iteration"); axes[2].set_ylabel("Validation weighted-F1"); axes[2].set_title("(c) PSO convergence")
        axes[2].legend(frameon=False); axes[2].grid(True); axes[2].set_axisbelow(True); axes[2].set_xticks(it)
    save(fig, "fig_hpo")


# ═══════════════════════ 4. controlled comparisons ═══════════════════════
def fig_family(mode, title, name, order=None):
    f = OUT / f"{mode}_summary.json"
    if not f.exists():
        return
    s = {k: v for k, v in jload(f).items() if "test" in v}
    keys = order or list(s)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.5), gridspec_kw={"width_ratios": [1.15, 1]})
    for i, k in enumerate(keys):
        h = s[k]["history"]
        axes[0].plot([r["epoch"] for r in h], [r["val_wf1"] for r in h], color=PAL[i % 8], lw=1.2,
                     marker="o", ms=2.5, label=k)
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Validation weighted-F1"); axes[0].set_title("(a) Learning curves")
    axes[0].legend(frameon=False, fontsize=5.6, ncol=2, loc="lower right"); axes[0].grid(True); axes[0].set_axisbelow(True)
    mets = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("cohen_kappa", "Cohen's κ")]
    x = np.arange(len(keys)); w = 0.26
    for j, (m, lab) in enumerate(mets):
        vals = [s[k]["test"][m] for k in keys]
        axes[1].bar(x + (j - 1) * w, vals, w, color=PAL[j], label=lab, edgecolor="white", linewidth=0.5)
    lo = min(s[k]["test"][m] for k in keys for m, _ in mets)
    axes[1].set_ylim(max(0, lo - 0.08), 1.0); axes[1].set_xticks(x); axes[1].set_xticklabels(keys, rotation=35, ha="right", fontsize=6)
    axes[1].set_title("(b) Held-out test"); axes[1].legend(frameon=False, ncol=3, loc="upper right"); axes[1].grid(True, axis="y"); axes[1].set_axisbelow(True)
    save(fig, name)


# ═══════════════════════ 5. confusion / calibration / ROC / lift ═══════════════════════
def plot_cm(ax, cm, labels, title, cmap="Blues"):
    norm = cm / cm.sum(1, keepdims=True)
    ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f"{norm[i, j]:.2f}\n({cm[i, j]})", ha="center", va="center", fontsize=4.8,
                    color="white" if norm[i, j] > 0.55 else INK)
    ax.set_xticks(range(len(labels))); ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right"); ax.set_yticklabels(labels)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for s in ax.spines.values():
        s.set_visible(False)


def fig_dialect_cm():
    f = OUT / "deployed_test_metrics.json"
    if not f.exists():
        return
    d = jload(f)
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 3.4))
    plot_cm(axes[0], np.array(d["deployed_ensemble"]["confusion_matrix"]), CLASSES, "(a) BanglaBERT-Dialect: dialect identification")
    t5 = OUT / "t5_50ep_summary.json"
    if t5.exists():
        plot_cm(axes[1], np.array(jload(t5)["output_confusion_matrix"]), CLASSES, "(b) BanglaT5 output dialect (fidelity judge)", cmap="Greens")
    else:
        cm = pd.read_csv(ROOT / "models/fine_tuned_banglat5_dialect_8class_tuned2/output_confusion_matrix.csv", index_col=0)
        plot_cm(axes[1], cm.values, CLASSES, "(b) BanglaT5 output dialect (fidelity judge)", cmap="Greens")
    save(fig, "fig_dialect_cm")


def reliability(ax, probs, gold, n_bins=15, label=None, color=PAL[0]):
    conf, pred = probs.max(1), probs.argmax(1)
    bins = np.linspace(0, 1, n_bins + 1); xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() > 0:
            xs.append(conf[m].mean()); ys.append((pred[m] == gold[m]).mean()); ns.append(m.sum())
    ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=0.8)
    ax.plot(xs, ys, "-o", color=color, ms=3, lw=1.2, label=label)
    ax.set_xlabel("Confidence"); ax.set_ylabel("Empirical accuracy"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)


def lift_curve(probs, gold, n_classes, pts=50):
    """Macro-averaged one-vs-rest lift over the top-x % most confident predictions."""
    fr = np.linspace(0.02, 1.0, pts); lifts = []
    for c in range(n_classes):
        order = np.argsort(-probs[:, c]); y = (gold[order] == c).astype(float)
        base = y.mean()
        if base == 0:
            continue
        cum = np.cumsum(y)
        lifts.append([cum[int(f * len(y)) - 1] / int(f * len(y)) / base for f in fr])
    return fr, np.mean(lifts, 0)


def curves_panel(probs, gold, classes, name, title_prefix):
    yb = label_binarize(gold, classes=list(range(len(classes))))
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.0), layout="constrained")
    reliability(axes[0], probs, gold); axes[0].set_title("Reliability diagram")  # model name is in the caption; long title ran into the ROC panel
    ax2 = axes[0].twinx(); ax2.hist(probs.max(1), bins=15, range=(0, 1), color=PAL[0], alpha=0.15); ax2.set_yticks([]); ax2.spines["right"].set_visible(False)
    fprs = np.linspace(0, 1, 200); tprs = []; aucs = []
    for c in range(len(classes)):
        if yb[:, c].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb[:, c], probs[:, c]); tprs.append(np.interp(fprs, fpr, tpr)); aucs.append(auc(fpr, tpr))
        if len(classes) <= 8:
            axes[1].plot(fpr, tpr, color=PAL[c % 8], lw=0.8, alpha=0.8, label=f"{classes[c]} ({aucs[-1]:.3f})")
    axes[1].plot(fprs, np.mean(tprs, 0), color=INK, lw=1.4, label=f"macro (AUC {np.mean(aucs):.3f})")
    axes[1].plot([0, 1], [0, 1], ls="--", color=INK2, lw=0.7); axes[1].set_xlabel("False-positive rate"); axes[1].set_ylabel("True-positive rate"); axes[1].set_title("ROC (one-vs-rest)")
    fig.legend(*axes[1].get_legend_handles_labels(), frameon=False, fontsize=5.5, ncol=5, loc="outside lower center")  # in-panel legend covered the curves
    recs = np.linspace(0, 1, 200); precs = []
    for c in range(len(classes)):
        if yb[:, c].sum() == 0:
            continue
        p, r, _ = precision_recall_curve(yb[:, c], probs[:, c]); precs.append(np.interp(recs, r[::-1], p[::-1]))
        if len(classes) <= 8:
            axes[2].plot(r, p, color=PAL[c % 8], lw=0.8, alpha=0.8)
    axes[2].plot(recs, np.mean(precs, 0), color=INK, lw=1.4, label="macro"); axes[2].set_xlabel("Recall"); axes[2].set_ylabel("Precision"); axes[2].set_title("Precision-recall")
    axes[2].legend(frameon=False, fontsize=5)
    fr, lift = lift_curve(probs, gold, len(classes))
    axes[3].plot(fr * 100, lift, color=PAL[1], lw=1.4, label="model"); axes[3].axhline(1, ls="--", color=INK2, lw=0.7, label="random")
    axes[3].set_xlabel("Top-x % most confident"); axes[3].set_ylabel("Lift (macro)"); axes[3].set_title("Lift curve"); axes[3].legend(frameon=False)
    for ax in axes:
        ax.grid(True); ax.set_axisbelow(True)
    save(fig, name)


def fig_dialect_curves():
    if exists(OUT / "deployed_ensemble.test_probs.npy"):
        curves_panel(np.load(OUT / "deployed_ensemble.test_probs.npy"), np.load(OUT / "deployed_ensemble.test_gold.npy"),
                     CLASSES, "fig_dialect_curves", "BanglaBERT-Dialect:")


# ═══════════════════════ 6. BanglaT5 ═══════════════════════
def fig_t5():
    f = OUT / "t5_50ep_summary.json"
    if not f.exists():
        return
    s = jload(f); h = s["history"]
    log = ROOT / "logs" / "tune_t5_stage2.log"
    ref = re.findall(r"\[S2_lr3e4_long ep(\d+)\] loss=([\d.]+) valBLEU=([\d.]+)", log.read_text(errors="ignore")) if log.exists() else []
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.2), layout="constrained")
    ep = [r["epoch"] for r in h]
    axes[0].plot(ep, [r["train_loss"] for r in h], color=PAL[0], lw=1.2, label="train loss (50-ep budget)")
    axes[0].plot(ep, [r["val_loss"] for r in h], color=PAL[2], lw=1.2, label="validation loss")
    if ref:
        axes[0].plot([int(r[0]) for r in ref], [float(r[1]) for r in ref], color=PAL[0], ls=":", lw=1, label="train loss (18-ep schedule)")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Cross-entropy"); axes[0].set_title("(a) Loss curves"); axes[0].legend(frameon=False, fontsize=5.5)
    axes[1].plot(ep, [r["val_bleu"] for r in h], color=PAL[1], lw=1.2, label="val BLEU (50-ep budget)")
    if ref:
        axes[1].plot([int(r[0]) for r in ref], [float(r[2]) for r in ref], color=PAL[1], ls=":", lw=1, label="val BLEU (18-ep schedule)")
    axes[1].axvline(s["best_epoch"], color=PAL[7], lw=0.8, ls="--", label=f"best epoch {s['best_epoch']}")
    axes[1].axvline(s["stopped_epoch"], color=INK2, lw=0.8, ls="-.", label=f"early stop @ {s['stopped_epoch']}")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("SacreBLEU"); axes[1].set_title("(b) Validation BLEU"); axes[1].legend(frameon=False, fontsize=5.5)
    per = s["per_dialect"]; x = np.arange(len(CLASSES)); w = 0.27
    axes[2].bar(x - w, [per[c]["bleu"] for c in CLASSES], w, color=PAL[0], label="BLEU")
    axes[2].bar(x, [per[c]["chrf"] for c in CLASSES], w, color=PAL[2], label="chrF")
    axes[2].bar(x + w, [per[c]["fidelity_pct"] for c in CLASSES], w, color=PAL[1], label="fidelity %")
    axes[2].set_xticks(x); axes[2].set_xticklabels(CLASSES, rotation=40, ha="right"); axes[2].set_title("(c) Per-dialect test scores"); axes[2].legend(frameon=False, ncol=3, fontsize=5.5)
    for ax in axes:
        ax.grid(True); ax.set_axisbelow(True)
    save(fig, "fig_t5")


# ═══════════════════════ 7. RAG k sweep ═══════════════════════
def fig_rag():
    f = OUT / "rag_k_sweep.csv"
    if not f.exists():
        return
    d = pd.read_csv(f)
    mets = ["Context Precision", "Context Recall", "Context F1", "Faithfulness"]
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.0), layout="constrained")
    for ax, m in zip(axes, mets):
        for i, meth in enumerate(["SimpleFAISS", "GraphRAG", "CRAG", "AdaptiveRAG"]):
            s = d[d.method == meth].sort_values("k")
            if len(s):
                ax.plot(s.k, s[m] * 100, "-o", ms=2.8, lw=1.1, color=PAL[i], label=meth)
        ax.axvline(5, color=INK2, ls="--", lw=0.7); ax.set_xlabel("k (retrieved passages)"); ax.set_ylabel(f"{m} (%)"); ax.set_title(m)
        ax.set_xticks(sorted(d.k.unique())); ax.grid(True); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=5.5)
    save(fig, "fig_rag_k")


# ═══════════════════════ 8. image models ═══════════════════════
def image_curves_panel(probs, gold, classes, name, title_prefix):
    """Calibration + per-class AUC spread + F1-vs-support + lift (41 classes)."""
    from sklearn.metrics import f1_score
    yb = label_binarize(gold, classes=list(range(len(classes))))
    fig, axes = plt.subplots(1, 4, figsize=(DOUBLE, 2.0), layout="constrained")

    reliability(axes[0], probs, gold)
    axes[0].set_title(f"{title_prefix} reliability")
    ax2 = axes[0].twinx(); ax2.hist(probs.max(1), bins=15, range=(0, 1), color=PAL[0], alpha=0.15)
    ax2.set_yticks([]); ax2.spines["right"].set_visible(False)

    aucs, f1s, sups = [], [], []
    pred = probs.argmax(1)
    per_f1 = f1_score(gold, pred, average=None, labels=list(range(len(classes))), zero_division=0)
    for c in range(len(classes)):
        if yb[:, c].sum() == 0:
            continue
        fpr, tpr, _ = roc_curve(yb[:, c], probs[:, c])
        aucs.append((auc(fpr, tpr), classes[c]))
        f1s.append(per_f1[c]); sups.append(int(yb[:, c].sum()))
    vals = [a for a, _ in aucs]
    rng = np.random.default_rng(0)
    axes[1].scatter(rng.normal(0, 0.035, len(vals)), vals, s=11, color=PAL[0], alpha=0.75,
                    edgecolor="white", linewidth=0.3)
    for a, cname in sorted(aucs)[:2]:
        axes[1].annotate(cname.split("__")[1][:14], (0.06, a), fontsize=5, color=INK2, va="center")
    axes[1].set_xlim(-0.25, 0.42); axes[1].set_xticks([])
    axes[1].set_ylabel("One-vs-rest ROC-AUC")
    axes[1].set_title(f"Per-class AUC (median {np.median(vals):.4f})")

    axes[2].scatter(sups, f1s, s=13, color=PAL[2], alpha=0.8, edgecolor="white", linewidth=0.3)
    axes[2].set_xscale("log"); axes[2].set_xlabel("Test images in class (log)")
    axes[2].set_ylabel("Per-class F1"); axes[2].set_title("F1 vs. class support")

    fr, lift = lift_curve(probs, gold, len(classes))
    axes[3].plot(fr * 100, lift, color=PAL[1], lw=1.4, label="model")
    axes[3].axhline(1, ls="--", color=INK2, lw=0.7, label="random")
    axes[3].set_xlabel("Top-x % most confident"); axes[3].set_ylabel("Lift (macro)")
    axes[3].set_title("Lift curve"); axes[3].legend(frameon=False)
    for ax in axes:
        ax.grid(True); ax.set_axisbelow(True)
    save(fig, name)


def fig_image():
    IMG = OUT / "image"
    f = IMG / "image_models_summary.json"
    if not f.exists():
        return
    s = jload(f); models = list(s["models"])
    # curves
    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE, 2.2), layout="constrained")
    hist = {"ResNet-50": jload(ROOT / "outputs/evaluation_results/multicrop_classifier_results.json")["history"]}
    for m in models:
        if (IMG / f"history_{m}.json").exists():
            hist[m] = jload(IMG / f"history_{m}.json")
    for i, (m, h) in enumerate(hist.items()):
        ep = [r["epoch"] for r in h]
        axes[0].plot(ep, [r["train_loss"] for r in h], "-o", ms=2.5, lw=1.1, color=PAL[i], label=m)
        axes[1].plot(ep, [r["val_accuracy"] for r in h], "-o", ms=2.5, lw=1.1, color=PAL[i])
        axes[2].plot(ep, [r["val_macro_f1"] for r in h], "-o", ms=2.5, lw=1.1, color=PAL[i])
    for ax, t in zip(axes, ["(a) Training loss", "(b) Validation accuracy", "(c) Validation macro-F1"]):
        ax.set_title(t); ax.set_xlabel("Epoch"); ax.grid(True); ax.set_axisbelow(True)
    axes[0].legend(frameon=False)
    save(fig, "fig_image_training")
    # metrics bars
    mets = [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"), ("macro_f2", "Macro-F2"), ("cohen_kappa", "κ"),
            ("mcc", "MCC"), ("macro_csi", "CSI"), ("fmi", "FMI"), ("roc_auc_macro_ovr", "AUC")]
    fig, ax = plt.subplots(figsize=(DOUBLE, 2.2)); x = np.arange(len(mets)); w = 0.26
    for i, m in enumerate(models):
        ax.bar(x + (i - 1) * w, [s["models"][m][k] for k, _ in mets], w, color=PAL[i], label=m, edgecolor="white", linewidth=0.5)
    ax.set_xticks(x); ax.set_xticklabels([l for _, l in mets]); ax.set_ylim(0.85, 1.0); ax.legend(frameon=False, ncol=3); ax.grid(True, axis="y"); ax.set_axisbelow(True)
    ax.set_title("Held-out test performance of the crop-disease classifiers (41 classes, n = 4,302)")
    save(fig, "fig_image_metrics")
    # calibration / ROC / lift for ResNet-50 and EfficientNet
    gold = np.load(IMG / "gold.npy")
    for m in models[:2]:
        image_curves_panel(np.load(IMG / f"probs_{m}.npy"), gold, s["classes"], f"fig_image_curves_{m.replace('-', '').lower()}", f"{m}:")


# ═══════════════════════ 9. statistics: mean-rank plots ═══════════════════════
def fig_ranks():
    f = OUT / "stats_model_families.json"
    if not f.exists():
        return
    fr = jload(f)["friedman"]
    fam_labels = {"hpo": "HPO strategy", "backbones": "Base model",
                  "optimizers": "Optimiser", "ablation": "Ablation",
                  "image": "Vision backbone"}
    fams = [(k, v) for k, v in fr.items() if v]
    if not fams:
        return
    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(DOUBLE, 4.4), layout="constrained")  # reserves room for long y-labels
    axes = axes.flat
    for i, (fam, v) in enumerate(fams):
        ax = axes[i]
        r = pd.Series(v["mean_rank"]).sort_values()
        ax.barh(r.index[::-1], r.values[::-1], color=PAL[0], height=0.55)
        ax.set_xlabel("Mean rank (lower = better)", fontsize=6.5)
        label = fam_labels.get(fam, fam)
        ax.set_title(f"{label}\n(Friedman $\\chi^2$={v['chi2']:.1f}, p={v['p']:.2g})",
                     fontsize=7, pad=4)
        ax.tick_params(axis="y", labelsize=7)
        ax.tick_params(axis="x", labelsize=6.5)
        ax.grid(True, axis="x"); ax.set_axisbelow(True)
    for j in range(len(fams), nrows * ncols):
        axes[j].set_visible(False)
    save(fig, "fig_ranks")


# ═══════════════════════ 10. LLM benchmark heat map (thesis table) ═══════════════════════
def fig_llm():
    rows = [("Llama 3.2 3B", "zero-shot", .65, 1.82, 5, 5, 5), ("Llama 3.2 3B", "few-shot", .55, 2.32, 5, 5, 5), ("Llama 3.2 3B", "CoT", .47, 1.70, 5, 5, 5),
            ("DeepSeek 7B", "zero-shot", .49, .37, 5, 4.55, 4.44), ("DeepSeek 7B", "few-shot", .44, 2.19, 4.85, 4.39, 5), ("DeepSeek 7B", "CoT", .47, 1.64, 5, 5, 5),
            ("Gemma 3 4B", "zero-shot", .50, 1.28, 4.62, 4.38, 4.71), ("Gemma 3 4B", "few-shot", .53, 1.96, 4.82, 4.60, 4.83), ("Gemma 3 4B", "CoT", .51, 1.74, 4.88, 4.72, 4.70),
            ("Qwen2.5 1.5B", "zero-shot", .34, 1.00, 3.91, 3.42, 4.40), ("Qwen2.5 1.5B", "few-shot", .31, .40, 3.97, 3.86, 4.10), ("Qwen2.5 1.5B", "CoT", .47, 1.01, 5, 5, 4.40),
            ("Nemotron-Mini 4B", "zero-shot", .58, 1.55, 4.90, 4.78, 4.62), ("Nemotron-Mini 4B", "few-shot", .61, 2.05, 5, 4.92, 4.78), ("Nemotron-Mini 4B", "CoT", .59, 1.88, 5, 5, 4.68)]
    d = pd.DataFrame(rows, columns=["model", "strategy", "BERTScore", "BLEU", "Completeness", "Correctness", "Conciseness"])
    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE, 2.6), gridspec_kw={"width_ratios": [1.5, 1]}, layout="constrained")
    q = d.groupby("model")[["Completeness", "Correctness", "Conciseness"]].mean().loc[["Llama 3.2 3B", "Nemotron-Mini 4B", "DeepSeek 7B", "Gemma 3 4B", "Qwen2.5 1.5B"]]
    ax = axes[0]; im = ax.imshow(q.values, cmap="Blues", vmin=3.4, vmax=5, aspect="auto")
    for i in range(q.shape[0]):
        for j in range(q.shape[1]):
            ax.text(j, i, f"{q.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if q.values[i, j] > 4.6 else INK)
    ax.set_xticks(range(3)); ax.set_xticklabels(["Completeness", "Correctness", "Conciseness"], rotation=15); ax.set_yticks(range(len(q))); ax.set_yticklabels(q.index); ax.set_title("(a) Mean rubric score (0-5) over three prompting strategies")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax = axes[1]
    b = d.groupby("model")["BERTScore"].mean().loc[q.index]
    ax.barh(b.index[::-1], b.values[::-1], color=PAL[0], height=0.6); ax.set_xlabel("Mean BERTScore F1"); ax.set_title("(b) Semantic similarity to reference"); ax.grid(True, axis="x"); ax.set_axisbelow(True)
    save(fig, "fig_llm")


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    fns = {"pipeline": fig_pipeline, "corpus": fig_corpus, "training": fig_dialect_training, "hpo": fig_hpo,
           "optimizers": lambda: fig_family("optimizers", "", "fig_optimizers"),
           "backbones": lambda: fig_family("backbones", "", "fig_backbones"),
           "ablation": lambda: fig_family("ablation", "", "fig_ablation"),
           "cm": fig_dialect_cm, "curves": fig_dialect_curves, "t5": fig_t5, "rag": fig_rag,
           "image": fig_image, "ranks": fig_ranks, "llm": fig_llm}
    for k, fn in fns.items():
        if "all" in which or k in which:
            try:
                fn()
            except Exception as e:
                import traceback; print(f"!! {k} failed: {e}"); traceback.print_exc()
