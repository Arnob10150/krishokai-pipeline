"""
Experiment 10 - statistical validation of every comparison in the manuscript.

  * deployed BanglaBERT-Agri ensemble and the thesis' manual-grid single model
    are re-scored on TEST so the extended metric suite and the significance
    tests cover the final model too
  * bootstrap 95 % CIs (1,000 resamples) for accuracy / macro-F1 / kappa
  * McNemar test (continuity-corrected chi-square) for every model vs. the
    reference model of its family (backbones, optimizers, ablation, HPO, image)
  * Friedman test over per-class F1 blocks + Nemenyi post-hoc across a family
  * RAG: Wilcoxon signed-rank on per-query context-F1 (k = 5) and Friedman
    across strategies and across k
  * BanglaT5: paired bootstrap on corpus BLEU and McNemar on per-sentence
    dialect fidelity between the 18-epoch (thesis) and 50-epoch models
Outputs -> outputs/kbs/stats_*.json / .csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sacrebleu
import scikit_posthocs as sp
import torch
from scipy import stats
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from statsmodels.stats.contingency_tables import mcnemar
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import (BANGLABERT_AGRI_BACKBONE, CLASSES, DEVICE, DS, OUT, ROOT,  # noqa: E402
                            extended_metrics, load_splits, run_probs, utf8_stdout)
from src.krishokai.dialect_classifier import AgriDialectClassifier  # noqa: E402

utf8_stdout()
RNG = np.random.default_rng(0)
N_BOOT = 1000


# ───────────────────────── helpers ─────────────────────────
def boot_ci(gold, pred, fn, n=N_BOOT):
    idx = np.arange(len(gold)); vals = []
    for _ in range(n):
        s = RNG.choice(idx, len(idx), replace=True)
        vals.append(fn(gold[s], pred[s]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def mcnemar_test(gold, pred_a, pred_b):
    a_ok, b_ok = pred_a == gold, pred_b == gold
    n01 = int((a_ok & ~b_ok).sum()); n10 = int((~a_ok & b_ok).sum())
    res = mcnemar([[int((a_ok & b_ok).sum()), n01], [n10, int((~a_ok & ~b_ok).sum())]],
                  exact=False, correction=True)
    return {"n_ref_only_correct": n01, "n_other_only_correct": n10,
            "chi2": float(res.statistic), "p": float(res.pvalue)}


def family_stats(name, members: dict, ref: str, classes):
    """members: {model_name: (gold, probs)}; ref = reference model name."""
    rows, per_class_f1 = [], {}
    g_ref, p_ref = members[ref]
    for m, (g, p) in members.items():
        pred = p.argmax(1)
        f1c = f1_score(g, pred, average=None, labels=list(range(len(classes))))
        per_class_f1[m] = f1c
        row = {"family": name, "model": m,
               "accuracy": accuracy_score(g, pred), "macro_f1": f1c.mean(),
               "kappa": cohen_kappa_score(g, pred)}
        row["acc_ci"] = boot_ci(g, pred, accuracy_score)
        row["macro_f1_ci"] = boot_ci(g, pred, lambda a, b: f1_score(a, b, average="macro"))
        if m != ref:
            row["mcnemar_vs_ref"] = mcnemar_test(g, p_ref.argmax(1), pred)
            # paired bootstrap on the accuracy difference
            idx = np.arange(len(g)); d = []
            for _ in range(N_BOOT):
                s = RNG.choice(idx, len(idx), replace=True)
                d.append(accuracy_score(g[s], pred[s]) - accuracy_score(g[s], p_ref.argmax(1)[s]))
            d = np.array(d)
            row["acc_diff_vs_ref"] = float(accuracy_score(g, pred) - accuracy_score(g, p_ref.argmax(1)))
            row["acc_diff_ci"] = (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))
            row["paired_boot_p"] = float(2 * min((d <= 0).mean(), (d >= 0).mean()))
        rows.append(row)
    fried = None
    if len(members) >= 3:
        mat = np.array([per_class_f1[m] for m in members])          # models x classes
        st, p = stats.friedmanchisquare(*mat)
        nem = sp.posthoc_nemenyi_friedman(mat.T)                        # blocks x models
        nem.index = nem.columns = list(members)
        ranks = pd.DataFrame(mat.T, columns=list(members)).rank(axis=1, ascending=False).mean()
        fried = {"chi2": float(st), "p": float(p), "n_blocks": int(mat.shape[1]),
                 "mean_rank": ranks.to_dict(), "nemenyi_p": nem.round(4).to_dict()}
    return rows, fried


def load_run(tag):
    j = json.loads((OUT / f"{tag}.json").read_text(encoding="utf-8"))
    return (np.load(OUT / f"{tag}.test_gold.npy"), np.load(OUT / f"{tag}.test_probs.npy")), j


# ───────────────────── deployed ensemble + manual grid on TEST ─────────────────────
train_core, val, test, _, _ = load_splits()
CLS_DIR = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
meta = json.loads((CLS_DIR / "metrics.json").read_text(encoding="utf-8"))
topk = int(meta["selected"].rsplit("top", 1)[1])
tok = AutoTokenizer.from_pretrained(CLS_DIR)
test_loader = DataLoader(DS(test, tok, 64), batch_size=128)
member_probs = {}
for e in meta["leaderboard"]:
    m = AgriDialectClassifier(BANGLABERT_AGRI_BACKBONE, num_labels=len(CLASSES)).to(DEVICE)
    m.load_state_dict(torch.load(CLS_DIR / f"ckpt_{e['name']}.pt", map_location=DEVICE))
    p, g, _ = run_probs(m, test_loader); member_probs[e["name"]] = p
    del m; torch.cuda.empty_cache()
gold = g
ens = np.mean([member_probs[e["name"]] for e in meta["leaderboard"][:topk]], 0)
single = member_probs[meta["leaderboard"][0]["name"]]
np.save(OUT / "deployed_ensemble.test_probs.npy", ens); np.save(OUT / "deployed_ensemble.test_gold.npy", gold)
np.save(OUT / "manual_grid_single.test_probs.npy", single)
dep_metrics = extended_metrics(gold, ens); single_metrics = extended_metrics(gold, single)
json.dump({"deployed_ensemble": dep_metrics, "manual_grid_single": single_metrics,
           "members": {k: extended_metrics(gold, v) for k, v in member_probs.items()}},
          open(OUT / "deployed_test_metrics.json", "w"), indent=1, default=float)
print(f"deployed ensemble TEST acc={dep_metrics['accuracy']:.4f} mF1={dep_metrics['macro_f1']:.4f} "
      f"kappa={dep_metrics['cohen_kappa']:.4f} MCC={dep_metrics['mcc']:.4f}", flush=True)

all_rows, all_fried = [], {}

# ── HPO family: manual grid (single + ensemble) vs Optuna vs PSO ──
hpo = {"Manual grid (single)": (gold, single), "Manual grid (top-3 ensemble)": (gold, ens)}
for tag, label in (("optuna_best_full", "Optuna-TPE"), ("pso_best_full", "PSO")):
    if (OUT / f"{tag}.json").exists():
        (gg, pp), _ = load_run(tag); assert (gg == gold).all(); hpo[label] = (gold, pp)
rows, fr = family_stats("hpo", hpo, "Manual grid (top-3 ensemble)", CLASSES)
all_rows += rows; all_fried["hpo"] = fr

# ── controlled families from exp3 ──
for fam, ref in (("backbones", "BanglaBERT-Agri"), ("optimizers", "AdamW"), ("ablation", "Full head")):
    sfile = OUT / f"{fam}_summary.json"
    if not sfile.exists():
        continue
    summ = json.loads(sfile.read_text(encoding="utf-8"))
    members = {}
    for name, v in summ.items():
        if "tag" in v:
            (gg, pp), _ = load_run(v["tag"]); members[name] = (gg, pp)
    if ref in members:
        rows, fr = family_stats(fam, members, ref, CLASSES); all_rows += rows; all_fried[fam] = fr

# ── image family ──
IMG = OUT / "image"
if (IMG / "image_models_summary.json").exists():
    isum = json.loads((IMG / "image_models_summary.json").read_text())
    ig = np.load(IMG / "gold.npy")
    members = {m: (ig, np.load(IMG / f"probs_{m}.npy")) for m in isum["models"]}
    rows, fr = family_stats("image", members, "ResNet-50", isum["classes"])
    all_rows += rows; all_fried["image"] = fr

pd.DataFrame(all_rows).to_csv(OUT / "stats_model_families.csv", index=False)
json.dump({"families": all_rows, "friedman": all_fried}, open(OUT / "stats_model_families.json", "w"),
          indent=1, default=float)

# ── RAG ──
rag = {}
if (OUT / "rag_k_sweep_detailed.csv").exists():
    d = pd.read_csv(OUT / "rag_k_sweep_detailed.csv")
    d5 = d[d.k == 5].pivot(index="query_idx", columns="method", values="Context F1")
    rag["wilcoxon_vs_SimpleFAISS_k5"] = {}
    for m in d5.columns:
        if m != "SimpleFAISS":
            diff = d5["SimpleFAISS"] - d5[m]
            if (diff != 0).any():
                st, p = stats.wilcoxon(d5["SimpleFAISS"], d5[m], zero_method="wilcox")
                rag["wilcoxon_vs_SimpleFAISS_k5"][m] = {"W": float(st), "p": float(p),
                                                        "mean_diff": float(diff.mean()),
                                                        "n_nonzero": int((diff != 0).sum())}
    st, p = stats.friedmanchisquare(*[d5[c].to_numpy() for c in d5.columns])
    rag["friedman_methods_k5"] = {"chi2": float(st), "p": float(p), "n_queries": int(len(d5))}
    ds = d[d.method == "SimpleFAISS"].pivot(index="query_idx", columns="k", values="Context F1")
    st, p = stats.friedmanchisquare(*[ds[c].to_numpy() for c in ds.columns])
    rag["friedman_k_SimpleFAISS"] = {"chi2": float(st), "p": float(p),
                                     "mean_by_k": {int(k): float(v) for k, v in ds.mean().items()}}
    json.dump(rag, open(OUT / "stats_rag.json", "w"), indent=1)

# ── BanglaT5: 18-epoch thesis model vs 50-epoch early-stopped model ──
t5 = {}
p18 = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_tuned2" / "test_predictions.json"
p50 = ROOT / "models" / "fine_tuned_banglat5_dialect_8class_50ep" / "test_predictions.json"
if p18.exists() and p50.exists():
    a = json.loads(p18.read_text(encoding="utf-8")); b = json.loads(p50.read_text(encoding="utf-8"))
    assert a["refs"] == b["refs"]
    refs, pa, pb = a["refs"], a["preds"], b["preds"]
    idx = np.arange(len(refs)); diffs = []
    for _ in range(N_BOOT):
        s = RNG.choice(idx, len(idx), replace=True)
        diffs.append(sacrebleu.corpus_bleu([pb[i] for i in s], [[refs[i] for i in s]]).score
                     - sacrebleu.corpus_bleu([pa[i] for i in s], [[refs[i] for i in s]]).score)
    diffs = np.array(diffs)
    t5["bleu_18ep"] = sacrebleu.corpus_bleu(pa, [refs]).score
    t5["bleu_50ep"] = sacrebleu.corpus_bleu(pb, [refs]).score
    t5["paired_bootstrap"] = {"mean_diff": float(diffs.mean()),
                              "ci": (float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))),
                              "p": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))}
    # per-sentence fidelity McNemar (judge = deployed ensemble)
    name2id = {c: i for i, c in enumerate(CLASSES)}
    want = np.array([name2id[d] for d in a["dialect"]])

    def judge(texts):
        probs = None
        for e in meta["leaderboard"][:topk]:
            m = AgriDialectClassifier(BANGLABERT_AGRI_BACKBONE, num_labels=len(CLASSES)).to(DEVICE)
            m.load_state_dict(torch.load(CLS_DIR / f"ckpt_{e['name']}.pt", map_location=DEVICE)); m.eval()
            ps = []
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                for i in range(0, len(texts), 128):
                    enc = tok(texts[i:i + 128], truncation=True, padding=True, max_length=64,
                              return_tensors="pt").to(DEVICE)
                    ps.append(torch.softmax(m(enc["input_ids"], enc["attention_mask"]).float(), -1).cpu())
            p = torch.cat(ps).numpy(); probs = p if probs is None else probs + p
            del m; torch.cuda.empty_cache()
        return probs.argmax(1)
    fa, fb = judge(pa) == want, judge(pb) == want
    t5["fidelity_18ep"] = float(fa.mean() * 100); t5["fidelity_50ep"] = float(fb.mean() * 100)
    t5["fidelity_mcnemar"] = mcnemar_test(np.ones(len(want), bool), fa, fb)
    json.dump(t5, open(OUT / "stats_t5.json", "w"), indent=1)

print(json.dumps({"n_family_rows": len(all_rows), "rag": rag, "t5": t5}, indent=1, default=float))
print("saved -> outputs/kbs/stats_*.json")
