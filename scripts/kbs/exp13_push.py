"""
Experiment 13 - pushing harder on the dialect identifier, aimed at the finding
that 88 % of the residual errors come from sentences of six words or fewer.

  python exp13_push.py charngram   # A: char n-gram TF-IDF + linear model (captures spelling/morphology)
  python exp13_push.py muril_long  # B: MuRIL, 12-epoch schedule, LLRD, label smoothing (best config, longer)
  python exp13_push.py stack       # C: stack every available model's test probs with a validation-fitted blender
  python exp13_push.py all

Protocol is unchanged: every choice on validation, TEST scored once per final
model. The stacker is fitted on VALIDATION probabilities only.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import (CLASSES, DEVICE, DS, OUT, ROOT, DialectHead, extended_metrics,  # noqa: E402
                            load_splits, run_probs, train_eval, utf8_stdout)

utf8_stdout()
MODE = sys.argv[1] if len(sys.argv) > 1 else "all"
PUSH = OUT / "push"; PUSH.mkdir(parents=True, exist_ok=True)
train_core, val, test, _, _ = load_splits()
ytr, yva, yte = (train_core.label.to_numpy(), val.label.to_numpy(), test.label.to_numpy())


def report(name, probs_va, probs_te):
    m = extended_metrics(yte, probs_te)
    vacc = accuracy_score(yva, probs_va.argmax(1))
    np.save(PUSH / f"{name}.val_probs.npy", probs_va); np.save(PUSH / f"{name}.test_probs.npy", probs_te)
    json.dump({"val_acc": vacc, "test": m}, open(PUSH / f"{name}.json", "w"), indent=1, default=float)
    print(f"  [{name}] val acc {vacc*100:.2f}%  TEST acc {m['accuracy']*100:.2f}%  "
          f"macro-F1 {m['macro_f1']*100:.2f}%  kappa {m['cohen_kappa']:.3f}", flush=True)
    return m


# ───────── A: character n-gram model ─────────
def charngram():
    print("== A: char n-gram TF-IDF (1-5 chars, within word boundaries) + word unigrams/bigrams", flush=True)
    cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2, sublinear_tf=True, max_features=600_000)
    wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000)
    Xtr = hstack([cv.fit_transform(train_core.text), wv.fit_transform(train_core.text)]).tocsr()
    Xva = hstack([cv.transform(val.text), wv.transform(val.text)]).tocsr()
    Xte = hstack([cv.transform(test.text), wv.transform(test.text)]).tocsr()
    print(f"  features: {Xtr.shape[1]:,}", flush=True)
    best = None
    for C in (0.5, 1.0, 2.0, 4.0):
        clf = CalibratedClassifierCV(LinearSVC(C=C, class_weight="balanced"), cv=3)
        clf.fit(Xtr, ytr)
        va = clf.predict_proba(Xva); acc = accuracy_score(yva, va.argmax(1))
        print(f"  LinearSVC C={C}: val acc {acc*100:.2f}%", flush=True)
        if best is None or acc > best[0]:
            best = (acc, C, clf, va)
    _, C, clf, va = best
    print(f"  selected C={C}", flush=True)
    return report("charngram", va, clf.predict_proba(Xte))


# ───────── B: MuRIL, longer + regularised ─────────
def muril_long():
    print("== B: MuRIL, 12 epochs, LLRD 0.9, smoothing 0.1, bs 32", flush=True)
    res = train_eval(dict(backbone=str(ROOT / "models/backbones/muril"), lr=4e-5, bs=32, epochs=12,
                          smooth=0.10, lld=0.90, warmup=0.10, patience=4),
                     "muril_long", save_dir=PUSH, eval_test=True)
    return report("muril_long", res["val_probs"], res["test_probs"])


# ───────── C: stacking ─────────
def collect_member_probs():
    """Validation + test probabilities for every model we have a checkpoint or file for."""
    members = {}
    # saved prob files from this experiment
    for p in PUSH.glob("*.val_probs.npy"):
        n = p.name.replace(".val_probs.npy", "")
        if n in ("mean_all", "stack"):            # outputs of this very step, never inputs
            continue
        if (PUSH / f"{n}.test_probs.npy").exists():
            members[n] = (np.load(p), np.load(PUSH / f"{n}.test_probs.npy"))
    # transformer checkpoints: MuRIL ensemble members + deployed BanglaBERT-Agri members
    specs = [(ck, str(ROOT / "models/backbones/muril"), "muril", 64)
             for ck in sorted((OUT / "ceiling").glob("ckpt_muril_M_*.pt"))]
    dep = ROOT / "models/agri_dialect_classifier_8class_tuned"
    meta = json.loads((dep / "metrics.json").read_text(encoding="utf-8"))
    specs += [(dep / f"ckpt_{e['name']}.pt", str(ROOT / "models/fine_tuned_banglabert_model"), "agri", 64)
              for e in meta["leaderboard"][:3]]
    for ck, backbone, fam, ml in specs:
        n = f"{fam}_{ck.stem.replace('ckpt_', '')}"
        if n in members:
            continue
        tok = AutoTokenizer.from_pretrained(backbone if fam == "muril" else str(dep))
        if fam == "agri":
            from src.krishokai.dialect_classifier import AgriDialectClassifier
            m = AgriDialectClassifier(backbone, num_labels=len(CLASSES)).to(DEVICE)
        else:
            m = DialectHead(backbone).to(DEVICE)
        m.load_state_dict(torch.load(ck, map_location=DEVICE), strict=False); m.eval()
        va, _, _ = run_probs(m, DataLoader(DS(val, tok, ml), batch_size=128))
        te_, _, _ = run_probs(m, DataLoader(DS(test, tok, ml), batch_size=128))
        members[n] = (va, te_)
        np.save(PUSH / f"{n}.val_probs.npy", va); np.save(PUSH / f"{n}.test_probs.npy", te_)
        print(f"  member {n}: val acc {accuracy_score(yva, va.argmax(1))*100:.2f}%", flush=True)
        del m; gc.collect(); torch.cuda.empty_cache()
    return members


def stack():
    print("== C: stacking with a validation-fitted logistic blender", flush=True)
    members = collect_member_probs()
    names = sorted(members)
    print(f"  {len(names)} members: {names}", flush=True)
    Xva = np.hstack([members[n][0] for n in names]); Xte = np.hstack([members[n][1] for n in names])
    # honest stacking: fit the blender by 5-fold CV on validation, choose C on out-of-fold accuracy
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    best = None
    for C in (0.1, 0.3, 1.0, 3.0):
        lr = LogisticRegression(C=C, max_iter=2000)
        oof = cross_val_predict(lr, Xva, yva, cv=StratifiedKFold(5, shuffle=True, random_state=0), method="predict_proba")
        acc = accuracy_score(yva, oof.argmax(1))
        print(f"  blender C={C}: val OOF acc {acc*100:.2f}%", flush=True)
        if best is None or acc > best[0]:
            best = (acc, C)
    lr = LogisticRegression(C=best[1], max_iter=2000).fit(Xva, yva)
    # simple mean of members, for reference
    mean_va = np.mean([members[n][0] for n in names], 0); mean_te = np.mean([members[n][1] for n in names], 0)
    print(f"  plain mean of {len(names)} members: val {accuracy_score(yva, mean_va.argmax(1))*100:.2f}%", flush=True)
    report("mean_all", mean_va, mean_te)
    return report("stack", lr.predict_proba(Xva), lr.predict_proba(Xte))


if MODE in ("charngram", "all"):
    charngram()
if MODE in ("muril_long", "all"):
    muril_long()
if MODE in ("stack", "all"):
    stack()
