"""
Shared machinery for the Knowledge-Based Systems manuscript experiments on the
8-class pooled dialect benchmark.

Everything that touches the dialect classifier (Optuna search, PSO search,
optimizer comparison, backbone comparison, head ablation) goes through
`train_eval()` so that every run shares one data split, one tokeniser policy,
one evaluation routine and one metric suite.

Protocol (unchanged from the thesis): pooled 36,708 sentences, stratified
70/30 train/test (seed 42), a 12 % validation carve-out from the training
share for every selection decision, TEST evaluated once per final model.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, average_precision_score,
                             balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, fbeta_score,
                             fowlkes_mallows_score, log_loss,
                             matthews_corrcoef, precision_recall_fscore_support,
                             roc_auc_score, top_k_accuracy_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "training"))
from pooled_8class_data import CLASSES, SEED, split  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_CLASSES = len(CLASSES)
OUT = ROOT / "outputs" / "kbs"
OUT.mkdir(parents=True, exist_ok=True)
HF_CACHE = ROOT / "models" / "hf_cache"

BANGLABERT_STOCK = "csebuetnlp/banglabert"
BANGLABERT_AGRI_BACKBONE = str(ROOT / "models" / "fine_tuned_banglabert_model")


# ─────────────────────────── data ───────────────────────────
_SPLITS = None


def load_splits():
    """train_core / val / test frames (identical to tune_banglabert_8class.py)."""
    global _SPLITS
    if _SPLITS is None:
        train_full, test, frame, n_ambig = split()
        train_core, val = train_test_split(train_full, test_size=0.12,
                                           stratify=train_full["label"], random_state=SEED)
        _SPLITS = (train_core.reset_index(drop=True), val.reset_index(drop=True),
                   test.reset_index(drop=True), frame, n_ambig)
    return _SPLITS


class DS(Dataset):
    def __init__(self, frame, tokenizer, max_len):
        enc = tokenizer(list(frame["text"]), truncation=True, padding="max_length",
                        max_length=max_len, return_tensors="pt")
        self.ids, self.mask = enc["input_ids"], enc["attention_mask"]
        self.y = torch.tensor(frame["label"].to_numpy(), dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.ids[i], self.mask[i], self.y[i]


def class_weights(frame):
    counts = frame["label"].value_counts().reindex(range(N_CLASSES)).fillna(1)
    w = (counts.sum() / (N_CLASSES * counts)).astype(np.float32)
    return torch.tensor(w.to_numpy(), device=DEVICE)


# ─────────────────────────── model ───────────────────────────
class DialectHead(nn.Module):
    """
    BanglaBERT-Agri head with switchable components so the same class serves
    the full model and every ablation:
      use_attn   : attention pooling with a learnable query (else CLS only)
      use_gate   : gated fusion of [CLS ; attn-pool] through a GELU projector
      n_dropout  : number of multi-sample dropout masks (1 = plain dropout)
    With all three on it is architecturally identical to
    src/krishokai/dialect_classifier.AgriDialectClassifier.
    """

    def __init__(self, backbone, num_labels=N_CLASSES, use_attn=True, use_gate=True,
                 n_dropout=5, dropout=0.3):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(backbone, cache_dir=str(HF_CACHE))
        h = self.backbone.config.hidden_size
        self.use_attn, self.use_gate = use_attn, use_gate
        if use_attn:
            self.attn_query = nn.Parameter(torch.randn(1, 1, h) * 0.02)
            self.attn_proj = nn.Linear(h, h)
        if use_gate:
            d_in = h * 2 if use_attn else h
            self.domain_proj = nn.Sequential(nn.Linear(d_in, h), nn.GELU(), nn.LayerNorm(h))
            self.gate = nn.Sequential(nn.Linear(d_in, 1), nn.Sigmoid())
        self.dropouts = nn.ModuleList([nn.Dropout(dropout) for _ in range(max(1, n_dropout))])
        self.classifier = nn.Linear(h, num_labels)

    def forward(self, input_ids, attention_mask=None):
        hs = self.backbone(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        cls = hs[:, 0]
        if self.use_attn:
            proj = self.attn_proj(hs)
            q = self.attn_query.expand(hs.size(0), -1, -1)
            sc = torch.bmm(proj, q.transpose(1, 2)).squeeze(-1)
            if attention_mask is not None:
                sc = sc.masked_fill(~attention_mask.bool(), float("-inf"))
            pooled = torch.bmm(torch.softmax(sc, -1).unsqueeze(1), hs).squeeze(1)
            combined = torch.cat([cls, pooled], -1)
        else:
            pooled, combined = None, cls
        if self.use_gate:
            g = self.gate(combined)
            fused = g * self.domain_proj(combined) + (1 - g) * cls
        else:
            fused = cls if pooled is None else 0.5 * (cls + pooled)
        return torch.mean(torch.stack([self.classifier(d(fused)) for d in self.dropouts]), 0)


# ─────────────────────────── optimizers ───────────────────────────
class Lion(torch.optim.Optimizer):
    """Lion (EvoLved Sign Momentum), Chen et al. 2023 - sign-based update."""

    def __init__(self, params, lr=1e-4, betas=(0.9, 0.99), weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, (b1, b2), wd = group["lr"], group["betas"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                if wd:
                    p.mul_(1 - lr * wd)
                st = self.state[p]
                if "m" not in st:
                    st["m"] = torch.zeros_like(p)
                m = st["m"]
                upd = m.mul(b1).add(p.grad, alpha=1 - b1).sign_()
                p.add_(upd, alpha=-lr)
                m.mul_(b2).add_(p.grad, alpha=1 - b2)
        return loss


def param_groups(model, lr, lld=1.0, wd=0.01):
    if lld >= 1.0:
        return [{"params": [p for p in model.parameters() if p.requires_grad],
                 "lr": lr, "weight_decay": wd}]
    layers = model.backbone.encoder.layer
    groups, seen = [], set()
    for i, layer in enumerate(layers):
        ps = [p for p in layer.parameters() if p.requires_grad]
        groups.append({"params": ps, "lr": lr * lld ** (len(layers) - 1 - i), "weight_decay": wd})
        seen.update(id(p) for p in ps)
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in seen]
    groups.append({"params": rest, "lr": lr, "weight_decay": wd})
    return groups


def make_optimizer(name, groups, lr, wd=0.01):
    name = name.lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr)
    if name == "radam":
        return torch.optim.RAdam(groups, lr=lr, weight_decay=wd, decoupled_weight_decay=True)
    if name == "nadam":
        return torch.optim.NAdam(groups, lr=lr, weight_decay=wd, decoupled_weight_decay=True)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    if name == "rmsprop":
        return torch.optim.RMSprop(groups, lr=lr, alpha=0.99, momentum=0.9)
    if name == "adagrad":
        return torch.optim.Adagrad(groups, lr=lr)
    if name == "lion":
        return Lion(groups, lr=lr, weight_decay=wd)
    raise ValueError(name)


# ─────────────────────────── metrics ───────────────────────────
def expected_calibration_error(probs, gold, n_bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == gold).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(ece)


def extended_metrics(gold, probs, classes=CLASSES):
    """The full metric suite: standard + CSI/FMI/F2/kappa/MCC/etc."""
    gold = np.asarray(gold)
    probs = np.asarray(probs, dtype=np.float64)
    probs = probs / probs.sum(1, keepdims=True)
    pred = probs.argmax(1)
    n = len(classes)
    labels = list(range(n))
    cm = confusion_matrix(gold, pred, labels=labels)
    tp = np.diag(cm).astype(float)
    fp = cm.sum(0) - tp
    fn = cm.sum(1) - tp
    tn = cm.sum() - tp - fp - fn
    with np.errstate(divide="ignore", invalid="ignore"):
        csi = np.nan_to_num(tp / (tp + fp + fn))          # critical success index / Jaccard
        spec = np.nan_to_num(tn / (tn + fp))
        rec = np.nan_to_num(tp / (tp + fn))
        gmean = np.sqrt(rec * spec)
    p, r, f1, sup = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    yb = label_binarize(gold, classes=labels)
    out = {
        "accuracy": accuracy_score(gold, pred),
        "balanced_accuracy": balanced_accuracy_score(gold, pred),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": f1_score(gold, pred, average="weighted"),
        "macro_f2": fbeta_score(gold, pred, beta=2, average="macro", zero_division=0),
        "macro_f05": fbeta_score(gold, pred, beta=0.5, average="macro", zero_division=0),
        "cohen_kappa": cohen_kappa_score(gold, pred),
        "mcc": matthews_corrcoef(gold, pred),
        "fmi": fowlkes_mallows_score(gold, pred),
        "macro_csi": float(csi.mean()),
        "macro_specificity": float(spec.mean()),
        "macro_gmean": float(gmean.mean()),
        "roc_auc_macro_ovr": roc_auc_score(yb, probs, average="macro", multi_class="ovr"),
        "pr_auc_macro": average_precision_score(yb, probs, average="macro"),
        "log_loss": log_loss(gold, probs, labels=labels),
        "brier_multiclass": float(np.mean(np.sum((probs - yb) ** 2, 1))),
        "ece": expected_calibration_error(probs, gold),
        "top2_accuracy": top_k_accuracy_score(gold, probs, k=2, labels=labels),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                          "specificity": float(spec[i]), "csi": float(csi[i]),
                          "gmean": float(gmean[i]), "support": int(sup[i])}
                      for i, c in enumerate(classes)},
        "confusion_matrix": cm.tolist(),
    }
    return {k: (float(v) if isinstance(v, (np.floating, float, int)) else v) for k, v in out.items()}


# ─────────────────────────── training ───────────────────────────
def run_probs(model, loader):
    model.eval()
    ps, gs, tot = [], [], 0.0
    ce = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        for ids, mask, y in loader:
            lg = model(ids.to(DEVICE), mask.to(DEVICE)).float()
            tot += ce(lg, y.to(DEVICE)).item()
            ps.append(torch.softmax(lg, -1).cpu())
            gs.extend(y.tolist())
    return torch.cat(ps).numpy(), np.array(gs), tot / len(gs)


def train_eval(cfg: dict, tag: str, save_dir: Path | None = None, eval_test=False,
               train_frac: float = 1.0, trial=None, log=print):
    """
    cfg keys (all optional):
      backbone, lr, bs, epochs, smooth, lld, warmup, optimizer, wd, max_len,
      use_attn, use_gate, n_dropout, dropout, class_weighted, patience, seed
    Returns dict with history, val metrics, val probs, (test metrics/probs).
    """
    c = dict(backbone=BANGLABERT_AGRI_BACKBONE, lr=5e-5, bs=32, epochs=12, smooth=0.1,
             lld=1.0, warmup=0.1, optimizer="adamw", wd=0.01, max_len=64,
             use_attn=True, use_gate=True, n_dropout=5, dropout=0.3,
             class_weighted=True, patience=100, seed=SEED)
    c.update(cfg)
    torch.manual_seed(c["seed"]); np.random.seed(c["seed"])
    train_core, val, test, _, _ = load_splits()
    if train_frac < 1.0:
        train_core, _ = train_test_split(train_core, train_size=train_frac,
                                         stratify=train_core["label"], random_state=c["seed"])
    tok = AutoTokenizer.from_pretrained(c["backbone"], cache_dir=str(HF_CACHE))
    tr_loader = DataLoader(DS(train_core, tok, c["max_len"]), batch_size=c["bs"], shuffle=True)
    val_loader = DataLoader(DS(val, tok, c["max_len"]), batch_size=128)
    model = DialectHead(c["backbone"], use_attn=c["use_attn"], use_gate=c["use_gate"],
                        n_dropout=c["n_dropout"], dropout=c["dropout"]).to(DEVICE)
    opt = make_optimizer(c["optimizer"], param_groups(model, c["lr"], c["lld"], c["wd"]),
                         c["lr"], c["wd"])
    total = len(tr_loader) * c["epochs"]
    sch = get_linear_schedule_with_warmup(opt, int(total * c["warmup"]), total)
    scaler = torch.amp.GradScaler("cuda", enabled=DEVICE.type == "cuda")
    w = class_weights(train_core) if c["class_weighted"] else None
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=c["smooth"])
    hist, best, since = [], (-1.0, None, 0, None), 0
    for ep in range(1, c["epochs"] + 1):
        model.train(); t0 = time.time(); tot = 0.0
        for ids, mask, y in tr_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                loss = lossf(model(ids.to(DEVICE), mask.to(DEVICE)), y.to(DEVICE))
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
            tot += loss.item()
        vp, vg, vloss = run_probs(model, val_loader)
        vpred = vp.argmax(1)
        rec = dict(epoch=ep, train_loss=tot / len(tr_loader), val_loss=vloss,
                   val_acc=accuracy_score(vg, vpred),
                   val_macro_f1=f1_score(vg, vpred, average="macro"),
                   val_wf1=f1_score(vg, vpred, average="weighted"), secs=time.time() - t0)
        hist.append(rec)
        star = ""
        if rec["val_wf1"] > best[0]:
            # Spill the best checkpoint to disk instead of holding a full copy in
            # RAM: for the larger encoders (MuRIL 238M) a resident state dict
            # beside the live CUDA context exhausts memory and segfaults.
            ckpt_tmp = (save_dir or OUT) / f"_best_{tag}.pt"
            ckpt_tmp.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), ckpt_tmp)
            best = (rec["val_wf1"], str(ckpt_tmp), ep, vp)
            star = " *"; since = 0
        else:
            since += 1
        log(f"  [{tag} ep{ep:02d}] loss={rec['train_loss']:.4f} vloss={vloss:.4f} "
            f"acc={rec['val_acc']:.4f} mF1={rec['val_macro_f1']:.4f} wF1={rec['val_wf1']:.4f} "
            f"({rec['secs']:.0f}s){star}")
        if trial is not None:
            trial.report(rec["val_wf1"], ep)
            if trial.should_prune():
                del model; torch.cuda.empty_cache()
                import optuna
                raise optuna.TrialPruned()
        if since >= c["patience"]:
            log(f"  early stop at epoch {ep} (no val gain for {since})")
            break
    model.load_state_dict(torch.load(best[1], map_location=DEVICE))
    res = {"tag": tag, "cfg": c, "history": hist, "best_epoch": best[2],
           "val_wf1": best[0], "val_metrics": extended_metrics(vg, best[3]),
           "val_probs": best[3], "val_gold": vg, "n_train": len(train_core)}
    if eval_test:
        test_loader = DataLoader(DS(test, tok, c["max_len"]), batch_size=128)
        tp, tg, tloss = run_probs(model, test_loader)
        res.update(test_metrics=extended_metrics(tg, tp), test_probs=tp, test_gold=tg,
                   test_loss=tloss)
        log(f"  [{tag}] TEST acc={res['test_metrics']['accuracy']:.4f} "
            f"mF1={res['test_metrics']['macro_f1']:.4f} kappa={res['test_metrics']['cohen_kappa']:.4f}")
    tmp = Path(best[1])
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        tmp.replace(save_dir / f"ckpt_{tag}.pt")          # promote the spilled checkpoint
    elif tmp.exists():
        tmp.unlink()                                       # nobody wants it; free the disk
    del model
    gc.collect(); torch.cuda.empty_cache()
    return res


def dump(res: dict, path: Path):
    """JSON-serialise a train_eval result (numpy arrays -> .npy side files)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    slim = {k: v for k, v in res.items() if not isinstance(v, np.ndarray)}
    for k, v in res.items():
        if isinstance(v, np.ndarray):
            np.save(path.with_suffix(f".{k}.npy"), v)
    path.write_text(json.dumps(slim, indent=1, ensure_ascii=False, default=float), encoding="utf-8")


def utf8_stdout():
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace",
                                  line_buffering=True)
