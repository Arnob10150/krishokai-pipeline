"""Shared helpers for the review-revision experiments (exp18, exp19)."""
from __future__ import annotations

import json
import sys
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import torch
from scipy.sparse import hstack
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "scripts" / "training", ROOT / "scripts" / "evaluation", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))
from pooled_8class_data import BENGALI, CLASSES  # noqa: E402

DEV = torch.device("cuda")
RDIR = ROOT / "outputs" / "kbs" / "review"
RDIR.mkdir(parents=True, exist_ok=True)
NFC = lambda t: unicodedata.normalize("NFC", str(t)).strip()  # noqa: E731


def load_t5_setup() -> dict:
    """Exec the reported converter's data/tokeniser/generation code (no training)."""
    src = (ROOT / "scripts/training/tune_banglat5_8class.py").read_text(encoding="utf-8")
    head = src.split("results = [run(c) for c in CONFIGS]")[0]
    head = "\n".join(l for l in head.splitlines() if not l.strip().startswith("sys.stdout ="))
    g: dict = {"__file__": str(ROOT / "scripts/training/tune_banglat5_8class.py"), "__name__": "_s1setup"}
    exec(compile(head, "s1setup", "exec"), g)
    return g


class DeployedClassifier:
    """The deployed BanglaBERT-Dialect top-k ensemble, kept resident on the GPU."""

    def __init__(self):
        from src.krishokai.dialect_classifier import AgriDialectClassifier
        d = ROOT / "models" / "agri_dialect_classifier_8class_tuned"
        cm = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        k = int(cm["selected"].rsplit("top", 1)[1]) if cm["selected"].startswith("ensemble_top") else 1
        self.tok = AutoTokenizer.from_pretrained(d)
        self.models = []
        for e in cm["leaderboard"][:k]:
            m = AgriDialectClassifier(str(ROOT / "models" / "fine_tuned_banglabert_model"), num_labels=len(CLASSES)).to(DEV)
            m.load_state_dict(torch.load(d / f"ckpt_{e['name']}.pt", map_location=DEV)); m.eval()
            self.models.append(m)

    @torch.no_grad()
    def probs(self, texts, bs=128):
        texts, out = list(texts), []
        for i in range(0, len(texts), bs):
            enc = self.tok(texts[i:i + bs], truncation=True, padding=True, max_length=64, return_tensors="pt").to(DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                p = sum(torch.softmax(m(enc["input_ids"], enc["attention_mask"]).float(), -1) for m in self.models)
            out.append((p / len(self.models)).cpu())
        return torch.cat(out).numpy()

    def predict(self, texts):
        return self.probs(texts).argmax(-1)

    def release(self):
        self.models = []; torch.cuda.empty_cache()


def load_judge():
    j = joblib.load(RDIR / "judge.joblib")
    return lambda texts: j["svm"].predict(hstack([j["cv"].transform(list(texts)), j["wv"].transform(list(texts))]).tocsr())


def class_ids(names):
    return np.array([CLASSES.index(n) for n in names])
