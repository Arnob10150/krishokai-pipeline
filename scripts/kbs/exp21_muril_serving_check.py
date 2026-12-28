"""Check the served detector (models/agri_dialect_classifier_muril) reproduces the saved MuRIL ensemble test predictions."""
import sys
import numpy as np
from common_dialect import ROOT, load_splits, utf8_stdout
sys.path.insert(0, str(ROOT))
from src.krishokai.dialect_classifier import DIALECT_LABELS, AgriDialectDetector

utf8_stdout()
_, _, test, _, _ = load_splits()
saved = np.load(ROOT / "outputs/kbs/ceiling/muril_ens.test_probs.npy").argmax(1)
gold = np.load(ROOT / "outputs/kbs/ceiling/muril_ens.test_gold.npy")
det = AgriDialectDetector(ROOT / "models/agri_dialect_classifier_muril", ROOT / "models/hf_cache")
assert len(det.models) == 3 and "Bert" in type(det.models[0].backbone).__name__, "MuRIL members not loaded"
col = next(c for c in ("text", "sentence", "Text") if c in test.columns)
idx = np.random.RandomState(0).choice(len(test), 600, replace=False)
pred = np.array([DIALECT_LABELS.index(det.predict(str(test.iloc[i][col])).label) for i in idx])
agree, acc = (pred == saved[idx]).mean(), (pred == gold[idx]).mean()
print(f"TEST served-vs-saved agreement {agree*100:.1f}%  served acc {acc*100:.1f}%  saved acc {(saved[idx]==gold[idx]).mean()*100:.1f}% (n=600)")
assert agree > 0.97, "served MuRIL disagrees with the evaluated ensemble"
