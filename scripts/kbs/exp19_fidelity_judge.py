"""
Review revision (Q1-004): dialect fidelity under an independent judge.

The independent judge is a character (1-5) + word (1-2) n-gram TF-IDF linear SVM
trained on the pooled dialect-ID training split after REMOVING every sentence
that occurs anywhere in the BanglaT5 parallel data (as source or target), so it
has never seen a conversion test target. Fidelity is reported under this judge
and under the deployed BanglaBERT-Dialect ensemble, with a floor (the untouched
standard-Bengali source) and a ceiling (the human reference), for the deployed
converter on its original split and for the clean converter (exp16) on its
source-disjoint split.

Writes outputs/kbs/review/fidelity_judges.json and judge.joblib.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.svm import LinearSVC

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_common import CLASSES, NFC, RDIR, ROOT, DeployedClassifier, class_ids, load_t5_setup  # noqa: E402
from common_dialect import utf8_stdout  # noqa: E402
from pooled_8class_data import split  # noqa: E402

utf8_stdout()
S1 = load_t5_setup()
allp, old_test = S1["allp"], S1["test"]
src_of = lambda s: s.split(": ", 1)[1]  # noqa: E731
pair_text = {NFC(t) for t in allp["tgt"]} | {NFC(src_of(s)) for s in allp["src"]}

tr, te, *_ = split()
keep_tr, keep_te = ~tr["text"].map(NFC).isin(pair_text), ~te["text"].map(NFC).isin(pair_text)
jtr, jte = tr[keep_tr], te[keep_te]
cv = TfidfVectorizer(analyzer="char_wb", ngram_range=(1, 5), min_df=2, sublinear_tf=True, max_features=600_000)
wv = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=300_000)
svm = LinearSVC(C=0.5, class_weight="balanced").fit(
    hstack([cv.fit_transform(jtr.text), wv.fit_transform(jtr.text)]).tocsr(), jtr["label"].to_numpy())
judge = lambda texts: svm.predict(hstack([cv.transform(list(texts)), wv.transform(list(texts))]).tocsr())  # noqa: E731
jp = judge(jte.text)
judge_info = dict(train_rows=int(len(jtr)), removed_train_rows=int((~keep_tr).sum()), eval_rows=int(len(jte)),
                  accuracy=float(accuracy_score(jte["label"], jp)), macro_f1=float(f1_score(jte["label"], jp, average="macro")))
print("judge:", judge_info, flush=True)
joblib.dump(dict(cv=cv, wv=wv, svm=svm, classes=CLASSES), RDIR / "judge.joblib")

clf = DeployedClassifier()


def fidelity(texts, target):
    gold = class_ids(target)
    return {"independent": float(np.mean(judge(texts) == gold) * 100),
            "deployed": float(np.mean(clf.predict(texts) == gold) * 100)}


out = {"judge": judge_info}
tp = json.load(open(ROOT / "models/fine_tuned_banglat5_dialect_8class_tuned2/test_predictions.json", encoding="utf-8"))
assert list(tp["refs"]) == list(old_test["tgt"]) and list(tp["dialect"]) == list(old_test["dialect"])
out["deployed_converter_original_split"] = dict(
    floor_source=fidelity(old_test["src"].map(src_of), tp["dialect"]),
    ceiling_reference=fidelity(tp["refs"], tp["dialect"]),
    converter=fidelity(tp["preds"], tp["dialect"]))
clean = RDIR / "t5_clean_test_predictions.csv"
if clean.exists():
    c = pd.read_csv(clean, encoding="utf-8").fillna("")
    out["clean_converter_source_disjoint"] = dict(
        floor_source=fidelity(c["source"], c["dialect"]),
        ceiling_reference=fidelity(c["ref"], c["dialect"]),
        converter=fidelity(c["pred"], c["dialect"]))
json.dump(out, open(RDIR / "fidelity_judges.json", "w"), indent=1)
print(json.dumps(out, indent=1), flush=True)
