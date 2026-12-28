"""
Experiment 14 - characterise the hard floor: the test sentences that every
model gets wrong. Are they unlearnable, or mislabelled in the source corpora?

Two label-noise probes that need no human annotation:
  1. Cross-corpus duplicates: the same (normalised) string appearing in TWO
     source corpora under DIFFERENT dialect labels is evidence of annotation
     disagreement between corpora.
  2. Near-duplicate leak: a test string whose closest training string
     (char-3-gram Jaccard >= 0.8) carries a different label.
Writes a UTF-8 report so the Bengali text survives the Windows console.
"""
from __future__ import annotations

import glob
import json
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_dialect import CLASSES, OUT, load_splits  # noqa: E402

PUSH = OUT / "push"
train_core, val, test, frame, _ = load_splits()
test = test.reset_index(drop=True)
g = np.load(OUT / "ceiling" / "muril_ens.test_gold.npy")
preds = {Path(p).name.replace(".test_probs.npy", ""): np.load(p).argmax(1)
         for p in glob.glob(str(PUSH / "*.test_probs.npy")) if "mean_all" not in p and "stack" not in p}
right = np.stack([v == g for v in preds.values()])
hard = ~right.any(0)
print(f"members {len(preds)}; hard floor = {hard.sum()} of {len(g)} ({hard.mean()*100:.2f}%)")

norm = lambda t: unicodedata.normalize("NFC", str(t)).strip()
test["n"] = test.text.map(norm); train_core["n"] = train_core.text.map(norm)
test["len"] = test.text.str.split().str.len()

# ── probe 1: label disagreement inside the pooled corpus (before dedup dropped it) ──
# pooled_8class_data drops texts with >1 label, so anything left is single-label; the
# *near*-duplicate check below is the live probe. Keep this for the count.
hard_df = test[hard].copy()
hard_df["gold"] = [CLASSES[i] for i in g[hard]]
# what the majority of models predicted instead
maj = []
for i in np.where(hard)[0]:
    votes = Counter(int(v[i]) for v in preds.values())
    maj.append(CLASSES[votes.most_common(1)[0][0]])
hard_df["models_say"] = maj

# ── probe 2: nearest training string by char-3-gram Jaccard ──
def grams(s, k=3):
    s = s.replace(" ", "_")
    return {s[i:i + k] for i in range(max(1, len(s) - k + 1))}

tr_grams = [grams(t) for t in train_core.n]
tr_lab = train_core.dialect.to_numpy()
# index training grams -> rows for speed
from collections import defaultdict
inv = defaultdict(set)
for r, gs in enumerate(tr_grams):
    for gm in gs:
        inv[gm].add(r)

near_conflict, near_same, no_near = 0, 0, 0
rows = []
for idx, r in hard_df.iterrows():
    gs = grams(r.n)
    cand = Counter()
    for gm in gs:
        for tr_r in inv.get(gm, ()):
            cand[tr_r] += 1
    best_j, best_r = 0.0, None
    for tr_r, inter in cand.most_common(50):
        j = inter / (len(gs) + len(tr_grams[tr_r]) - inter)
        if j > best_j:
            best_j, best_r = j, tr_r
    if best_r is not None and best_j >= 0.8:
        if tr_lab[best_r] != r.dialect:
            near_conflict += 1; kind = "near-dup, DIFFERENT label in train"
        else:
            near_same += 1; kind = "near-dup, same label"
        rows.append({"text": r.text, "gold": r.gold, "models_say": r.models_say, "len": int(r.len),
                     "nearest_train": train_core.text.iloc[best_r], "nearest_label": tr_lab[best_r],
                     "jaccard": round(best_j, 3), "kind": kind})
    else:
        no_near += 1
        rows.append({"text": r.text, "gold": r.gold, "models_say": r.models_say, "len": int(r.len),
                     "nearest_train": "", "nearest_label": "", "jaccard": round(best_j, 3), "kind": "no near-dup"})

rep = pd.DataFrame(rows)
rep.to_csv(PUSH / "hard_floor_report.csv", index=False, encoding="utf-8-sig")
summary = {
    "hard_floor_n": int(hard.sum()), "hard_floor_pct": float(hard.mean() * 100),
    "len_dist": hard_df.len.value_counts().sort_index().to_dict(),
    "median_len_words": float(hard_df.len.median()),
    "share_len_le3": float((hard_df.len <= 3).mean()),
    "near_dup_conflicting_label": near_conflict,
    "near_dup_same_label": near_same, "no_near_dup": no_near,
    "by_source": hard_df.source.value_counts().to_dict(),
    "by_gold": hard_df.gold.value_counts().to_dict(),
    "models_agree_on_alt": int(sum(1 for i in np.where(hard)[0]
                                    if len({int(v[i]) for v in preds.values()}) == 1)),
}
json.dump(summary, open(PUSH / "hard_floor_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in summary.items() if k != "len_dist"}, indent=1, ensure_ascii=False))
print(f"\nlen distribution of hard items: {summary['len_dist']}")
print(f"\nreport -> {PUSH / 'hard_floor_report.csv'}")
