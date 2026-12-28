"""Score the retrieval recipe actually served after the fix round (exp18c showed translate-only fails on real queries).

served hybrid: embed bridge(clean_bn(q)) + " " + NLLB_en(q) when the Bengali query names a crop; crop boost from both texts.
Reuses exp18c's saved BN->EN dialect translations; re-translates the 666 standard-Bengali questions. Writes e2e_served_hybrid.json.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
src = (HERE / "exp18c_retrieval_fixes.py").read_text(encoding="utf-8")
exec(compile(src[:src.index("t0 = time.time()")], "exp18c_head", "exec"))  # exp18b head, NLLB, bn2en()


def hybrid(idx, queries, english):
    texts, boosts = [], []
    for x, e in zip(queries, english):
        bn_crops = {c.lower() for c in KrishokAIServingPipeline._mentioned_crops(_stub, x)}
        use = bool(bn_crops)
        texts.append(expand_query_with_bridge(clean_bn(x))[0] + (f" {e}" if use else ""))
        boosts.append(bn_crops | ({c.lower() for c in KrishokAIServingPipeline._mentioned_crops(_stub, e)} if use else set()))
    s = enc(texts) @ idx["emb"].T
    crops = idx["frame"].Crop.str.lower().to_numpy()
    for j, m in enumerate(boosts):
        if m:
            hit = np.isin(crops, list(m)); s[j, hit] = np.minimum(1.0, s[j, hit] + 0.20)
    return np.argsort(-s, axis=1)[:, :K].tolist()


en_norm = pd.read_csv(RDIR / "e2e_bn2en_queries.csv", encoding="utf-8")["en"].astype(str).tolist()
assert len(en_norm) == len(norm)
en_std = bn2en(qs_bn)
res = {"note": "served hybrid recipe (bridge BN + NLLB EN when a crop is named; union crop boost), train-only index, k=5",
       "hybrid|standard_bn": summ(score(IDX_TRAIN, hybrid(IDX_TRAIN, qs_bn, en_std), std_gold)),
       "hybrid|dialect_normalised": summ(score(IDX_TRAIN, hybrid(IDX_TRAIN, norm, en_norm), gold)),
       "share_translated_standard_pct": float(np.mean([bool(KrishokAIServingPipeline._mentioned_crops(_stub, x)) for x in qs_bn]) * 100)}
json.dump(res, open(RDIR / "e2e_served_hybrid.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1), flush=True)
