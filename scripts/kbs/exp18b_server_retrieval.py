"""Server-faithful retrieval on the saved e2e queries (Q1-021).

The served pipeline does not embed the raw Bengali query: it embeds expand_query_with_bridge(clean_bn(q)) and adds
+0.20 to documents whose crop the query mentions (_retrieve_docs_semantic). exp18 used plain embeddings; this re-scores
the same 666 x 8 queries (outputs/kbs/review/e2e_kb_dialect_queries.csv) with the server's recipe.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
src = (HERE / "exp18_e2e.py").read_text(encoding="utf-8")
exec(compile(src[:src.index("results = {}")], "exp18_head", "exec"))  # index, encoder, score(), summ()

sys.path.insert(0, str(ROOT / "src"))
from krishokai.serving_pipeline import KrishokAIServingPipeline, clean_bn, expand_query_with_bridge  # noqa: E402

_stub = object.__new__(KrishokAIServingPipeline)  # _mentioned_crops uses no instance state


def server_retrieve(idx, queries):
    q = enc([expand_query_with_bridge(clean_bn(x))[0] for x in queries])
    s = q @ idx["emb"].T
    crops = idx["frame"].Crop.str.lower().to_numpy()
    for j, x in enumerate(queries):
        m = {c.lower() for c in KrishokAIServingPipeline._mentioned_crops(_stub, x)}
        if m:
            s[j, np.isin(crops, list(m))] = np.minimum(1.0, s[j, np.isin(crops, list(m))] + 0.20)
    return np.argsort(-s, axis=1)[:, :K].tolist()


A = pd.read_csv(RDIR / "e2e_kb_dialect_queries.csv", encoding="utf-8")
std_gold = test_df.reset_index(drop=True)
gold = std_gold.iloc[A["i"]].reset_index(drop=True)
qs_bn = A.drop_duplicates("i").sort_values("i")["standard"].astype(str).tolist()
assert len(qs_bn) == len(std_gold)
res = {"note": "server recipe: bridge-expanded query + 0.20 crop boost, dense MPNet, k=5, train-only index",
       "server|standard_bn": summ(score(IDX_TRAIN, server_retrieve(IDX_TRAIN, qs_bn), std_gold)),
       "server|dialect_raw": summ(score(IDX_TRAIN, server_retrieve(IDX_TRAIN, A["query"].astype(str).tolist()), gold)),
       "server|dialect_normalised": summ(score(IDX_TRAIN, server_retrieve(IDX_TRAIN, A["normalised"].astype(str).tolist()), gold))}
json.dump(res, open(RDIR / "e2e_server_retrieval.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1), flush=True)
