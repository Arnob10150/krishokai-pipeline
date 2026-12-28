"""Two fixes for the Bengali-query retrieval gap found in exp18/18b (KB is English).

  fix1  translate the (dialect-normalised / standard) Bengali query BN->EN with NLLB-200, then server recipe on the English index
  fix2  Bengali-side index: embed the server's own template translation translate_question(Q) + translate_answer(A)
Same 666 x 8 saved queries + 666 standard-BN queries, train-only index, k=5. Writes e2e_retrieval_fixes.json.
"""
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
src = (HERE / "exp18b_server_retrieval.py").read_text(encoding="utf-8")
exec(compile(src[:src.index("A = pd.read_csv")], "exp18b_head", "exec"))  # exp18 head + server_retrieve
from krishokai.serving_pipeline import translate_answer, translate_question  # noqa: E402
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # noqa: E402

A = pd.read_csv(RDIR / "e2e_kb_dialect_queries.csv", encoding="utf-8")
std_gold = test_df.reset_index(drop=True)
gold = std_gold.iloc[A["i"]].reset_index(drop=True)
qs_bn = A.drop_duplicates("i").sort_values("i")["standard"].astype(str).tolist()
norm = A["normalised"].astype(str).tolist()

# fix1: BN->EN (CPU; GPU load OOMs on this box)
tok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", cache_dir=str(ROOT / "models" / "hf_cache"), src_lang="ben_Beng")
mod = AutoModelForSeq2SeqLM.from_pretrained("facebook/nllb-200-distilled-600M", cache_dir=str(ROOT / "models" / "hf_cache")).eval()
torch.set_num_threads(8)


def bn2en(texts, bs=32):
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = tok(texts[i:i + bs], return_tensors="pt", padding=True, truncation=True, max_length=64)
            g = mod.generate(**b, forced_bos_token_id=tok.convert_tokens_to_ids("eng_Latn"), num_beams=1, max_new_tokens=64)  # greedy: beam 4 is ~8 s/query on this CPU
            out += tok.batch_decode(g, skip_special_tokens=True)
            if i % 640 == 0:
                print(f"  bn2en {i}/{len(texts)} {time.time() - t0:.0f}s", flush=True)
    return out


t0 = time.time()
en_std = bn2en(qs_bn)
sec_per_q = (time.time() - t0) / len(qs_bn)
en_norm = bn2en(norm)
assert sum(bool(re.search("[a-zA-Z]", q)) for q in en_norm) > 0.95 * len(en_norm)
print("BN->EN sample:", norm[0], "=>", en_norm[0], flush=True)

# fix2: Bengali index from the server's template translations (no NLLB, so no round-trip leakage with the queries)
fr = IDX_TRAIN["frame"]
bn_docs = [f"{translate_question(q)} {translate_answer(a)}" for q, a in zip(fr.Question.astype(str), fr.Answer.astype(str))]
bn_share = float(np.mean([bool(re.search("[\u0980-\u09FF]", d)) for d in bn_docs]) * 100)
IDX_BN = dict(IDX_TRAIN, emb=enc(bn_docs))

res = {"note": "train-only index, k=5; fix1 = NLLB BN->EN then server recipe on English index; "
               "fix2 = dense on Bengali template-translated index",
       "nllb_bn2en_sec_per_query_cpu": sec_per_q,
       "fix2_docs_with_bengali_pct": bn_share,
       "fix1|standard_bn": summ(score(IDX_TRAIN, server_retrieve(IDX_TRAIN, en_std), std_gold)),
       "fix1|dialect_normalised": summ(score(IDX_TRAIN, server_retrieve(IDX_TRAIN, en_norm), gold)),
       "fix2|standard_bn": summ(score(IDX_BN, retrieve(IDX_BN, qs_bn, "dense"), std_gold)),
       "fix2|dialect_normalised": summ(score(IDX_BN, retrieve(IDX_BN, norm, "dense"), gold))}
pd.DataFrame({"normalised": norm, "en": en_norm}).to_csv(RDIR / "e2e_bn2en_queries.csv", index=False, encoding="utf-8")
json.dump(res, open(RDIR / "e2e_retrieval_fixes.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1), flush=True)
