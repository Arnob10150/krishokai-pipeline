"""
Experiment 8 - retrieval depth sweep. Re-runs the dataset-driven retrieval
evaluation of the thesis (666 stratified held-out queries, no LLM proxy) for
k in {1, 2, 3, 5, 7, 10, 15} and all four retrieval strategies, so the choice
k = 5 is justified empirically rather than by convention. Per-query rows are
kept so paired significance tests can be run between strategies.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "evaluation"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_rag_from_dataset as E  # noqa: E402
from common_dialect import OUT, utf8_stdout  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

utf8_stdout()
KS = [1, 2, 3, 5, 7, 10, 15]
t_start = time.time()

df = pd.read_csv(E.DATA_PATH).dropna(subset=["Category", "Crop", "Question", "Answer"]).reset_index()
df = df.rename(columns={"index": "source_index"})
train_df, test_df = E.build_stratified_split(df, E.TEST_FRACTION, E.RANDOM_SEED)
train_docs = [E.make_doc(row, i) for i, (_, row) in enumerate(train_df.iterrows())]
kemb = E.normalize_rows(np.load(E.KNOWLEDGE_EMBEDDINGS_PATH))
train_doc_emb = kemb[train_df["source_index"].to_numpy()]
embedder = SentenceTransformer(str(E.resolve_local_model_path()))
graph_rag = E.GraphRAG(train_docs, embedder, train_doc_emb)
simple_rag = E.SimpleFAISSRAG(graph_rag.doc_embeddings)
crag = E.CorrectiveRAG(graph_rag, graph_rag.doc_embeddings)
agentic = E.AgenticRAG(crag, embedder)
adaptive = E.AdaptiveRAG(graph_rag, crag, agentic)

test_q = test_df["Question"].astype(str).tolist()
test_a = test_df["Answer"].astype(str).tolist()
train_q_emb = E.normalize_rows(embedder.encode(train_df["Question"].astype(str).tolist(), convert_to_numpy=True))
q_emb = E.normalize_rows(embedder.encode(test_q, convert_to_numpy=True))
ref_emb = E.normalize_rows(embedder.encode(test_a, convert_to_numpy=True))
few_shot, support, ref_sent = [], [], []
for idx, row in test_df.iterrows():
    prompt, trace = E.build_five_shot_query(row=row, train_df=train_df,
                                           train_question_embeddings=train_q_emb,
                                           query_embedding=q_emb[idx], shot_count=E.SHOT_COUNT)
    few_shot.append(prompt); support.append(trace)
    s = E.split_sentences(str(row["Answer"]).strip())
    ref_sent.append(E.normalize_rows(embedder.encode(s, convert_to_numpy=True)) if s else None)
test_df = test_df.copy(); test_df["support_examples"] = support
doc_texts = [d.text for d in train_docs]
methods = [
    ("SimpleFAISS", lambda q, e, k: simple_rag.retrieve_ids(e, k=k)),
    ("GraphRAG", lambda q, e, k: graph_rag.retrieve_ids(q, e, k=k)),
    ("CRAG", lambda q, e, k: crag.retrieve_ids(q, e, k=k)[0]),
    ("AdaptiveRAG", lambda q, e, k: adaptive.retrieve_ids(q, e, k=k)[0]),
]
print(f"setup done in {time.time()-t_start:.0f}s | test queries {len(test_df)} | corpus {len(train_docs)}", flush=True)

rows, detailed = [], []
for k in KS:
    for name, fn in methods:
        t0 = time.time()
        det, summ = E.evaluate_method(method_name=name, test_df=test_df, few_shot_prompts=few_shot,
                                      retrieval_queries=test_q, query_embeddings=q_emb,
                                      raw_query_embeddings=q_emb, reference_embeddings=ref_emb,
                                      reference_sentence_embeddings=ref_sent,
                                      doc_embeddings=graph_rag.doc_embeddings, doc_texts=doc_texts,
                                      embedder=embedder, retrieve_fn=fn, top_k=k)
        det = det[["method", "category", "crop", "Context Precision", "Context Recall", "Context F1",
                   "Faithfulness", "Semantic Similarity", "QA Score"]].copy()
        det["k"] = k; det["query_idx"] = range(len(det))
        detailed.append(det)
        rows.append({"k": k, "method": name, **summ, "secs": time.time() - t0})
        print(f"  k={k:2d} {name:12s} P={summ['Context Precision']:.4f} R={summ['Context Recall']:.4f} "
              f"F1={summ['Context F1']:.4f} faith={summ['Faithfulness']:.4f} ({time.time()-t0:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(OUT / "rag_k_sweep.csv", index=False)
pd.concat(detailed, ignore_index=True).to_csv(OUT / "rag_k_sweep_detailed.csv", index=False)
print("saved ->", OUT / "rag_k_sweep.csv", f"({time.time()-t_start:.0f}s)")
