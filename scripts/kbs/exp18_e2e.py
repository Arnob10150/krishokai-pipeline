"""
Review revision (Q1-001 automatic part, Q1-002, Q1-007, Q1-006/021 VRAM + latency).

End-to-end run of the EVALUATED configuration: deployed BanglaBERT-Dialect
ensemble (stage 1) -> lexicon normalisation (stage 2) -> MPNet dense top-5
(stage 3) -> extractive answer = answer of the top-ranked passage (stage 4) ->
deployed BanglaT5 (8class_tuned2, beam 8, lp 0.6) into the detected dialect (stage 5).

Query sets
  A. KB-dialect: the 666 never-indexed KB test questions, converted into each of
     the 8 dialects by the CLEAN converter of exp16 (trained source-disjoint, never
     saw these questions). Index = the 2,664 training QA pairs, as in Table 12.
  B. KCC: the 1,500 Assam KCC queries in the 6 dialect columns that are KrishokAI
     classes (Rakhine dropped). Index = the full 3,330-pair knowledge base.
Retrieval is also run with BM25 and without normalisation (ablation).
Writes outputs/kbs/review/e2e_*.json|csv.
"""
from __future__ import annotations

import faulthandler; faulthandler.enable()

import json
import math
import re
import subprocess
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_common import BENGALI, CLASSES, DEV, RDIR, ROOT, DeployedClassifier, class_ids, load_judge  # noqa: E402
from common_dialect import utf8_stdout  # noqa: E402
import evaluate_rag_from_dataset as er  # noqa: E402
from src.krishokai.dialect_normalizer import normalize_dialect  # noqa: E402

utf8_stdout()
K = 5
TOK_RE = re.compile(r"[^\w\u0980-\u09FF]+")
tokens = lambda t: [w for w in TOK_RE.split(str(t).lower()) if w]  # noqa: E731


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(d)) for d in docs]
        self.len = np.array([sum(c.values()) for c in self.docs], dtype=float)
        df = Counter(w for c in self.docs for w in c)
        n = len(self.docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.k1, self.b, self.avg = k1, b, self.len.mean()
        self.post: dict[str, list[tuple[int, int]]] = {}
        for i, c in enumerate(self.docs):
            for w, f in c.items():
                self.post.setdefault(w, []).append((i, f))

    def top(self, q, k=K):
        s = np.zeros(len(self.docs))
        for w in tokens(q):
            for i, f in self.post.get(w, ()):
                s[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return np.argsort(-s)[:k].tolist()


def seq2seq(model, tok, texts, beams, lp, bs=64):
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tok(texts[i:i + bs], truncation=True, padding=True, max_length=48, return_tensors="pt").to(DEV)
            g = model.generate(**enc, num_beams=beams, length_penalty=lp, max_new_tokens=48, early_stopping=True)
            out.extend(tok.batch_decode(g, skip_special_tokens=True))
    return out


def prompt(text, dialect):
    return f"translate to {BENGALI[dialect]}: {text}"


# ── knowledge base, index, embedder ──
kb = pd.read_csv(er.DATA_PATH).dropna(subset=["Category", "Crop", "Question", "Answer"]).reset_index()
kb = kb.rename(columns={"index": "source_index"})
train_df, test_df = er.build_stratified_split(kb, er.TEST_FRACTION, er.RANDOM_SEED)
emb_all = er.normalize_rows(np.load(er.KNOWLEDGE_EMBEDDINGS_PATH))
embedder = SentenceTransformer(str(er.resolve_local_model_path()), device="cuda")
enc = lambda t: er.normalize_rows(embedder.encode(list(t), convert_to_numpy=True, batch_size=128))  # noqa: E731


def make_index(frame):
    docs = [er.make_doc(r, i) for i, (_, r) in enumerate(frame.iterrows())]
    return dict(frame=frame.reset_index(drop=True), emb=emb_all[frame["source_index"].to_numpy()],
                text=[d.text for d in docs], bm25=BM25([d.text for d in docs]))


IDX_TRAIN, IDX_FULL = make_index(train_df), make_index(kb)


def retrieve(idx, queries, method):
    if method == "dense":
        q = enc(queries)
        return np.argsort(-(q @ idx["emb"].T), axis=1)[:, :K].tolist()
    return [idx["bm25"].top(x) for x in queries]


def score(idx, ids, gold_rows):
    """Embedding-proxy P/R/F1 (as Table 12) + label-based crop/category hit@5 and top-1 answer similarity."""
    ref_emb = enc(gold_rows["Answer"])
    rows = []
    for j, (r, ret) in enumerate(zip(gold_rows.itertuples(), ids)):
        sents = er.split_sentences(str(r.Answer))
        rs = enc(sents) if sents else None
        cp = er.context_precision_from_ids(ret, idx["emb"], ref_emb[j])
        cr = er.context_recall_from_ids(rs, ret, idx["emb"])
        f = idx["frame"].iloc[ret]
        rows.append(dict(cp=cp, cr=cr, cf1=er.compute_f1(cp, cr),
                         hit_crop_cat=float(((f.Crop == r.Crop) & (f.Category == r.Category)).any()),
                         top1_crop=float(f.Crop.iloc[0] == r.Crop),
                         answer=str(f.Answer.iloc[0])))
    d = pd.DataFrame(rows)
    d["answer_sim"] = (enc(d.answer) * ref_emb).sum(1)
    return d


def summ(d):
    return {c: float(d[c].mean() * 100) for c in ("cp", "cr", "cf1", "hit_crop_cat", "top1_crop", "answer_sim")}


results = {}
# ── A. KB test questions in 8 dialects (clean converter) ──
clean_dir = ROOT / "models" / "fine_tuned_banglat5_dialect_clean"
cs = json.load(open(RDIR / "t5_clean_summary.json", encoding="utf-8"))
ctok = AutoTokenizer.from_pretrained(clean_dir); cmod = AutoModelForSeq2SeqLM.from_pretrained(clean_dir).to(DEV).eval()
# KB questions are English: users type Bengali, so first translate EN->BN (NLLB-200), then convert to dialect
from transformers import AutoModelForSeq2SeqLM as _S2S  # noqa: E402
_ntok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", cache_dir=str(ROOT / "models" / "hf_cache"), src_lang="eng_Latn")
_nmod = _S2S.from_pretrained("facebook/nllb-200-distilled-600M", cache_dir=str(ROOT / "models" / "hf_cache")).eval()  # CPU: GPU load OOMs on this box
qs_en = test_df["Question"].astype(str).tolist(); qs = []
with torch.no_grad():
    for i in range(0, len(qs_en), 32):
        b = _ntok(qs_en[i:i + 32], return_tensors="pt", padding=True, truncation=True, max_length=64)
        g = _nmod.generate(**b, forced_bos_token_id=_ntok.convert_tokens_to_ids("ben_Beng"), num_beams=4, max_new_tokens=64)
        qs += _ntok.batch_decode(g, skip_special_tokens=True)
del _nmod; torch.cuda.empty_cache()
assert len(qs) == len(qs_en) and sum(bool(re.search("[\u0980-\u09FF]", q)) for q in qs) > 0.95 * len(qs)
print("EN->BN sample:", qs_en[0], "=>", qs[0], flush=True)
rowsA = []
for d in CLASSES:
    conv = seq2seq(cmod, ctok, [prompt(q, d) for q in qs], cs["decoding"]["beams"], cs["decoding"]["length_penalty"])
    rowsA += [dict(i=i, dialect=d, standard=q, query=c) for i, (q, c) in enumerate(zip(qs, conv))]
del cmod; torch.cuda.empty_cache()
A = pd.DataFrame(rowsA)
A["unchanged"] = A["query"].str.strip() == A["standard"].str.strip()
clf = DeployedClassifier(); judge = load_judge()
A["detected"] = [CLASSES[i] for i in clf.predict(A["query"])]
A["judge_label"] = [CLASSES[i] for i in judge(A["query"])]
A["normalised"] = [normalize_dialect(q, d) for q, d in zip(A["query"], A["detected"])]
gold = test_df.reset_index(drop=True).iloc[A["i"]].reset_index(drop=True)
std_gold = test_df.reset_index(drop=True)
resA = {"n_queries": int(len(A)), "unchanged_by_converter_pct": float(A.unchanged.mean() * 100),
        "stage1_accuracy_pct": float((A.detected == A.dialect).mean() * 100),
        "stage1_accuracy_on_changed_pct": float((A.detected == A.dialect)[~A.unchanged].mean() * 100),
        "independent_judge_agrees_pct": float((A.judge_label == A.dialect).mean() * 100),
        "per_dialect_stage1": {d: float((A.detected == A.dialect)[A.dialect == d].mean() * 100) for d in CLASSES},
        "retrieval": {}}
for method in ("dense", "bm25"):
    resA["retrieval"][f"{method}|standard"] = summ(score(IDX_TRAIN, retrieve(IDX_TRAIN, std_gold.Question, method), std_gold))
    resA["retrieval"][f"{method}|standard_bn"] = summ(score(IDX_TRAIN, retrieve(IDX_TRAIN, pd.Series(qs), method), std_gold))
    for qcol in ("query", "normalised"):
        sc = score(IDX_TRAIN, retrieve(IDX_TRAIN, A[qcol], method), gold)
        resA["retrieval"][f"{method}|dialect_{'raw' if qcol == 'query' else 'normalised'}"] = summ(sc)
        if method == "dense" and qcol == "normalised":
            A["answer_standard"] = sc["answer"].values; A["answer_sim"] = sc["answer_sim"].values
            A["hit_crop_cat"] = sc["hit_crop_cat"].values
# normalisation effect on query embeddings (cosine to the standard question)
se = enc(pd.Series(qs))  # cosine to the standard-Bengali question
A["cos_raw"] = (enc(A["query"]) * se[A["i"]]).sum(1); A["cos_norm"] = (enc(A["normalised"]) * se[A["i"]]).sum(1)
resA["cosine_to_standard"] = dict(raw=float(A.cos_raw.mean()), normalised=float(A.cos_norm.mean()),
                                  gain_on_changed=float((A.cos_norm - A.cos_raw)[~A.unchanged].mean()))

# stage 5: deployed converter into the detected dialect
dtok = AutoTokenizer.from_pretrained(ROOT / "models/fine_tuned_banglat5_dialect_8class_tuned2")
dmod = AutoModelForSeq2SeqLM.from_pretrained(ROOT / "models/fine_tuned_banglat5_dialect_8class_tuned2").to(DEV).eval()
A["answer_dialect"] = seq2seq(dmod, dtok, [prompt(a, d) for a, d in zip(A.answer_standard, A.detected)], 8, 0.6)
A["near_copy"] = [SequenceMatcher(None, a, b).ratio() >= 0.98 or not b.strip() for a, b in zip(A.answer_standard, A.answer_dialect)]
resA["stage5"] = dict(near_copy_pct=float(A.near_copy.mean() * 100),
                      fidelity_detected_deployed=float((clf.predict(A.answer_dialect) == class_ids(A.detected)).mean() * 100),
                      fidelity_detected_independent=float((judge(A.answer_dialect) == class_ids(A.detected)).mean() * 100),
                      fidelity_true_dialect_deployed=float((clf.predict(A.answer_dialect) == class_ids(A.dialect)).mean() * 100))
resA["end_to_end"] = dict(correct_dialect_and_crop_hit_pct=float(((A.detected == A.dialect) & (A.hit_crop_cat > 0)).mean() * 100),
                          mean_answer_similarity=float(A.answer_sim.mean()))
A.to_csv(RDIR / "e2e_kb_dialect_queries.csv", index=False, encoding="utf-8")
results["A_kb_dialect"] = resA
print(json.dumps(resA, indent=1), flush=True)

# ── B. KCC (Assam) queries, 6 KrishokAI dialects ──
kcc = pd.read_csv(ROOT / "data/kcc_query_dialect_augmented.csv", encoding="utf-8")
cols = {d: f"question_{BENGALI[d]}" for d in CLASSES if f"question_{BENGALI[d]}" in kcc.columns}
B = pd.concat([pd.DataFrame(dict(i=range(len(kcc)), dialect=d, query=kcc[c].astype(str),
                                 standard=kcc.question_standard_bn.astype(str), ref=kcc.answer_standard_bn.astype(str)))
               for d, c in cols.items()], ignore_index=True)
B["unchanged"] = B["query"].str.strip() == B["standard"].str.strip()
B["detected"] = [CLASSES[i] for i in clf.predict(B["query"])]
B["normalised"] = [normalize_dialect(q, d) for q, d in zip(B["query"], B["detected"])]
resB = {"dialects": list(cols), "n_queries": int(len(B)), "unchanged_by_converter_pct": float(B.unchanged.mean() * 100),
        "stage1_accuracy_pct": float((B.detected == B.dialect).mean() * 100),
        "stage1_accuracy_on_changed_pct": float((B.detected == B.dialect)[~B.unchanged].mean() * 100)}
se = enc(kcc.question_standard_bn.astype(str))
resB["cosine_to_standard"] = dict(raw=float((enc(B["query"]) * se[B.i]).sum(1).mean()),
                                  normalised=float((enc(B["normalised"]) * se[B.i]).sum(1).mean()))
refe = enc(kcc.answer_standard_bn.astype(str))
for name, q in (("standard", B["standard"]), ("dialect_raw", B["query"]), ("dialect_normalised", B["normalised"])):
    ids = retrieve(IDX_FULL, q, "dense")
    ans = [IDX_FULL["frame"].Answer.iloc[r[0]] for r in ids]
    resB[f"top1_answer_similarity_to_kcc_answer|{name}"] = float((enc(ans) * refe[B.i]).sum(1).mean())
results["B_kcc"] = resB
print(json.dumps(resB, indent=1), flush=True)
json.dump(results, open(RDIR / "e2e_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)  # save before latency stage

# ── latency (batch 1) and peak VRAM with every evaluated model resident ──
from transformers import AutoModelForSeq2SeqLM as S2S  # noqa: E402
nllb_dir = ROOT / "models" / "hf_cache"
ntok = AutoTokenizer.from_pretrained("facebook/nllb-200-distilled-600M", cache_dir=str(nllb_dir), src_lang="eng_Latn")
print("loading NLLB", flush=True)
nmod = S2S.from_pretrained("facebook/nllb-200-distilled-600M", cache_dir=str(nllb_dir)).eval()  # CPU: GPU load OOMs on this box
print("NLLB loaded", flush=True)
torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
sample = A.sample(200, random_state=0)
times = {s: [] for s in ("stage1", "stage2", "stage3", "stage4_translate_en", "stage5", "total")}
en = "Apply 20-25 kg of urea per bigha at tillering if the rice leaves turn yellow."
for r in sample.itertuples():
    t = [time.perf_counter()]
    det = CLASSES[int(clf.predict([r.query])[0])]; torch.cuda.synchronize(); t.append(time.perf_counter())
    nq = normalize_dialect(r.query, det); t.append(time.perf_counter())
    top = np.argsort(-(enc([nq]) @ IDX_TRAIN["emb"].T)[0])[:K]; ans = IDX_TRAIN["frame"].Answer.iloc[top[0]]; t.append(time.perf_counter())
    with torch.no_grad():
        nmod.generate(**ntok([en], return_tensors="pt"), forced_bos_token_id=ntok.convert_tokens_to_ids("ben_Beng"), max_new_tokens=64)
    torch.cuda.synchronize(); t.append(time.perf_counter())
    seq2seq(dmod, dtok, [prompt(ans, det)], 8, 0.6); torch.cuda.synchronize(); t.append(time.perf_counter())
    for k, s in enumerate(("stage1", "stage2", "stage3", "stage4_translate_en", "stage5")):
        times[s].append(t[k + 1] - t[k])
    times["total"].append(t[-1] - t[0])
smi = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
results["latency_s"] = {s: dict(median=float(np.median(v)), p95=float(np.percentile(v, 95))) for s, v in times.items()}
results["vram_gb"] = dict(peak_allocated=torch.cuda.max_memory_allocated() / 2**30,
                          peak_reserved=torch.cuda.max_memory_reserved() / 2**30,
                          nvidia_smi_used=float(smi.strip().splitlines()[0]) / 1024,
                          note="classifier x3 (FP16 autocast), MPNet, NLLB-200 600M (FP32, CPU), BanglaT5 (FP32) resident; no LLM")
results["hardware"] = torch.cuda.get_device_name(0)
json.dump(results, open(RDIR / "e2e_summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: results[k] for k in ("latency_s", "vram_gb")}, indent=1), flush=True)
