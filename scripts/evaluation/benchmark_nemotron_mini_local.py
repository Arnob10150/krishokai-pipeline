"""
Local benchmark for nvidia/Nemotron-Mini-4B-Instruct on the KrishokAI eval set.

Mirrors the roster protocol used for the other generative models: 4-bit NF4
quantization, the shared system prompt, three prompting strategies over the same
five held-out agricultural queries. Reports the objective metrics only
(BERTScore F1, SacreBLEU, decode tok/s, peak VRAM) -- the rubric scores
(completeness / correctness / conciseness) are judge-assigned and are not
produced here.

Output: results/nemotron_mini_4b_benchmark.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = ROOT / "scripts" / "evaluation" / "llm_benchmark_prompts.json"
OUT = ROOT / "results" / "nemotron_mini_4b_benchmark.json"
MODEL_ID = "nvidia/Nemotron-Mini-4B-Instruct"
# weights were fetched to a plain local dir (HF-cache resume stalled); load from there
LOCAL = "C:/hfcache/nemotron-mini-4b"
CACHE = "C:/hfcache"
MAX_NEW = 256

spec = json.loads(PROMPTS.read_text(encoding="utf-8"))
SYS, STRATS, QUERIES = spec["system_prompt"], spec["strategies"], spec["eval_queries"]

print(f"loading {MODEL_ID} (4-bit NF4)...")
qcfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
_src = LOCAL if Path(LOCAL, "pytorch_model.bin").exists() else MODEL_ID
print(f"  source: {_src}")
tok = AutoTokenizer.from_pretrained(_src, cache_dir=CACHE, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    _src, cache_dir=CACHE, quantization_config=qcfg,
    device_map="auto", trust_remote_code=True,
)
model.eval()
if tok.pad_token is None:
    tok.pad_token = tok.eos_token

torch.cuda.reset_peak_memory_stats()
records = []

for strat_name, strat_instr in STRATS.items():
    for qi, q in enumerate(QUERIES):
        user = f"{strat_instr}\n\nতথ্য: {q['context']}\n\nপ্রশ্ন: {q['query']}"
        msgs = [{"role": "system", "content": SYS}, {"role": "user", "content": user}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        except Exception:
            text = f"{SYS}\n\n{user}\n\nউত্তর:"
        ids = tok(text, return_tensors="pt").to(model.device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(
                **ids, max_new_tokens=MAX_NEW, do_sample=False,
                pad_token_id=tok.pad_token_id,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0

        new_ids = out[0][ids["input_ids"].shape[1]:]
        gen = tok.decode(new_ids, skip_special_tokens=True).strip()
        n_new = int((new_ids != tok.pad_token_id).sum())
        records.append({
            "strategy": strat_name, "query_index": qi, "query": q["query"],
            "reference": q["reference"], "prediction": gen,
            "new_tokens": n_new, "seconds": round(dt, 3),
            "tok_per_s": round(n_new / dt, 2) if dt > 0 else 0.0,
        })
        print(f"  [{strat_name}] q{qi}: {n_new} tok in {dt:.1f}s "
              f"({n_new / dt:.1f} tok/s)")

peak_gb = torch.cuda.max_memory_allocated() / 1024 ** 3
del model
torch.cuda.empty_cache()

# ---- metrics ----
print("\nscoring...")
preds = [r["prediction"] for r in records]
refs = [r["reference"] for r in records]

import sacrebleu
for r in records:
    r["bleu"] = round(sacrebleu.sentence_bleu(r["prediction"], [r["reference"]]).score, 2)

# checkpoint generation + BLEU immediately, so a scoring-stage failure
# (e.g. slow BERTScore model download) never loses the GPU work
OUT.parent.mkdir(exist_ok=True)
CKPT = OUT.with_suffix(".partial.json")
CKPT.write_text(json.dumps({"records": records, "peak_vram_gb": round(peak_gb, 2)},
                           ensure_ascii=False, indent=2), encoding="utf-8")
print(f"checkpoint -> {CKPT}")

from bert_score import score as bertscore
_, _, F1 = bertscore(preds, refs, lang="bn", verbose=False)
for r, f in zip(records, F1.tolist()):
    r["bertscore_f1"] = round(f, 4)

by_strat = {}
for s in STRATS:
    rs = [r for r in records if r["strategy"] == s]
    by_strat[s] = {
        "bertscore_f1": round(sum(r["bertscore_f1"] for r in rs) / len(rs), 4),
        "bleu": round(sum(r["bleu"] for r in rs) / len(rs), 2),
        "tok_per_s": round(sum(r["tok_per_s"] for r in rs) / len(rs), 2),
    }

result = {
    "model_id": MODEL_ID,
    "quantization": "4-bit NF4 (double quant, fp16 compute)",
    "max_new_tokens": MAX_NEW,
    "decoding": "greedy (do_sample=False)",
    "n_queries": len(QUERIES),
    "peak_vram_gb": round(peak_gb, 2),
    "overall_tok_per_s": round(sum(r["tok_per_s"] for r in records) / len(records), 2),
    "by_strategy": by_strat,
    "records": records,
    "note": "Rubric scores (completeness/correctness/conciseness) are judge-assigned "
            "and are NOT produced by this script.",
}
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

print(f"\npeak VRAM {peak_gb:.2f} GB | overall {result['overall_tok_per_s']} tok/s")
for s, m in by_strat.items():
    print(f"  {s:18s} BERTScore {m['bertscore_f1']:.4f} | BLEU {m['bleu']:5.2f} "
          f"| {m['tok_per_s']:5.2f} tok/s")
print(f"saved -> {OUT}")
