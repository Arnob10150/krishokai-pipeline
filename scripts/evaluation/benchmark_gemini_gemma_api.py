"""
Re-run the LLM x prompting-strategy benchmark for API-served models
(gemini-2.5-flash and gemma), using the EXACT same prompts, queries, and
scoring functions as the original notebook benchmark (KrishokAI_Complete.ipynb
cells 34/36; scoring defs preserved from the pre-stub notebook), so the new
rows are directly comparable with the existing local-model rows in
tab:llm_strategy_results_main / figure_08.

WHY THIS EXISTS: the original run exhausted the Gemini free-tier quota, so the
thesis reports gemini-2.5-flash as N/A. Gemma models are also served on the
same API (e.g. gemma-3-27b-it, gemma-3n-e4b-it) and could never be benchmarked
locally (gemma-4-E4B-it needs >12 GB VRAM). This script produces REAL numbers
for both the moment an API key is available. No key -> it exits with
instructions; it never fabricates scores.

USAGE
  set GOOGLE_API_KEY=<your key>     (or GEMINI_API_KEY)
  python scripts/evaluation/benchmark_gemini_gemma_api.py
  # optionally: --models gemini-2.5-flash,gemma-3-27b-it

OUTPUT
  outputs/evaluation_results/api_llm_benchmark_results.csv
  + LaTeX table rows printed to stdout, ready to paste into results.tex
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parents[2]
PROMPTS = json.load(open(Path(__file__).parent / "llm_benchmark_prompts.json", encoding="utf-8"))
OUT_CSV = ROOT / "outputs" / "evaluation_results" / "api_llm_benchmark_results.csv"

DEFAULT_MODELS = ["gemini-2.5-flash", "gemma-3-27b-it", "gemma-3n-e4b-it"]
API_CALL_DELAY = 6.5  # free tier ~10 RPM


# ── scoring functions: verbatim from the original notebook benchmark ──
def score_completeness(response, reference, context, emb):
    if len(response.strip()) < 5:
        return 0.0
    ref_emb = emb.encode([reference], convert_to_numpy=True)
    resp_emb = emb.encode([response], convert_to_numpy=True)
    ctx_emb = emb.encode([context], convert_to_numpy=True)
    ref_sim = float(np.dot(ref_emb, resp_emb.T)[0][0])
    ctx_sim = float(np.dot(ctx_emb, resp_emb.T)[0][0])
    return min(max((ref_sim * 0.6 + ctx_sim * 0.4) * 5, 0), 5)


def score_correctness(response, reference, context, emb):
    if len(response.strip()) < 5:
        return 0.0
    resp_emb = emb.encode([response], convert_to_numpy=True)
    ctx_emb = emb.encode([context], convert_to_numpy=True)
    return min(max(float(np.dot(ctx_emb, resp_emb.T)[0][0]) * 5, 0), 5)


def score_conciseness(response, reference):
    if len(response.strip()) < 5:
        return 0.0
    ratio = len(response) / max(len(reference), 1)
    if 0.5 <= ratio <= 2.0:
        return 5.0
    elif 0.3 <= ratio <= 3.0:
        return 3.5
    elif ratio > 3.0:
        return max(1.0, 5.0 - (ratio - 1.0))
    return max(1.0, ratio * 5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(DEFAULT_MODELS))
    args = ap.parse_args()
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    api_key = os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY", "")
    if not api_key:
        sys.exit("No GOOGLE_API_KEY / GEMINI_API_KEY set. Set a key, then re-run. "
                 "This script does not fabricate results.")

    import google.generativeai as genai
    import sacrebleu as sacrebleu_lib
    from sentence_transformers import SentenceTransformer

    genai.configure(api_key=api_key)
    print("Loading embedder (paraphrase-multilingual-mpnet-base-v2, same as notebook)...")
    emb = SentenceTransformer("sentence-transformers/paraphrase-multilingual-mpnet-base-v2")

    system_prompt = PROMPTS["system_prompt"]
    strategies = PROMPTS["strategies"]
    eval_queries = PROMPTS["eval_queries"]
    rows = []
    last_call = 0.0

    for model_name in models:
        print(f"\n===== {model_name} =====")
        gmodel = genai.GenerativeModel(model_name, system_instruction=system_prompt)
        for strat_name, strat_prompt in strategies.items():
            comp, corr, conc, preds, refs = [], [], [], [], []
            n_fail = 0
            for eq in eval_queries:
                user_msg = (f"কৃষি তথ্য:\n{eq['context']}\n\n"
                            f"কৃষকের প্রশ্ন:\n{eq['query']}\n\n{strat_prompt}")
                wait = API_CALL_DELAY - (time.time() - last_call)
                if wait > 0:
                    time.sleep(wait)
                last_call = time.time()
                try:
                    resp = gmodel.generate_content(user_msg).text or ""
                except Exception as e:
                    print(f"  ! {model_name}/{strat_name}: {e}")
                    resp = ""
                    n_fail += 1
                comp.append(score_completeness(resp, eq["reference"], eq["context"], emb))
                corr.append(score_correctness(resp, eq["reference"], eq["context"], emb))
                conc.append(score_conciseness(resp, eq["reference"]))
                preds.append(resp)
                refs.append(eq["reference"])

            if n_fail == len(eval_queries):
                print(f"  {strat_name}: ALL calls failed -> recording N/A")
                rows.append([model_name, strat_name, "N/A", "N/A", "N/A", "N/A", "N/A", n_fail])
                continue

            bleu = sacrebleu_lib.corpus_bleu(preds, [refs]).score
            pe = emb.encode(preds, convert_to_numpy=True)
            re_ = emb.encode(refs, convert_to_numpy=True)
            bert = float(np.mean([np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)
                                  for a, b in zip(pe, re_)]))
            row = [model_name, strat_name, round(bert, 2), round(bleu, 2),
                   round(float(np.mean(comp)), 2), round(float(np.mean(corr)), 2),
                   round(float(np.mean(conc)), 2), n_fail]
            rows.append(row)
            print(f"  {strat_name}: BERT={row[2]} BLEU={row[3]} "
                  f"Comp={row[4]} Corr={row[5]} Conc={row[6]} (failed calls: {n_fail})")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "strategy", "bertscore", "bleu",
                    "completeness", "correctness", "conciseness", "failed_calls"])
        w.writerows(rows)
    print(f"\nSaved {OUT_CSV}")

    print("\nLaTeX rows (paste into tab:llm_strategy_results_main):")
    cur = None
    for m, s, *vals in rows:
        head = f"\\multirow{{3}}{{*}}{{{m}}}" if m != cur else " " * 20
        cur = m
        cells = " & ".join(str(v) for v in vals[:5])
        print(f"{head}  & {s} & {cells} \\\\")


if __name__ == "__main__":
    main()
