# KrishokAI — Pipeline & Research

The research code behind KrishokAI: the dialect-aware Bengali agricultural
advisory pipeline, the model training/evaluation scripts, and the local FastAPI
service the web app talks to.

The companion web app lives in **`../KrishokAI_Website`**.

## Layout

```
krishokai/            core pipeline package
  serving_pipeline.py   end-to-end chat: dialect ID → normalise → RAG → generate → convert
  dialect_classifier.py 8-class BanglaBERT dialect detector
  dialect_generator.py  BanglaT5 standard↔dialect conversion
  graph_rag.py          retrieval (SimpleFAISS / CRAG / GraphRAG / AdaptiveRAG)
  llm_router.py         runtime LLM fallback chain used in serving
  llm_models.py         load the 5 benchmarked LLMs locally (see below)
  ...

scripts/
  training/    fine-tune BanglaBERT (8-class) and BanglaT5, hyper-parameter sweeps
  evaluation/  RAG / LLM / dialect benchmarks that produce the thesis tables
  diagrams/    regenerate every figure in the book and poster

services/      FastAPI + stdin bridge the website calls for a live answer
```

## Setup

```bash
python -m venv .venv && . .venv/Scripts/activate   # Windows
pip install -r requirements.txt
```

## The five generator models

`krishokai/llm_models.py` loads the exact five candidates compared in the
thesis — Llama 3.2 3B, Nemotron-Mini 4B, Gemma 3 4B, Qwen2.5 1.5B and
DeepSeek 7B — each in 4-bit NF4 so it fits on a single 12 GB RTX 3060.

```python
from krishokai.llm_models import MODELS, load_model, generate

llm = load_model("qwen")
print(generate(llm, "ধানের পাতা হলুদ কেন?"))
llm.release()          # free VRAM before loading the next one
```

Run the module directly to sweep all five (`python -m krishokai.llm_models`).
Gemma is a gated repo, so `huggingface-cli login` first if you want it.
