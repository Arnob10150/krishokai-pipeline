# KrishokAI API

Deployable FastAPI backend for the upgraded thesis product.

## What it exposes

- `GET /health`
- `POST /chat`

## What powers the response

- `BanglaBERT-Agri` dialect classifier from the thesis model weights
- `GraphAwareHybridRetriever` over the local agricultural knowledge base
- `NLLB-600M` for English-to-Bengali answer surfacing
- `ParallelDialectMemory` for farmer-facing dialect adaptation
- lightweight image color heuristic for multimodal handoff

## Run locally

```bash
pip install -r services/krishokai_api/requirements.txt
uvicorn services.krishokai_api.app.main:app --host 0.0.0.0 --port 8000
```

Then set this in the Next.js app:

```bash
KRISHOKAI_API_URL=http://127.0.0.1:8000
```
