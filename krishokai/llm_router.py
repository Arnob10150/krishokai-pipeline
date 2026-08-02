"""
Multi-LLM Router for KrishokAI.

Tries LLMs in priority order based on available API keys / env vars.
Matches the KrishiBot paper's approach of benchmarking multiple LLMs,
but wired as a runtime fallback chain instead of offline evaluation.

Priority order:
  1. Claude Sonnet 4.6      (ANTHROPIC_API_KEY)
  2. Gemini 2.0 Flash       (GEMINI_API_KEY)
  3. DeepSeek Chat          (DEEPSEEK_API_KEY)
  4. HuggingFace Inference  (HF_TOKEN) — mistralai/Mistral-7B-Instruct-v0.3
  5. Local HuggingFace      (KRISHOKAI_ENABLE_LOCAL_LLM=1)
  6. Rule-based fallback    (always available)

Set KRISHOKAI_LLM_PRIORITY to override order, e.g.:
  KRISHOKAI_LLM_PRIORITY=gemini,claude,hf
"""
from __future__ import annotations

import os
import logging
from typing import Any

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_BN = (
    "আপনি KrishokAI, একজন বাংলাদেশী কৃষি বিশেষজ্ঞ সহকারী। "
    "শুধুমাত্র নিচের প্রমাণের ভিত্তিতে উত্তর দিন। "
    "বাইরের কোনো তথ্য যোগ করবেন না। "
    "উত্তর সংক্ষিপ্ত, ২-৪ বাক্যে বাংলায় দিন।"
)


def _build_prompt(query: str, evidence_lines: list[str], ocr_text: str | None = None) -> str:
    evidence_block = "\n".join(evidence_lines)
    ocr_part = f"\nছবির লেখা: {ocr_text[:200]}" if ocr_text else ""
    return (
        f"কৃষকের প্রশ্ন: {query}{ocr_part}\n\n"
        f"প্রমাণ (শুধু এর ভিত্তিতে উত্তর দিন):\n{evidence_block}\n\n"
        "উপরের প্রমাণ থেকে সংক্ষিপ্ত, সঠিক উত্তর বাংলায় দিন:"
    )


# ── Claude ────────────────────────────────────────────────────────────────────

def _try_claude(prompt: str, client: Any) -> str | None:
    if client is None:
        return None
    try:
        resp = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=350,
            system=SYSTEM_PROMPT_BN,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.content[0].text.strip()
    except Exception as e:
        logger.warning("Claude failed: %s", e)
        return None


# ── Gemini ────────────────────────────────────────────────────────────────────

def _try_gemini(prompt: str) -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        import google.generativeai as genai  # noqa: PLC0415
        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(
            model_name="gemini-2.0-flash",
            system_instruction=SYSTEM_PROMPT_BN,
        )
        resp = model.generate_content(prompt)
        return resp.text.strip()
    except Exception as e:
        logger.warning("Gemini failed: %s", e)
        return None


# ── DeepSeek ──────────────────────────────────────────────────────────────────

def _try_deepseek(prompt: str) -> str | None:
    api_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        return None
    try:
        from openai import OpenAI  # noqa: PLC0415
        client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
        resp = client.chat.completions.create(
            model="deepseek-chat",
            max_tokens=350,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_BN},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        logger.warning("DeepSeek failed: %s", e)
        return None


# ── HuggingFace Inference API ─────────────────────────────────────────────────

_HF_MODELS = [
    "mistralai/Mistral-7B-Instruct-v0.3",
    "google/gemma-2-2b-it",
    "meta-llama/Meta-Llama-3-8B-Instruct",
]


def _try_huggingface(prompt: str) -> str | None:
    hf_token = os.getenv("HF_TOKEN", "").strip()
    if not hf_token:
        return None
    model_override = os.getenv("KRISHOKAI_HF_MODEL", "").strip()
    models_to_try = [model_override] if model_override else _HF_MODELS
    try:
        from huggingface_hub import InferenceClient  # noqa: PLC0415
        client = InferenceClient(token=hf_token)
        full_prompt = f"{SYSTEM_PROMPT_BN}\n\n{prompt}"
        for model in models_to_try:
            try:
                result = client.text_generation(
                    full_prompt,
                    model=model,
                    max_new_tokens=300,
                    temperature=0.3,
                    do_sample=True,
                )
                text = result.strip() if isinstance(result, str) else str(result).strip()
                if text:
                    return text
            except Exception as e:
                logger.warning("HF model %s failed: %s", model, e)
                continue
    except Exception as e:
        logger.warning("HuggingFace InferenceClient failed: %s", e)
    return None


# ── Router ────────────────────────────────────────────────────────────────────

_DEFAULT_PRIORITY = ["claude", "gemini", "deepseek", "hf"]


def generate_answer(
    query: str,
    ranked_docs: list[Any],
    claude_client: Any = None,
    ocr_text: str | None = None,
    image_result: dict | None = None,
) -> tuple[str | None, str]:
    """
    Try LLMs in priority order and return (answer_text, model_used).
    Returns (None, "fallback") if all LLMs fail.

    Args:
        query:         User query (standard Bengali after normalisation)
        ranked_docs:   Retrieved CorpusDoc objects with .question / .answer / .crop
        claude_client: Pre-initialised anthropic.Anthropic client (or None)
        ocr_text:      Optional OCR text from image
        image_result:  Optional image diagnosis dict

    Returns:
        (answer, model_label) or (None, "fallback")
    """
    if not ranked_docs:
        return None, "fallback"

    # Build evidence lines shared across all LLMs
    evidence_lines: list[str] = []
    for i, (doc, score) in enumerate(ranked_docs[:3], 1):
        evidence_lines.append(
            f"{i}. ফসল={doc.crop} | আস্থা={score:.2f} | "
            f"প্রশ্ন={doc.question} | উত্তর={doc.answer[:200]}"
        )

    # Add vision context if available
    if image_result and image_result.get("agriInference"):
        inf = image_result["agriInference"]
        diag = inf.get("diagnosis", "")
        if diag:
            evidence_lines.append(f"ছবি বিশ্লেষণ: {diag}")

    prompt = _build_prompt(query, evidence_lines, ocr_text)

    priority_env = os.getenv("KRISHOKAI_LLM_PRIORITY", "").strip()
    priority = [p.strip() for p in priority_env.split(",")] if priority_env else _DEFAULT_PRIORITY

    for llm_name in priority:
        answer: str | None = None
        if llm_name == "claude":
            answer = _try_claude(prompt, claude_client)
            label = "claude-sonnet-4-6"
        elif llm_name == "gemini":
            answer = _try_gemini(prompt)
            label = "gemini-2.0-flash"
        elif llm_name == "deepseek":
            answer = _try_deepseek(prompt)
            label = "deepseek-chat"
        elif llm_name == "hf":
            answer = _try_huggingface(prompt)
            model_env = os.getenv("KRISHOKAI_HF_MODEL", _HF_MODELS[0])
            label = f"hf:{model_env}"
        else:
            continue

        if answer and len(answer.strip()) > 10:
            return answer, label

    return None, "fallback"
