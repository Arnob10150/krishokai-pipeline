"""
Local generator models for the KrishokAI benchmark.

This is the module I use to load the five candidate LLMs and get a Bengali
answer out of each one. Everything runs locally on a single RTX 3060 (12 GB),
so every model is loaded in 4-bit — a 7B model in fp16 alone would need ~14 GB
and never fit. NF4 with double quantisation keeps even DeepSeek-7B under the
card while barely moving the quality numbers.

Usage
-----
    from krishokai.llm_models import MODELS, load_model, generate

    llm = load_model("qwen")                 # or "llama", "gemma", ...
    reply = generate(llm, "ধানের পাতা হলুদ কেন?")

    # or sweep the whole roster (loads and frees one at a time):
    for key in MODELS:
        llm = load_model(key)
        ...
        llm.release()                        # free VRAM before the next one
"""
from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# ---------------------------------------------------------------------------
# The roster. These are exactly the five models reported in the thesis; the key
# on the left is what the web app's model picker sends over.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelSpec:
    key: str            # short id used everywhere (config, web picker, logs)
    label: str          # human-facing name, e.g. on the results dashboard
    repo_id: str        # Hugging Face repository to pull the weights from
    params: str         # rough size, just for the tables
    note: str = ""      # anything worth remembering about this one


MODELS: dict[str, ModelSpec] = {
    spec.key: spec
    for spec in [
        ModelSpec("llama", "Llama 3.2 3B", "meta-llama/Llama-3.2-3B-Instruct",
                  "3B", "best overall quality in our run"),
        ModelSpec("nemotron", "Nemotron-Mini 4B", "nvidia/Nemotron-Mini-4B-Instruct",
                  "4B", "highest BERTScore; ~19 tok/s at 4-bit"),
        ModelSpec("gemma", "Gemma 3 4B", "google/gemma-3-4b-it",
                  "4B", "gated repo — needs `huggingface-cli login`"),
        ModelSpec("qwen", "Qwen2.5 1.5B", "Qwen/Qwen2.5-1.5B-Instruct",
                  "1.5B", "lightest and fastest, ~1 GB"),
        ModelSpec("deepseek", "DeepSeek 7B", "deepseek-ai/deepseek-llm-7b-chat",
                  "7B", "largest we can still fit on the 3060"),
    ]
}


# The shared instruction. We keep it deliberately strict: answer only from the
# retrieved evidence, stay in Bengali, keep it short. Same prompt for every
# model so the comparison is fair.
SYSTEM_PROMPT = (
    "আপনি KrishokAI, বাংলাদেশের ক্ষুদ্র কৃষকদের জন্য একজন কৃষি উপদেষ্টা। "
    "শুধুমাত্র প্রদত্ত তথ্যের ভিত্তিতে, শুদ্ধ বাংলায়, সংক্ষিপ্ত ও ব্যবহারিক উত্তর দিন।"
)


def _quant_config() -> BitsAndBytesConfig:
    """4-bit NF4 — the only way the bigger models fit on 12 GB of VRAM."""
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,      # squeezes out a little more memory
        bnb_4bit_compute_dtype=torch.float16,
    )


@dataclass
class LoadedModel:
    """A model that's ready to answer questions, plus a bit of bookkeeping."""
    spec: ModelSpec
    model: Any
    tokenizer: Any
    load_seconds: float
    vram_gb: float = 0.0

    def release(self) -> None:
        """Drop the weights and hand the VRAM back — call this before loading
        the next model, otherwise the second one OOMs on a 12 GB card."""
        self.model = None
        self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_model(key: str, cache_dir: str | None = None) -> LoadedModel:
    """Load one model by its short key (see MODELS) in 4-bit and return it
    wrapped together with its tokenizer."""
    if key not in MODELS:
        raise KeyError(f"unknown model {key!r}; choose from {list(MODELS)}")
    spec = MODELS[key]

    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    tokenizer = AutoTokenizer.from_pretrained(
        spec.repo_id, cache_dir=cache_dir, trust_remote_code=True,
    )
    # A couple of these models ship without a pad token, which upsets batched
    # generation — fall back to the eos token, which is the usual fix.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        spec.repo_id,
        cache_dir=cache_dir,
        quantization_config=_quant_config(),
        device_map="auto",              # let accelerate place it on the GPU
        trust_remote_code=True,
    )
    model.eval()

    vram = (torch.cuda.max_memory_allocated() / 1024 ** 3
            if torch.cuda.is_available() else 0.0)
    return LoadedModel(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        load_seconds=round(time.perf_counter() - started, 1),
        vram_gb=round(vram, 2),
    )


@torch.no_grad()
def generate(llm: LoadedModel, user_message: str, context: str = "",
             max_new_tokens: int = 256) -> str:
    """Ask a loaded model a question and return just the Bengali reply.

    `context` is the retrieved evidence the answer must stick to; leave it empty
    to query the model cold.
    """
    parts = [SYSTEM_PROMPT]
    if context:
        parts.append(f"তথ্য: {context}")
    parts.append(f"প্রশ্ন: {user_message}")
    prompt = "\n\n".join(parts)

    # Most instruct models expose a chat template; use it when we can so the
    # special tokens line up, and fall back to a plain prompt otherwise.
    try:
        text = llm.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True,
        )
    except Exception:
        text = prompt + "\n\nউত্তর:"

    inputs = llm.tokenizer(text, return_tensors="pt").to(llm.model.device)
    output = llm.model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,                # greedy, so the benchmark is repeatable
        pad_token_id=llm.tokenizer.pad_token_id,
    )
    # Only decode the tokens the model actually added, not the prompt echo.
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return llm.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


if __name__ == "__main__":
    # Quick smoke test: load each model in turn, ask one question, free it.
    question = "আমার ধানের পাতা হলুদ হয়ে যাচ্ছে, কী করব?"
    for name in MODELS:
        print(f"\n=== {MODELS[name].label} ===")
        try:
            llm = load_model(name)
            print(f"loaded in {llm.load_seconds}s, peak {llm.vram_gb} GB")
            print(generate(llm, question)[:300])
            llm.release()
        except Exception as exc:  # a gated/missing model shouldn't kill the sweep
            print(f"skipped: {exc}")
