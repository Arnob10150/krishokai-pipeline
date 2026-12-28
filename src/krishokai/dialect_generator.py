from __future__ import annotations

from pathlib import Path

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .text import clean_bn


class BanglaT5DialectGenerator:
    """Loads the thesis fine-tuned BanglaT5 checkpoint for standard -> dialect conversion."""

    def __init__(self, model_dir: Path, device: torch.device | None = None):
        self.model_dir = model_dir
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = None
        self.model = None
        self.available = False

        if not model_dir.exists():
            return

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir)).to(self.device).eval()
            self.available = True
        except Exception:
            self.tokenizer = None
            self.model = None
            self.available = False

    def convert_to_dialect(self, text: str, dialect: str) -> str:
        cleaned = clean_bn(text)
        target_dialect = clean_bn(dialect)

        if not cleaned or not target_dialect or not self.available:
            return cleaned

        prompt = f"translate to {target_dialect}: {cleaned}"
        encoded = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256,
        ).to(self.device)

        with torch.no_grad():
            generated = self.model.generate(
                **encoded,
                max_new_tokens=256,
                num_beams=8,          # evaluated decoding (validation-selected)
                length_penalty=0.6,
                early_stopping=True,
            )

        result = self.tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        return clean_bn(result) or cleaned
