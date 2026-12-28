from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import torch
from faster_whisper import WhisperModel

from .dialect_classifier import AgriDialectDetector, DIALECT_LABELS
from .text import clean_bn


DEFAULT_DIALECT = DIALECT_LABELS[0]


@dataclass(frozen=True)
class SttResult:
    transcript: str
    selected_dialect: str
    detected_dialect: str
    confidence: float
    accepted: bool
    warning: str | None
    model_used: str


class DialectConstrainedSTT:
    def __init__(self, root: Path):
        self.root = root
        self.models_dir = self.root / "models"
        self.hf_cache = self.models_dir / "hf_cache"
        self.stt_cache = self.models_dir / "stt_cache"
        self.device = "cuda" if torch.cuda.is_available() else "cpu"   # for the dialect detector
        # Bengali-fine-tuned Whisper-small (BanglaASR, CTranslate2 int8): WER 93.7% vs 137% for stock small on Ben-10.
        # CPU int8: faster-whisper's GPU path needs CUDA 12 cuBLAS, which this torch-cu118 setup lacks.
        bangla = self.stt_cache / "banglaasr-ct2"
        self.asr_name = "BanglaASR (whisper-small-bn)" if bangla.exists() else "faster-whisper-small"
        self.compute_type = "int8"
        self.model = WhisperModel(
            str(bangla) if bangla.exists() else "small",
            device="cpu",
            compute_type=self.compute_type,
            download_root=str(self.stt_cache),
        )
        self.dialect_detector = AgriDialectDetector(
            model_dir=next(d for d in (self.models_dir / "agri_dialect_classifier_muril",
                                       self.models_dir / "agri_dialect_classifier") if d.exists()),
            hf_cache_root=self.hf_cache,
            device=torch.device(self.device),
        )

    def _normalize_transcript(self, transcript: str) -> str:
        text = clean_bn(transcript)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _bangla_ratio(self, text: str) -> float:
        if not text:
            return 0.0
        bangla_chars = sum("\u0980" <= ch <= "\u09FF" for ch in text)
        word_chars = sum(ch.isalpha() for ch in text)
        denominator = max(word_chars, len(text.replace(" ", "")), 1)
        return bangla_chars / denominator

    def _validate_dialect(self, transcript: str, selected_dialect: str) -> tuple[bool, str, float, str | None]:
        prediction = self.dialect_detector.predict(transcript)
        detected = prediction.label
        confidence = float(prediction.confidence)

        if selected_dialect not in DIALECT_LABELS:
            return False, detected, confidence, "নির্বাচিত উপভাষা সাতটার বাইরে।"

        if detected == selected_dialect:
            return True, detected, confidence, None

        if confidence < 0.55:
            return True, detected, confidence, (
                f"বুলী ধরা স্পষ্ট না; নির্বাচিত {selected_dialect} মোডেই কতা ধরা হইছে।"
            )

        return False, detected, confidence, (
            f"এই রেকর্ডিং {selected_dialect} না, বেশি মিল পাইছি {detected} বুলীর লগে।"
        )

    def transcribe_audio(self, audio_bytes: bytes, selected_dialect: str = DEFAULT_DIALECT) -> SttResult:
        if not audio_bytes:
            return SttResult(
                transcript="",
                selected_dialect=selected_dialect,
                detected_dialect=selected_dialect,
                confidence=0.0,
                accepted=False,
                warning="অডিও পাওয়া যায় নাই।",
                model_used=self.asr_name,
            )

        with tempfile.NamedTemporaryFile(suffix=".webm", delete=False) as temp_file:
            temp_file.write(audio_bytes)
            temp_path = Path(temp_file.name)

        try:
            segments, _info = self.model.transcribe(
                str(temp_path),
                language="bn",
                task="transcribe",
                beam_size=5,
                vad_filter=True,
                condition_on_previous_text=False,
                temperature=0.0,
            )
            transcript = self._normalize_transcript(" ".join(segment.text for segment in segments))
        finally:
            temp_path.unlink(missing_ok=True)

        if not transcript:
            return SttResult(
                transcript="",
                selected_dialect=selected_dialect,
                detected_dialect=selected_dialect,
                confidence=0.0,
                accepted=False,
                warning="কথা ধরা যায় নাই, আরেকবার স্পষ্ট কইরা কন।",
                model_used=self.asr_name,
            )

        if self._bangla_ratio(transcript) < 0.45:
            return SttResult(
                transcript="",
                selected_dialect=selected_dialect,
                detected_dialect=selected_dialect,
                confidence=0.0,
                accepted=False,
                warning="বাংলা বুলী স্পষ্ট ধরা যায় নাই; সাত উপভাষার ভেতর থেইকা কতা কইন।",
                model_used=self.asr_name,
            )

        accepted, detected_dialect, confidence, warning = self._validate_dialect(
            transcript=transcript,
            selected_dialect=selected_dialect,
        )

        return SttResult(
            transcript=transcript if accepted else "",
            selected_dialect=selected_dialect,
            detected_dialect=detected_dialect,
            confidence=confidence,
            accepted=accepted,
            warning=warning,
            model_used=f"{self.asr_name} + dialect classifier",
        )
