from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sentence_transformers import SentenceTransformer
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from .dialect_classifier import AgriDialectDetector
from .dialect_generator import BanglaT5DialectGenerator
from .dialect_memory import ParallelDialectMemory
from .model_paths import resolve_hf_snapshot
from .retrieval import CorpusDoc, GraphAwareHybridRetriever, normalize_rows
from .text import lexical_overlap, load_dialect_pairs


ROOT = Path(__file__).resolve().parents[2]

DIALECT_ENGLISH = {
    "চিটাগং": "Chittagong",
    "বরিশাল": "Barisal",
    "ময়মনসিংহ": "Mymensingh",
    "রংপুর": "Rangpur",
    "রাখাইন": "Rakhine",
    "রাজশাহী": "Rajshahi",
    "সিলেট": "Sylhet",
}


def clamp_score(value: float, minimum: float = 0.35, maximum: float = 0.98) -> float:
    return max(minimum, min(maximum, value))


class KrishokAIPipeline:
    def __init__(self, root: Path | None = None):
        self.root = root or ROOT
        self.data_dir = self.root / "data" / "preprocessed"
        self.raw_data_dir = self.root / "data" / "raw" / "Datasets"
        self.models_dir = self.root / "models"
        self.hf_cache = self.models_dir / "hf_cache"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.embedder = SentenceTransformer(str(self._resolve_embedder_path()))
        self.docs, self.doc_embeddings = self._load_retrieval_corpus()
        self.retriever = GraphAwareHybridRetriever(self.docs, self.doc_embeddings)
        self.dialect_memory = ParallelDialectMemory.from_parallel_df(
            load_dialect_pairs(self.raw_data_dir / "Local Language Dataset.xlsx"),
            self.embedder,
        )
        self.dialect_generator = BanglaT5DialectGenerator(
            model_dir=self.models_dir / "fine_tuned_banglat5_dialect",
            device=self.device,
        )
        self.dialect_detector = AgriDialectDetector(
            model_dir=self.models_dir / "agri_dialect_classifier",
            hf_cache_root=self.hf_cache,
            device=self.device,
        )
        nllb_path = self._resolve_nllb_path()
        self.translator_tokenizer = AutoTokenizer.from_pretrained(str(nllb_path))
        self.translator = AutoModelForSeq2SeqLM.from_pretrained(str(nllb_path)).to(self.device).eval()

    def _resolve_embedder_path(self) -> Path:
        return resolve_hf_snapshot(
            cache_root=self.hf_cache,
            repo_dir_name="models--sentence-transformers--paraphrase-multilingual-mpnet-base-v2",
        )

    def _resolve_nllb_path(self) -> Path:
        return resolve_hf_snapshot(
            cache_root=self.hf_cache,
            repo_dir_name="models--facebook--nllb-200-distilled-600M",
        )

    def _load_retrieval_corpus(self) -> tuple[list[CorpusDoc], np.ndarray]:
        frame = pd.read_csv(self.data_dir / "krishibot_preprocessed.csv")
        docs: list[CorpusDoc] = []
        for doc_id, row in frame.iterrows():
            question = str(row["Question"]).strip()
            answer = str(row["Answer"]).strip()
            category = str(row["Category"]).strip()
            crop = str(row["Crop"]).strip()
            docs.append(
                CorpusDoc(
                    doc_id=int(doc_id),
                    category=category,
                    crop=crop,
                    question=question,
                    answer=answer,
                    text=f"{question} {answer} {category} {crop}",
                )
            )
        embeddings = normalize_rows(np.load(self.data_dir / "knowledge_embeddings.npy"))
        return docs, embeddings

    def translate_batch(
        self,
        texts: list[str],
        src_lang: str,
        tgt_lang: str,
        batch_size: int = 4,
    ) -> list[str]:
        tokenizer = self.translator_tokenizer
        tokenizer.src_lang = src_lang
        forced_bos_token_id = tokenizer.convert_tokens_to_ids(tgt_lang)
        outputs: list[str] = []

        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=256,
            ).to(self.device)
            with torch.no_grad():
                generated = self.translator.generate(
                    **encoded,
                    forced_bos_token_id=forced_bos_token_id,
                    num_beams=4,
                    max_new_tokens=256,
                    do_sample=False,
                )
            outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
        return outputs

    def _analyze_image(self, image_bytes: bytes | None, ocr_text: str | None = None) -> dict[str, Any] | None:
        if not image_bytes:
            if ocr_text:
                return {
                    "success": True,
                    "backendUsed": "ব্রাউজার OCR",
                    "ocrText": ocr_text,
                }
            return None

        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        width, height = image.size
        sample = image.resize((128, 128))
        array = np.asarray(sample, dtype=np.float32) / 255.0
        mean_red = float(array[..., 0].mean())
        mean_green = float(array[..., 1].mean())
        mean_blue = float(array[..., 2].mean())
        yellow_index = (mean_red + mean_green) / 2 - mean_blue
        brown_index = mean_red - (mean_green * 0.7)

        if yellow_index > 0.22:
            diagnosis = "পাতায় হলদে ভাব দেখা যাচ্ছে; পুষ্টিঘাটতি বা পরিবেশগত স্ট্রেসের ইঙ্গিত থাকতে পারে।"
            confidence = clamp_score(0.62 + yellow_index * 0.5)
            color_hint = "yellowing / chlorosis signal"
        elif brown_index > 0.22:
            diagnosis = "বাদামি বা পোড়া ধরনের রঙের প্রবণতা আছে; দাগ, ব্লাইট বা টিস্যু স্ট্রেস পরীক্ষা করা উচিত।"
            confidence = clamp_score(0.6 + brown_index * 0.45)
            color_hint = "brown stress signal"
        else:
            diagnosis = "দৃশ্যমান রঙে সবুজ টিস্যু প্রাধান্য পাচ্ছে; স্পষ্ট রঙ-ভিত্তিক সংকট কম।"
            confidence = clamp_score(0.56 + mean_green * 0.2)
            color_hint = "green-dominant canopy"

        result = {
            "success": True,
            "backendUsed": "রঙ-ভিত্তিক হালকা ছবি বিশ্লেষণ",
            "agriInference": {
                "diagnosis": diagnosis,
                "confidence": round(confidence, 4),
                "sources": ["color-heuristic"],
            },
            "imageMeta": {
                "width": width,
                "height": height,
                "colorHint": color_hint,
            },
        }
        if ocr_text:
            result["ocrText"] = ocr_text
        return result

    def _build_answer_english(
        self,
        docs: list[CorpusDoc],
        image_result: dict[str, Any] | None,
        ocr_text: str | None = None,
    ) -> str:
        supporting_sentences: list[str] = []
        seen: set[str] = set()
        for doc in docs:
            if doc.answer not in seen:
                supporting_sentences.append(doc.answer)
                seen.add(doc.answer)
            if len(supporting_sentences) == 2:
                break

        answer = " ".join(supporting_sentences) if supporting_sentences else (
            "Please examine the field carefully and consult the local agricultural extension office."
        )
        if image_result and image_result.get("agriInference"):
            diagnosis = str(image_result["agriInference"].get("diagnosis", "")).strip()
            if diagnosis:
                answer = f"{answer} Field image hint: {diagnosis}"
        if ocr_text:
            answer = f"{answer} OCR hint: {ocr_text[:180]}"
        return answer

    def _build_evidence(
        self,
        doc_ids: list[int],
        query_embedding: np.ndarray,
    ) -> list[dict[str, Any]]:
        if not doc_ids:
            return []

        titles = [self.docs[doc_id].question for doc_id in doc_ids]
        snippets = [self.docs[doc_id].answer for doc_id in doc_ids]
        translated_titles = self.translate_batch(titles, "eng_Latn", "ben_Beng")
        translated_snippets = self.translate_batch(snippets, "eng_Latn", "ben_Beng")

        similarities = self.doc_embeddings @ query_embedding
        evidence: list[dict[str, Any]] = []
        for index, doc_id in enumerate(doc_ids):
            doc = self.docs[doc_id]
            confidence = clamp_score(0.48 + max(float(similarities[doc_id]), 0.0) * 0.42 - index * 0.04)
            evidence.append(
                {
                    "title": translated_titles[index],
                    "crop": doc.crop,
                    "category": doc.category,
                    "snippet": translated_snippets[index],
                    "confidence": round(confidence, 4),
                }
            )
        return evidence

    def _surface_dialect_answer(
        self,
        answer_standard: str,
        output_dialect: str,
    ) -> tuple[str, bool]:
        generated = answer_standard
        used_banglat5 = False

        if self.dialect_generator.available:
            try:
                candidate = self.dialect_generator.convert_to_dialect(
                    answer_standard,
                    output_dialect,
                )
                if candidate and lexical_overlap(answer_standard, candidate) < 0.98:
                    generated = candidate
                    used_banglat5 = True
            except Exception:
                generated = answer_standard
                used_banglat5 = False

        if not used_banglat5:
            memory_candidate = self.dialect_memory.convert_to_dialect(
                answer_standard,
                output_dialect,
            )
            if memory_candidate:
                generated = memory_candidate

        return generated, used_banglat5

    def chat(
        self,
        message: str,
        dialect: str = "চিটাগং",
        image_bytes: bytes | None = None,
        ocr_text: str | None = None,
    ) -> dict[str, Any]:
        user_message = str(message).strip()
        if ocr_text:
            user_message = f"{user_message}\nOCR: {str(ocr_text).strip()}"
        detection = self.dialect_detector.predict(user_message)
        detected_dialect = detection.label
        output_dialect = detected_dialect if dialect == "auto" else str(dialect)

        query_embedding = normalize_rows(
            self.embedder.encode([user_message], convert_to_numpy=True, show_progress_bar=False)
        )[0]
        top_doc_ids = self.retriever.retrieve_ids(user_message, query_embedding, k=3, search_k=48)
        docs = [self.docs[doc_id] for doc_id in top_doc_ids]
        image_result = self._analyze_image(image_bytes, ocr_text=ocr_text)

        answer_english = self._build_answer_english(docs, image_result, ocr_text=ocr_text)
        answer_standard = self.translate_batch([answer_english], "eng_Latn", "ben_Beng")[0]
        answer_dialect, used_banglat5 = self._surface_dialect_answer(
            answer_standard,
            output_dialect,
        )
        evidence = self._build_evidence(top_doc_ids, query_embedding)

        average_evidence = (
            float(sum(item["confidence"] for item in evidence) / len(evidence)) if evidence else 0.58
        )
        image_confidence = None
        if image_result and image_result.get("agriInference"):
            image_confidence = float(image_result["agriInference"].get("confidence", 0.0))

        return {
            "answerDialect": answer_dialect,
            "answerStandard": answer_standard,
            "detectedDialect": detected_dialect,
            "outputDialect": output_dialect,
            "retrievalStrategy": "BanglaBERT-Agri + গ্রাফ-সচেতন রিট্রিভাল + BanglaT5-উপভাষা",
            "noveltySignals": [
                "মনোযোগ-ভিত্তিক BanglaBERT উপভাষা সনাক্তকরণ",
                "গ্রাফ-সচেতন হাইব্রিড রিট্রিভাল",
                "ফাইন-টিউনড BanglaT5 উপভাষা রূপান্তর" if used_banglat5 else "সমান্তরাল উপভাষা মেমরি ফলব্যাক",
                "প্রমিত বাংলা ও কৃষকের উপভাষা - দুই স্তরের উত্তর",
            ],
            "evidence": evidence,
            "metrics": {
                "evidenceConfidence": round(clamp_score(average_evidence), 4),
                "dialectResonance": round(clamp_score(0.52 + detection.confidence * 0.42), 4),
                "groundedness": round(clamp_score(0.62 + average_evidence * 0.34), 4),
                "imageConfidence": round(image_confidence, 4) if isinstance(image_confidence, float) else None,
            },
            "imageResult": image_result,
            "modelUsed": "BanglaBERT-Agri + MPNet + NLLB-600M + BanglaT5-উপভাষা",
            "fallbackLevel": 0 if used_banglat5 else 1,
        }
