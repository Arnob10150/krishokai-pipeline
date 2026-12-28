"""
Review revision (Q1-005): the experimental speech channel on real dialect speech.

Data: Ben-10 validation split (bengaliAI/Ben-10, CC0), the four districts that map
one-to-one onto KrishokAI dialects (barishal, chittagong, rangpur, sylhet); the
reference transcripts are written in the dialect.
ASR: faster-whisper "small", exactly as src/krishokai/stt_service.py (bn, FP16,
beam 5, VAD, temperature 0). Reports WER/CER after punctuation/space
normalisation, and dialect-ID accuracy of the deployed classifier on the ASR
transcript vs on the gold transcript. Writes outputs/kbs/review/asr_summary.json.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from faster_whisper import WhisperModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from review_common import RDIR, ROOT, DeployedClassifier, class_ids  # noqa: E402
from common_dialect import utf8_stdout  # noqa: E402

utf8_stdout()
DATA = ROOT / "data" / "external" / "ben10_valid"
MAP = {"barishal": "Barisal", "chittagong": "Chittagong", "rangpur": "Rangpur", "sylhet": "Sylhet"}
PUNCT = re.compile(r"[^\w\u0980-\u09FF\s]|[_\u0964\u0965]")


def norm(t):
    return " ".join(PUNCT.sub(" ", unicodedata.normalize("NFC", str(t))).split())


def edits(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


assert edits("kitten", "sitting") == 3 and edits([], ["a"]) == 1   # self-check

meta = pd.read_csv(DATA / "valid.csv")
meta = meta[meta.district.isin(MAP) & meta.file_name.map(lambda f: (DATA / "wav" / f).exists())].reset_index(drop=True)
ASR = os.getenv("ASR_MODEL", "small")   # "small" = served faster-whisper; else an HF Whisper id run with transformers
TAG = "" if ASR == "small" else "_" + ASR.replace("\\", "/").rstrip("/").split("/")[-1]
FW = ASR == "small" or Path(ASR).is_dir()   # faster-whisper (served path): built-in "small" or a CTranslate2 dir
hyp, secs, dur = [], [], []
if FW:
    model = WhisperModel(ASR, device="cpu", compute_type="int8", download_root=str(ROOT / "models" / "stt_cache"))
else:
    import torch
    from scipy.io import wavfile
    from transformers import pipeline
    model = pipeline("automatic-speech-recognition", model=ASR, device=0, torch_dtype=torch.float16,
                     model_kwargs={"cache_dir": str(ROOT / "models" / "stt_cache")})
for f in meta.file_name:
    t0 = time.perf_counter()
    if FW:
        segs, info = model.transcribe(str(DATA / "wav" / f), language="bn", task="transcribe", beam_size=5,
                                      vad_filter=True, condition_on_previous_text=False, temperature=0.0)
        hyp.append(" ".join(s.text for s in segs)); d = info.duration
    else:
        sr, a = wavfile.read(str(DATA / "wav" / f)); a = a.astype("float32") / 32768.0  # PCM16 mono
        hyp.append(model({"raw": a, "sampling_rate": sr}, chunk_length_s=30,
                         generate_kwargs={"language": "bn", "task": "transcribe", "num_beams": 5})["text"]); d = len(a) / sr
    secs.append(time.perf_counter() - t0); dur.append(d)
    if len(hyp) % 50 == 0: print(f"asr {len(hyp)}/{len(meta)}", flush=True)
meta["hyp"] = hyp
ref_n, hyp_n = meta.transcripts.map(norm), meta.hyp.map(norm)
we = [edits(r.split(), h.split()) for r, h in zip(ref_n, hyp_n)]; wn = [len(r.split()) for r in ref_n]
ce = [edits(r.replace(" ", ""), h.replace(" ", "")) for r, h in zip(ref_n, hyp_n)]; cn = [len(r.replace(" ", "")) for r in ref_n]
meta["wer"] = np.array(we) / np.maximum(wn, 1); meta["dialect"] = meta.district.map(MAP)
del model
clf = DeployedClassifier()
gold = class_ids(meta.dialect)
meta["id_gold_text"] = clf.predict(meta.transcripts) == gold
meta["id_asr_text"] = clf.predict(meta.hyp) == gold
res = dict(asr_model=ASR, dataset="Ben-10 valid (CC0), 4 districts", n=int(len(meta)), audio_hours=float(sum(dur) / 3600),
           wer_pct=float(sum(we) / sum(wn) * 100), cer_pct=float(sum(ce) / sum(cn) * 100),
           real_time_factor=float(sum(secs) / sum(dur)),
           dialect_id_on_gold_transcript_pct=float(meta.id_gold_text.mean() * 100),
           dialect_id_on_asr_transcript_pct=float(meta.id_asr_text.mean() * 100),
           per_district={d: dict(n=int((meta.district == d).sum()),
                                 wer_pct=float(np.sum(np.array(we)[meta.district == d]) / np.sum(np.array(wn)[meta.district == d]) * 100),
                                 id_gold=float(meta.id_gold_text[meta.district == d].mean() * 100),
                                 id_asr=float(meta.id_asr_text[meta.district == d].mean() * 100)) for d in MAP})
meta.to_csv(RDIR / f"asr_ben10_rows{TAG}.csv", index=False, encoding="utf-8")
json.dump(res, open(RDIR / f"asr_summary{TAG}.json", "w"), indent=1)
print(json.dumps(res, indent=1), flush=True)
