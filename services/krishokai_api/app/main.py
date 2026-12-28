from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse


ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai.serving_pipeline import KrishokAIServingPipeline

DEFAULT_DIALECT = "চিটাগং"


app = FastAPI(
    title="KrishokAI API",
    version="1.0.0",
    summary="Deployable dialect-aware agricultural assistant backend",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_pipeline: KrishokAIServingPipeline | None = None
_stt_service: Any | None = None


def get_pipeline() -> KrishokAIServingPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = KrishokAIServingPipeline(root=ROOT)
    return _pipeline


def get_stt_service() -> Any:
    global _stt_service
    if _stt_service is None:
        from src.krishokai.stt_service import DialectConstrainedSTT

        _stt_service = DialectConstrainedSTT(root=ROOT)
    return _stt_service


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
async def chat(request: Request) -> JSONResponse:
    content_type = request.headers.get("content-type", "")

    if "multipart/form-data" in content_type:
        form = await request.form()
        message = str(form.get("message") or "").strip()
        dialect = str(form.get("dialect") or DEFAULT_DIALECT).strip() or DEFAULT_DIALECT
        ocr_text = str(form.get("ocrText") or "").strip() or None
        image_name = str(form.get("imageName") or "").strip() or None
        image = form.get("image")
        if image_name is None and image is not None:
            image_name = str(getattr(image, "filename", "") or "").strip() or None
        image_bytes = None
        if image is not None and hasattr(image, "read"):
            image_bytes = await image.read()
    else:
        payload = await request.json()
        message = str(payload.get("message") or "").strip()
        dialect = str(payload.get("dialect") or DEFAULT_DIALECT).strip() or DEFAULT_DIALECT
        ocr_text = str(payload.get("ocrText") or "").strip() or None
        image_name = str(payload.get("imageName") or "").strip() or None
        image_bytes = None

    if not message:
        message = "এই ছবিতে কী সমস্যা দেখা যাচ্ছে এবং কী করণীয়?"

    result = get_pipeline().chat(
        message=message,
        dialect=dialect,
        image_bytes=image_bytes,
        ocr_text=ocr_text,
        image_name=image_name,
    )
    return JSONResponse(result)


@app.post("/stt")
async def stt(request: Request) -> JSONResponse:
    form = await request.form()
    dialect = str(form.get("dialect") or DEFAULT_DIALECT).strip() or DEFAULT_DIALECT
    audio = form.get("audio")
    audio_bytes = b""
    if audio is not None and hasattr(audio, "read"):
        audio_bytes = await audio.read()

    try:
        result = get_stt_service().transcribe_audio(
            audio_bytes=audio_bytes,
            selected_dialect=dialect,
        )
    except ModuleNotFoundError as exc:
        return JSONResponse(
            {
                "transcript": "",
                "selectedDialect": dialect,
                "detectedDialect": dialect,
                "confidence": 0.0,
                "accepted": False,
                "warning": (
                    "STT dependency missing. Install faster-whisper from "
                    "services/krishokai_api/requirements.txt to enable voice."
                ),
                "modelUsed": f"unavailable: {exc.name}",
            },
            status_code=503,
        )
    return JSONResponse(
        {
            "transcript": result.transcript,
            "selectedDialect": result.selected_dialect,
            "detectedDialect": result.detected_dialect,
            "confidence": result.confidence,
            "accepted": result.accepted,
            "warning": result.warning,
            "modelUsed": result.model_used,
        }
    )
