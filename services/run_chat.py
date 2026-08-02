from __future__ import annotations

import base64
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai.serving_pipeline import KrishokAIServingPipeline


PIPELINE: KrishokAIServingPipeline | None = None


def get_pipeline() -> KrishokAIServingPipeline:
    global PIPELINE
    if PIPELINE is None:
        PIPELINE = KrishokAIServingPipeline(root=ROOT)
    return PIPELINE


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    raw = sys.stdin.buffer.read()
    payload = json.loads(raw.decode("utf-8").strip() or "{}")
    image_base64 = payload.get("imageBase64")
    image_bytes = base64.b64decode(image_base64) if image_base64 else None

    result = get_pipeline().chat(
        message=str(payload.get("message") or "").strip(),
        dialect=str(payload.get("dialect") or "চিটাগং").strip() or "চিটাগং",
        image_bytes=image_bytes,
        ocr_text=str(payload.get("ocrText") or "").strip() or None,
        image_name=str(payload.get("imageName") or "").strip() or None,
        model=str(payload.get("model") or "").strip() or None,
    )
    json.dump(result, sys.stdout, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
