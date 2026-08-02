from __future__ import annotations

import base64
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai.stt_service import DialectConstrainedSTT


STT_SERVICE: DialectConstrainedSTT | None = None


def get_stt_service() -> DialectConstrainedSTT:
    global STT_SERVICE
    if STT_SERVICE is None:
        STT_SERVICE = DialectConstrainedSTT(root=ROOT)
    return STT_SERVICE


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    raw = sys.stdin.buffer.read()
    payload = json.loads(raw.decode("utf-8").strip() or "{}")
    audio_base64 = payload.get("audioBase64")
    audio_bytes = base64.b64decode(audio_base64) if audio_base64 else b""
    selected_dialect = str(payload.get("dialect") or "").strip()

    result = get_stt_service().transcribe_audio(
        audio_bytes=audio_bytes,
        selected_dialect=selected_dialect,
    )
    json.dump(
        {
            "transcript": result.transcript,
            "selectedDialect": result.selected_dialect,
            "detectedDialect": result.detected_dialect,
            "confidence": result.confidence,
            "accepted": result.accepted,
            "warning": result.warning,
            "modelUsed": result.model_used,
        },
        sys.stdout,
        ensure_ascii=False,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
