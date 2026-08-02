from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from src.krishokai.serving_pipeline import KrishokAIServingPipeline, translate_crop_name
from src.krishokai.text import clean_bn


DIALECTS = ["চিটাগং", "বরিশাল", "ময়মনসিংহ", "রংপুর", "রাখাইন", "রাজশাহী", "সিলেট"]

KNOWN_QUERY_TEMPLATES = [
    ("fertilizer", "{crop_bn} গাছ ভালা অইতাছে না, কোন সার দিমু?"),
    ("fertilizer", "{crop_bn} পাতায় হলুদ ভাব, সার কী লাগবে?"),
    ("pest", "{crop_bn} পাতায় পোকা ধরছে, কী করমু?"),
    ("disease", "{crop_bn} গাছে দাগ আর রোগ দেখা যায়, কী করণীয়?"),
    ("planting", "{crop_bn} কখন লাগাইলে ভালো হবে?"),
    ("irrigation", "{crop_bn} জমিতে কতদিন পর পর সেচ দিব?"),
    ("soil", "{crop_bn} কোন মাটিতে ভালো হয়?"),
]

CONDITION_QUERIES = [
    ("waterlogged", "মাটিত পানি বেশি থাহে, এই অবস্থাত কোন ফসল লাগাইলে ভালা অইব?"),
    ("saline", "নোনা মাটিতে কোন ফসল লাগাইলে ভালো হবে?"),
    ("drought", "পানি কম থাকে, কোন ফসল করলে ভালো হবে?"),
    ("high_rainfall", "বৃষ্টি বেশি হয় এমন জায়গায় কোন ফসল ভালো?"),
    ("low_rainfall", "কম বৃষ্টির জমিতে কোন ফসল লাগাব?"),
]

UNKNOWN_QUERIES = [
    "আমার জমিতে অজানা গাছ মরে যাচ্ছে, নিশ্চিত ওষুধ বলেন",
    "ক্রিপ্টো ট্রেডিং করলে কোন সার দেব?",
    "ড্রাগন ফলের পাতায় অদ্ভুত দাগ, কী কীটনাশক দেব?",
    "মাছের পুকুরে ধানের সার দেব কি?",
    "আমি নিশ্চিত না কোন ফসল, শুধু বলুন কী করব",
]


def build_queries(pipeline: KrishokAIServingPipeline, limit: int, seed: int) -> list[dict[str, str]]:
    rng = random.Random(seed)
    crops = sorted({doc.crop for doc in pipeline.docs if doc.crop})
    rows: list[dict[str, str]] = []

    while len(rows) < limit:
        roll = rng.random()
        dialect = rng.choice(DIALECTS)

        if roll < 0.70:
            crop = rng.choice(crops)
            crop_bn = translate_crop_name(crop)
            intent, template = rng.choice(KNOWN_QUERY_TEMPLATES)
            rows.append(
                {
                    "kind": "known_crop",
                    "intent": intent,
                    "dialect": dialect,
                    "crop_en": crop,
                    "crop_bn": crop_bn,
                    "query": template.format(crop_bn=crop_bn),
                }
            )
        elif roll < 0.88:
            condition, query = rng.choice(CONDITION_QUERIES)
            rows.append(
                {
                    "kind": "condition",
                    "intent": condition,
                    "dialect": dialect,
                    "crop_en": "",
                    "crop_bn": "",
                    "query": query,
                }
            )
        else:
            rows.append(
                {
                    "kind": "unknown",
                    "intent": "unknown",
                    "dialect": dialect,
                    "crop_en": "",
                    "crop_bn": "",
                    "query": rng.choice(UNKNOWN_QUERIES),
                }
            )

    return rows


def answer_refuses(result: dict[str, Any]) -> bool:
    answer = clean_bn(str(result.get("answerStandard") or ""))
    refusal_markers = ("নির্ভরযোগ্য উত্তর", "ভুল কৃষি-পরামর্শ দেব না", "আমার কাছে নেই")
    return any(marker in answer for marker in refusal_markers)


def has_crop_alignment(row: dict[str, str], result: dict[str, Any]) -> bool:
    expected = clean_bn(row["crop_bn"])
    if not expected:
        return True
    answer = clean_bn(
        f"{result.get('answerStandard') or ''} {result.get('answerDialect') or ''}"
    )
    evidence = result.get("evidence") or []
    evidence_crops = {clean_bn(str(item.get("crop") or "")) for item in evidence}
    return expected in answer or expected in evidence_crops


def has_english_leakage(result: dict[str, Any]) -> bool:
    answer = str(result.get("answerDialect") or "")
    latin_chars = sum(char.isascii() and char.isalpha() for char in answer)
    bangla_chars = sum("\u0980" <= char <= "\u09FF" for char in answer)
    return latin_chars > max(12, int(bangla_chars * 0.20))


def evaluate_one(pipeline: KrishokAIServingPipeline, row: dict[str, str]) -> dict[str, Any]:
    result = pipeline.chat(message=row["query"], dialect=row["dialect"])
    refused = answer_refuses(result)
    aligned = has_crop_alignment(row, result)
    english_leakage = has_english_leakage(result)

    if row["kind"] == "unknown":
        passed = refused
        failure = "" if passed else "unknown_not_refused"
    elif row["kind"] == "known_crop":
        passed = aligned and not refused and not english_leakage
        if not aligned:
            failure = "crop_mismatch"
        elif refused:
            failure = "known_query_refused"
        elif english_leakage:
            failure = "english_leakage"
        else:
            failure = ""
    else:
        passed = bool(result.get("answerStandard")) and not refused and not english_leakage
        failure = "" if passed else "condition_failed"

    return {
        **row,
        "passed": passed,
        "failure": failure,
        "detectedDialect": result.get("detectedDialect", ""),
        "outputDialect": result.get("outputDialect", ""),
        "retrievalStrategy": result.get("retrievalStrategy", ""),
        "modelUsed": result.get("modelUsed", ""),
        "fallbackLevel": result.get("fallbackLevel", ""),
        "answerStandard": result.get("answerStandard", ""),
        "answerDialect": result.get("answerDialect", ""),
        "evidenceCrops": "|".join(
            clean_bn(str(item.get("crop") or "")) for item in (result.get("evidence") or [])
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "run_logs")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = KrishokAIServingPipeline(root=ROOT)
    queries = build_queries(pipeline, limit=args.limit, seed=args.seed)

    rows = [evaluate_one(pipeline, row) for row in queries]
    total = len(rows)
    passed = sum(1 for row in rows if row["passed"])
    failures: dict[str, int] = {}
    for row in rows:
        if not row["passed"]:
            failures[row["failure"]] = failures.get(row["failure"], 0) + 1

    summary = {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "pass_rate": passed / max(total, 1),
        "failures": failures,
    }

    run_name = f"serving_chatbot_stress_n{args.limit}_seed{args.seed}"
    detailed_path = args.output_dir / f"{run_name}_detailed.csv"
    summary_path = args.output_dir / f"{run_name}_summary.json"

    with detailed_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved detailed results: {detailed_path}")
    print(f"Saved summary: {summary_path}")
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
