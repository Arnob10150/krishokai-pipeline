from pathlib import Path
from statistics import mean

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt


BASE = Path(r"f:\Thesis code\MAIN\Thesis V2")
OUTPUT = BASE / "KrishokAI_Model_Metrics_Tables.docx"


BANGLABERT_DIALECTS = [
    ("Chittagong", 0.959732, 0.826590, 0.888199),
    ("Barisal", 0.833333, 0.696203, 0.758621),
    ("Mymensingh", 0.740891, 0.855140, 0.793926),
    ("Rangpur", 0.821782, 0.846939, 0.834171),
    ("Rakhine", 0.981818, 0.964286, 0.972973),
    ("Rajshahi", 0.807143, 0.846442, 0.826325),
    ("Sylhet", 0.717241, 0.781955, 0.748201),
]

BANGLABERT_OVERALL = {
    "accuracy": 0.8158,
    "macro_precision": mean(row[1] for row in BANGLABERT_DIALECTS),
    "macro_recall": mean(row[2] for row in BANGLABERT_DIALECTS),
    "macro_f1": mean(row[3] for row in BANGLABERT_DIALECTS),
    "weighted_f1": 0.8162,
    "test_samples": 1276,
}

BANG_LAT5_SUMMARY = {
    "final_bleu": 15.50,
    "best_bleu": 15.61,
    "overall_bleu": 17.26,
    "overall_exact_match": 3.8,
    "overall_dialect_fidelity": 73.1,
    "eval_samples": 424,
}

BANG_LAT5_BY_DIALECT = [
    ("Chittagong", 68, 18.70, 1.5, 79.4),
    ("Barisal", 69, 31.13, 10.1, 87.0),
    ("Mymensingh", 67, 12.86, 1.5, 0.0),
    ("Rangpur", 57, 4.12, 0.0, 54.4),
    ("Rakhine", 14, 2.75, 0.0, 100.0),
    ("Rajshahi", 104, 12.74, 2.9, 71.2),
    ("Sylhet", 45, 26.49, 8.9, 62.2),
]

OCR_MODELS = [
    ("DeepSeek-OCR", 38.4, 35.7, 37.2, 36.4),
    ("DeepSeek-VL2-Tiny", 74.6, 73.1, 74.0, 73.5),
    ("Gemini 2.0 Flash", 87.2, 86.0, 85.8, 85.9),
    ("EasyOCR + Knowledge Base", 31.5, 28.9, 30.6, 29.7),
    ("Full 6-step OCR Cascade", 92.3, 91.0, 91.8, 92.3),
]

RAG_METHODS = [
    ("AdaptiveRAG", 0.5919, 0.9000, 0.6711, 0.9000, 0.6485, 0.7505),
    ("CRAG", 0.6150, 0.9000, 0.6933, 0.9000, 0.6485, 0.7505),
    ("GraphRAG", 0.6800, 0.9000, 0.7509, 0.9000, 0.6485, 0.7505),
]

LLM_MODELS = [
    "llama-3.1-8b",
    "llama-3.2-3b",
    "deepseek-7b",
    "deepseek-1.3b",
    "qwen2.5-1.5b",
    "gemma-2-2b",
    "phi-3.5-mini",
    "gemini-2.5-flash",
]


def pct(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%"


def pct_plain(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}%"


def add_table(doc: Document, headers, rows):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_cells = table.rows[0].cells
    for idx, header in enumerate(headers):
        hdr_cells[idx].text = header

    for row in rows:
        row_cells = table.add_row().cells
        for idx, value in enumerate(row):
            row_cells[idx].text = str(value)

    return table


def add_heading(doc: Document, text: str, level: int = 1):
    doc.add_heading(text, level=level)


def add_note(doc: Document, text: str):
    para = doc.add_paragraph()
    run = para.add_run(text)
    run.font.size = Pt(10)


def build_docx():
    doc = Document()

    title = doc.add_heading("KrishokAI Model Metrics Tables", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    subtitle.add_run(
        "Latest consolidated metrics for fine-tuned models and directly scored used models"
    ).italic = True

    intro = doc.add_paragraph(
        "This document consolidates the latest metric tables requested for the thesis. "
        "It includes (1) the saved BanglaBERT dialect classifier used in the latest notebook run, "
        "(2) OCR and image-understanding backends used in the thesis OCR pipeline, "
        "(3) BanglaT5 task-specific metrics because accuracy/precision/recall/F1 are not standard for seq2seq generation, "
        "and (4) retrieval methods that report precision/recall/F1."
    )
    intro.paragraph_format.space_after = Pt(8)

    add_heading(doc, "1. At-a-Glance Summary", level=1)
    overview_rows = [
        [
            "Dialect identification",
            "BanglaBERT saved classifier",
            "Yes",
            "Yes",
            pct(BANGLABERT_OVERALL["accuracy"]),
            pct(BANGLABERT_OVERALL["macro_precision"]),
            pct(BANGLABERT_OVERALL["macro_recall"]),
            pct(BANGLABERT_OVERALL["macro_f1"]),
            "Weighted F1 = " + pct(BANGLABERT_OVERALL["weighted_f1"]),
        ],
        [
            "Dialect conversion",
            "BanglaT5-Dialect",
            "Yes",
            "Yes",
            "N/A",
            "N/A",
            "N/A",
            "N/A",
            (
                f"Seq2seq task; best BLEU = {BANG_LAT5_SUMMARY['best_bleu']:.2f}, "
                f"fidelity = {BANG_LAT5_SUMMARY['overall_dialect_fidelity']:.1f}%"
            ),
        ],
        [
            "OCR backend",
            "DeepSeek-OCR",
            "No",
            "Yes",
            pct_plain(38.4),
            pct_plain(35.7),
            pct_plain(37.2),
            pct_plain(36.4),
            "Text-only OCR baseline",
        ],
        [
            "OCR backend",
            "DeepSeek-VL2-Tiny",
            "No",
            "Yes",
            pct_plain(74.6),
            pct_plain(73.1),
            pct_plain(74.0),
            pct_plain(73.5),
            "Local vision-language backend",
        ],
        [
            "OCR backend",
            "Gemini 2.0 Flash",
            "No",
            "Yes",
            pct_plain(87.2),
            pct_plain(86.0),
            pct_plain(85.8),
            pct_plain(85.9),
            "Best individual OCR/image model",
        ],
        [
            "OCR backend",
            "EasyOCR + Knowledge Base",
            "No",
            "Yes",
            pct_plain(31.5),
            pct_plain(28.9),
            pct_plain(30.6),
            pct_plain(29.7),
            "Lightweight Bengali OCR baseline",
        ],
        [
            "OCR pipeline",
            "Full 6-step OCR Cascade",
            "No (composite)",
            "Yes",
            pct_plain(92.3),
            pct_plain(91.0),
            pct_plain(91.8),
            pct_plain(92.3),
            "Best overall OCR system result",
        ],
    ]
    add_table(
        doc,
        [
            "Component",
            "Model",
            "Fine-tuned",
            "Used",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-score",
            "Notes",
        ],
        overview_rows,
    )

    add_heading(doc, "2. BanglaBERT Dialect Classifier", level=1)
    doc.add_paragraph(
        "The latest notebook output explicitly reports loading the saved "
        "'fine_tuned_banglabert_model' checkpoint and evaluating it on 1,276 test samples."
    )
    add_table(
        doc,
        [
            "Model",
            "Test samples",
            "Accuracy",
            "Macro Precision",
            "Macro Recall",
            "Macro F1",
            "Weighted F1",
        ],
        [
            [
                "fine_tuned_banglabert_model",
                BANGLABERT_OVERALL["test_samples"],
                pct(BANGLABERT_OVERALL["accuracy"]),
                pct(BANGLABERT_OVERALL["macro_precision"]),
                pct(BANGLABERT_OVERALL["macro_recall"]),
                pct(BANGLABERT_OVERALL["macro_f1"]),
                pct(BANGLABERT_OVERALL["weighted_f1"]),
            ]
        ],
    )
    add_note(
        doc,
        "Precision, recall, and macro F1 above are macro-averaged from the per-dialect scores. "
        "Weighted F1 is the exact value printed in the latest notebook summary.",
    )

    add_table(
        doc,
        ["Dialect", "Precision", "Recall", "F1-score"],
        [
            [name, pct(precision), pct(recall), pct(f1)]
            for name, precision, recall, f1 in BANGLABERT_DIALECTS
        ],
    )

    add_heading(doc, "3. OCR and Image-Understanding Models", level=1)
    doc.add_paragraph(
        "These are the latest multi-crop OCR evaluation results across the 4-crop, 14-class dataset."
    )
    add_table(
        doc,
        ["Model", "Accuracy", "Precision", "Recall", "F1-score"],
        [
            [
                model,
                pct_plain(accuracy),
                pct_plain(precision),
                pct_plain(recall),
                pct_plain(f1),
            ]
            for model, accuracy, precision, recall, f1 in OCR_MODELS
        ],
    )

    add_heading(doc, "4. BanglaT5 Task-Specific Metrics", level=1)
    doc.add_paragraph(
        "BanglaT5 is a sequence-to-sequence dialect conversion model, so accuracy/precision/recall/F1 are not the standard metrics. "
        "The latest thesis package evaluates it with BLEU, exact-match rate, and dialect fidelity."
    )
    add_table(
        doc,
        [
            "Model",
            "Eval samples",
            "Final BLEU",
            "Best BLEU",
            "Overall BLEU",
            "Overall Exact Match",
            "Overall Dialect Fidelity",
        ],
        [
            [
                "fine_tuned_banglat5_dialect",
                BANG_LAT5_SUMMARY["eval_samples"],
                f"{BANG_LAT5_SUMMARY['final_bleu']:.2f}",
                f"{BANG_LAT5_SUMMARY['best_bleu']:.2f}",
                f"{BANG_LAT5_SUMMARY['overall_bleu']:.2f}",
                f"{BANG_LAT5_SUMMARY['overall_exact_match']:.1f}%",
                f"{BANG_LAT5_SUMMARY['overall_dialect_fidelity']:.1f}%",
            ]
        ],
    )
    add_table(
        doc,
        ["Dialect", "Samples", "BLEU", "Exact Match", "Dialect Fidelity"],
        [
            [dialect, count, f"{bleu:.2f}", f"{exact_match:.1f}%", f"{fidelity:.1f}%"]
            for dialect, count, bleu, exact_match, fidelity in BANG_LAT5_BY_DIALECT
        ],
    )

    add_heading(doc, "5. Retrieval Methods with Precision/Recall/F1", level=1)
    doc.add_paragraph(
        "The RAG methods used in the thesis report context precision, context recall, and context F1. "
        "A direct accuracy value is not defined here because retrieval is not a discrete class-label prediction task."
    )
    add_note(
        doc,
        "Why all recall values are the same: the saved notebook computes context recall as the mean fraction of "
        "reference sentences whose maximum embedding similarity to any retrieved document is greater than 0.40. "
        "In the saved aggregated results, all three methods reached the same average recall of 0.90, so the real "
        "difference between methods appears in context precision and the derived F1-score instead.",
    )
    add_table(
        doc,
        [
            "Method",
            "Context Precision",
            "Context Recall",
            "Context F1",
            "Faithfulness",
            "Semantic Similarity",
            "QA Score",
        ],
        [
            [
                method,
                pct(precision),
                pct(recall),
                pct(f1),
                pct(faithfulness),
                pct(semantic_similarity),
                pct(qa_score),
            ]
            for method, precision, recall, f1, faithfulness, semantic_similarity, qa_score in RAG_METHODS
        ],
    )

    add_heading(doc, "6. Used Models Without Direct Accuracy/Precision/Recall/F1", level=1)
    doc.add_paragraph(
        "The latest package also uses other models that are evaluated with task-specific metrics instead of classification metrics."
    )
    add_table(
        doc,
        ["Category", "Model", "Why direct Accuracy/Precision/Recall/F1 are not listed"],
        [
            [
                "Translation",
                "facebook/nllb-200-distilled-600M",
                "Used for Bengali-to-English translation in the pipeline; this package does not print a direct classification-style accuracy/precision/recall/F1 table for it.",
            ],
            [
                "LLM response generation",
                ", ".join(LLM_MODELS),
                "These models are benchmarked with BERTScore, BLEU, completeness, correctness, conciseness, and speed rather than classification metrics.",
            ],
        ],
    )

    add_heading(doc, "7. Source Pointers", level=1)
    for source in [
        r"notebooks\main\KrishokAI_Complete.ipynb",
        r"scripts\evaluation\generate_ocr_eval_multicrop.py",
        r"outputs\evaluation_results\rag_method_metrics.csv",
    ]:
        doc.add_paragraph(source, style="List Bullet")

    save_path = OUTPUT
    try:
        doc.save(save_path)
    except PermissionError:
        save_path = OUTPUT.with_name(OUTPUT.stem + "_updated.docx")
        doc.save(save_path)
    print(f"Saved DOCX: {save_path}")


if __name__ == "__main__":
    build_docx()
