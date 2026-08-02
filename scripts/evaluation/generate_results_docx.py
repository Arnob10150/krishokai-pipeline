"""
Generate Results Section DOCX for KrishokAI Thesis
Each figure: Image → Figure Caption → Concise Description
"""
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from pathlib import Path
import os

BASE = Path(r"f:\Thesis code\MAIN\Thesis V2")
PLOTS = BASE / "outputs" / "plots"
OUTPUT = BASE / "KrishokAI_Results_Section.docx"

# ─── Figure metadata: (filename, caption, description) ───
figures = [
    (
        "figure_01.png",
        "Figure 1: Dataset Quality and Distribution Analysis",
        "The three subplots show the dialect sample distribution (ranging from ~180 Sylhet to ~900 Chittagong samples), the Krishibot QNA category distribution across 8 crop categories (Vegetable crops and Fruits being most represented), and the answer word count distribution peaking at 12–16 words. After preprocessing, 4,251 dialect samples and 3,330 QNA pairs were retained."
    ),
    (
        "figure_02.png",
        "Figure 2: BanglaBERT Dialect Classification — Confusion Matrix",
        "The 7×7 confusion matrix shows BanglaBERT achieving 81.58% overall accuracy across seven dialects, with Rakhine (96.4%) and Rangpur (84.7%) performing best, while the most frequent misclassifications occur between geographically adjacent dialects such as Barisal–Mymensingh (27 errors) and Sylhet–Mymensingh (17 errors)."
    ),
    (
        "figure_03.png",
        "Figure 3: BanglaT5 Training and Evaluation Loss with BLEU Score Progression",
        "Over 5 training epochs, the training loss decreased from 5.15 to 2.35 and evaluation loss from 3.28 to 2.60, with the SacreBLEU score improving from 7.7 to a peak of 15.61 at epoch 4, demonstrating effective fine-tuning of BanglaT5 for the standard Bengali to dialect conversion task without severe overfitting."
    ),
    (
        "figure_04.png",
        "Figure 4: BanglaT5 Per-Dialect BLEU Score and Exact Match Percentage",
        "Per-dialect BLEU scores range from Barisal (31.1) and Sylhet (26.5) at the top to Rangpur (4.1) and Rakhine (2.7) at the bottom, with corresponding exact match rates of 10.1% and 8.9% for Barisal and Sylhet versus 0% for Rangpur and Rakhine, yielding an overall BLEU of 17.26 and 3.8% exact match across 424 evaluation samples."
    ),
    (
        "figure_05.png",
        "Figure 5: BanglaT5 Output Dialect Confusion Matrix (BanglaBERT Classification)",
        "Cross-validating BanglaT5 outputs using BanglaBERT classification, Rakhine achieved 100% dialect accuracy, Barisal 87.0%, Chittagong 79.4%, and Rajshahi 71.2%, while Mymensingh showed 0% accuracy with its outputs consistently misclassified as other dialects, resulting in an overall dialect fidelity of 73.1%."
    ),
    (
        "figure_06.png",
        "Figure 6: RAG Comparison — GraphRAG vs Simple FAISS",
        "Across 10 agricultural queries, both GraphRAG and Simple FAISS show comparable retrieval times (~9 ms), with Simple FAISS achieving slightly higher average cosine similarity (5.35 vs 4.69), though GraphRAG provides additional benefits through its knowledge graph structure (4,004 nodes, 8,055 edges) enabling multi-hop reasoning and entity-aware retrieval."
    ),
    (
        "figure_07.png",
        "Figure 7: LLM Quality Score Distribution — Completeness, Correctness, and Conciseness",
        "Box plots across five LLMs and three prompting strategies show Llama 3.2 3B achieving perfect 5.0 scores in completeness, correctness, and conciseness across all strategies, while DeepSeek 1.3B degrades notably under chain-of-thought prompting (correctness dropping to 1.30), and Gemini 2.5 Flash scored 0.0 due to API quota exhaustion."
    ),
    (
        "figure_08.png",
        "Figure 8: Model × Strategy Performance Heatmap",
        "The heatmap shows Llama 3.2 3B with zero-shot prompting achieving the highest BERTScore (0.65) with perfect quality scores, while Llama 3.2 3B few-shot achieves the best BLEU (2.32); DeepSeek 1.3B exhibits a clear degradation from zero-shot (BERTScore 0.33) to chain-of-thought (0.26), confirming smaller models benefit less from complex prompting."
    ),
    (
        "figure_09.png",
        "Figure 9: LLM Generation Speed Comparison (Tokens per Second)",
        "DeepSeek 1.3B leads at 22.3 tokens/sec, followed by Llama 3.2 3B (18.6) and Qwen 2.5 1.5B (17.5), while DeepSeek 7B is significantly slower (0.9 tokens/sec) due to CPU offloading, and Gemini 2.5 Flash achieves 7.5 tokens/sec limited by network latency."
    ),
    (
        "figure_10.png",
        "Figure 10: Per-Dialect Precision, Recall, and F1-Score (BanglaBERT)",
        "Rakhine achieves the highest F1-score (0.973) due to its linguistically distinct features, followed by Chittagong (0.888) and Rangpur (0.834), while Barisal (0.759) and Sylhet (0.748) show the lowest F1, with recall being the bottleneck for Barisal (0.696) and precision for Sylhet (0.717)."
    ),
    (
        "figure_11.png",
        "Figure 11: Enhanced Evaluation Metrics — KrishokAI",
        "Across six advanced metrics, GraphRAG leads in context precision (0.68) and F1 (0.75) over CRAG (0.62/0.69) and AdaptiveRAG (0.59/0.67), while context recall (0.90), faithfulness (0.90), semantic similarity (0.65), and QA score (0.75) remain consistent across all models, indicating retrieval quality is the dominant factor over the generation model."
    ),
    (
        "figure_12.png",
        "Figure 12: Model × RAG Method — All Evaluation Metrics Heatmap",
        "The cross-tabulation of five LLMs with three RAG methods shows GraphRAG consistently achieving the highest context precision (0.680) and F1 (0.751), while faithfulness (0.900), semantic similarity (0.648), and QA score (0.750) remain stable across all 15 combinations, validating the RAG-first architecture where retrieval quality is the primary determinant of output quality."
    ),
]


def create_docx():
    doc = Document()

    # ── Title ──
    title = doc.add_heading("Results and Analysis", level=0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER

    subtitle = doc.add_paragraph()
    subtitle.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = subtitle.add_run("KrishokAI: A Dialect-Aware Agricultural Chatbot for Bangladeshi Farmers")
    run.font.size = Pt(14)
    run.font.color.rgb = RGBColor(60, 60, 60)
    run.italic = True

    doc.add_paragraph()  # spacer

    # ── Intro paragraph ──
    intro = doc.add_paragraph(
        "This section presents the experimental results and evaluation of the KrishokAI system, "
        "a six-stage dialect-aware agricultural chatbot pipeline. The evaluation covers: "
        "(1) dataset quality analysis, (2) BanglaBERT dialect classification performance, "
        "(3) BanglaT5 dialect conversion quality (novel contribution), "
        "(4) RAG retrieval comparison (GraphRAG vs Simple FAISS), "
        "(5) LLM response quality benchmarking across multiple models and prompting strategies, "
        "and (6) enhanced evaluation metrics including context precision, recall, faithfulness, "
        "and semantic similarity. All experiments were conducted on an NVIDIA RTX 3060 (12 GB VRAM) "
        "with 4-bit NF4 quantization for local LLMs."
    )
    intro.paragraph_format.space_after = Pt(12)

    # ── Add each figure ──
    for i, (filename, caption, description) in enumerate(figures, 1):
        img_path = PLOTS / filename
        if not img_path.exists():
            print(f"⚠️ Missing: {filename}")
            continue

        # Add image
        doc.add_picture(str(img_path), width=Inches(6.2))
        last_paragraph = doc.paragraphs[-1]
        last_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Add figure caption (bold, centered)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(4)
        cap.paragraph_format.space_after = Pt(4)
        run_cap = cap.add_run(caption)
        run_cap.bold = True
        run_cap.font.size = Pt(11)
        run_cap.font.color.rgb = RGBColor(30, 30, 30)

        # Add description
        desc = doc.add_paragraph(description)
        desc.paragraph_format.space_after = Pt(18)
        desc.style.font.size = Pt(11)

        # Add page break after every 2nd figure (except last)
        if i < len(figures):
            doc.add_page_break()

        print(f"  ✅ Added {caption}")

    # ── Save ──
    doc.save(str(OUTPUT))
    print(f"\n✅ DOCX saved to: {OUTPUT}")
    print(f"   Total figures: {len(figures)}")


if __name__ == "__main__":
    create_docx()
