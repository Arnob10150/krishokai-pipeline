"""
Separate one-table report: the review as the user wrote it, what was done,
and where it now sits in G24_Thesis_Report V6.docx (section + measured page).
"""
from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
PG = json.loads((ROOT / "outputs" / "kbs" / "thesis_v6_pages.json").read_text(encoding="utf-8"))
PAGES, TOTAL = PG["pages"], PG["total_pages"]
DST = Path(r"F:/Thesis work/v5/V6_Review_Table.docx")
NAVY, GREEN, AMBER, GREY, HEAD = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x1B, 0x7A, 0x1B), \
    RGBColor(0xB3, 0x6B, 0x00), RGBColor(0x59, 0x59, 0x59), "1F3864"
YES, NO = "\u2611", "\u2610"


def at(*labels):
    """Figure/Table labels -> 'Table 4.5 (p.66); Figure 4.13 (p.67)'"""
    out = []
    for l in labels:
        out.append(f"{l} (p.{PAGES[l]})" if l in PAGES else l)
    return "; ".join(out)


# review text is the user's own wording, so each line is recognisable
R = [
 ("Optuna", YES,
  "Bayesian optimisation added: TPE, 20 trials, median pruner, fANOVA importance; winner retrained on full data",
  "\u00a73.8 (p.47\u201348); \u00a74.5.8 (p.66); " + at("Table 4.5", "Figure 4.13")),
 ("Bio inspired optimizer", YES,
  "Particle Swarm Optimisation on the identical budget and search space; update rule given as equation (18)",
  "\u00a73.8 (p.48); \u00a74.5.8 (p.66); " + at("Table 4.5", "Figure 4.13")),
 ("Ablation study \u2014 model to model", YES,
  "Head ablation, 7 variants (attention pooling, gated fusion, multi-sample dropout, class weighting, label smoothing, stock CLS)",
  "\u00a74.5.10 (p.69); " + at("Table 4.8", "Figure 4.16")),
 ("Optimizer to optimizer", YES,
  "8 optimizers: AdamW, Adam, RAdam, NAdam, SGD-Nesterov, RMSprop, Adagrad, Lion. Decoupled weight decay worth 25.7 points",
  "\u00a74.5.9 (p.67); " + at("Table 4.6", "Figure 4.14")),
 ("Architectural specification \u2014 last part of methodology", YES,
  "New section 3.9, placed as the final methodology section, with the organised overview diagram",
  "\u00a73.9 (p.49\u201351); " + at("Figure 3.9", "Table 3.9", "Table 3.10")),
 ("Hyper parameter", YES,
  "Search space table and the final training/decoding settings of every model",
  at("Table 3.8", "Table 3.10")),
 ("T5 50 epochs, early stop", YES,
  "18-epoch model trained up to 50 further epochs, early-stopped at epoch 7. No significant change \u2014 the model had converged",
  "\u00a74.5.12 (p.70); " + at("Table 4.9", "Figure 4.17")),
 ("Metrics extension \u2014 CSI, FMI, F2, Cohen's kappa", YES,
  "Equations (12)\u2013(17) for kappa, MCC, F-beta, CSI, FMI and ECE, each with its symbols defined; applied in every results table",
  "\u00a73.5 (p.43\u201344); " + at("Table 4.4")),
 ("Knowledge Based Systems manuscript (Elsevier)", YES,
  "Separate Elsevier CAS double-column manuscript, 27 pages, compiles with no errors (not part of the thesis file)",
  "F:\\Thesis code\\MAIN\\Thesis V2\\release\\kbs_manuscript\\main.pdf"),
 ("Evaluation matrix \u2014 more in the table", YES,
  "19 metrics reported side by side for 3 models",
  at("Table 4.4")),
 ("Curves \u2014 lift, calibration, training, loss", YES,
  "Reliability diagram, ROC, precision\u2013recall and lift curves; training and validation loss for classifier, T5 and vision",
  at("Figure 4.11", "Figure 4.12", "Figure 4.17", "Figure 4.20")),
 ("A table with all the models", YES,
  "16 models with family, depth \u00d7 width, parameters, precision and role",
  at("Table 3.9")),
 ("RAG \u2014 k=5, try other k, must be cited and indexed", YES,
  "k \u2208 {1,2,3,5,7,10,15} \u00d7 4 retrieval strategies; k=5 is the measured peak; cited refs [73]\u2013[76] (NeurIPS, NAACL)",
  "\u00a74.5.13 (p.71); " + at("Table 4.10", "Figure 4.18")),
 ("For image, 2 more models for comparison", YES,
  "EfficientNet-B0 and MobileNetV3-Large added. Both reach 97.33% vs ResNet-50's 96.14%, at one fifth the parameters",
  "\u00a74.5.14 (p.72); " + at("Table 4.11", "Figure 4.19")),
 ("Explainability \u2014 disease: Grad-CAM and CAM++, local and global", YES,
  "Both methods on two models, per-image and class-level. Corn rust is the exception where the two models disagree (r = 0.07)",
  "\u00a74.5.15 (p.73\u201375); " + at("Figure 4.21", "Figure 4.22", "Table 4.12")),
 ("Predicted result compared with agricultural research, cited", YES,
  "Positioned against 8 published results (Heliyon, J. Imaging, Data in Brief, IEEE COMPAS, Frontiers in Plant Science)",
  "\u00a74.5.18 (p.78); " + at("Table 4.15")),
 ("Significance test, statistical validation", YES,
  "Bootstrap CIs and McNemar in every comparison table; Friedman + Nemenyi per family; Wilcoxon for retrieval; paired-bootstrap BLEU",
  "\u00a73.5 (p.44); \u00a74.5.16 (p.76); " + at("Table 4.13", "Figure 4.23")),
 ("Fractal test, anti-fractal test", NO,
  "NOT DONE \u2014 this is not a standard statistical test name and I could not identify what was meant. The standard non-parametric "
  "battery (McNemar, Wilcoxon, Friedman + Nemenyi, bootstrap) is in place instead. Please tell me the intended test.",
  "needs your confirmation"),
 ("Limitations \u2014 less", YES,
  "Cut to four one-line bullet points",
  "\u00a76.3 (p.86)"),
 ("Multi country", YES,
  "First future-work bullet: the pipeline is language-agnostic apart from three fine-tuned models",
  "\u00a76.4 (p.87)"),
 ("Higher volume", YES,
  "Second future-work bullet: field-collected data prioritising Khulna and Rajshahi, plus re-annotation of short fragments",
  "\u00a76.4 (p.87)"),
 ("1. Dataset \u2014 validate", YES,
  "Provenance, licences, NFC label matching, script filter, global dedup and label-ambiguity removal were already in V5; "
  "stale \u20187\u00d77\u2019 corrected to 8\u00d78",
  "\u00a73.4; " + at("Table 3.1", "Table 3.3")),
 ("2. Related works \u2014 section to section and specific", YES,
  "New section 2.2.6 covering dialect-ID benchmarks, hyper-parameter optimisation and explainability, with the specific "
  "numbers each paper reports",
  "\u00a72.2.6 (p.21\u201322)"),
 ("3. Cited paper \u2014 check journal/conference indexing", YES,
  "48 new references, all indexed venues. arXiv kept only where no indexed version exists (MuRIL, DistilBERT, GraphRAG, CRAG)",
  "References [39]\u2013[86] (p.88\u201394)"),
 ("4. Diagram \u2014 make it more organised", YES,
  "New organised overview diagram: data and pre-processing on top, the five-stage pipeline in the middle, vision/evaluation/output below",
  at("Figure 3.9")),
 ("4b. Image \u2014 600 dpi / improve image quality", NO,
  "PARTLY DONE \u2014 13 of 18 figures regenerated at 600 dpi and checked against the originals. Five are still lower: Fig 3.1 "
  "(your draw.io diagram), Fig 3.2, Fig 3.5, Fig 4.1 (UI screenshot), Fig 4.7. No script reproduces those exactly, so "
  "regenerating would have changed your content. Re-export them from their sources.",
  "13 figures updated; 5 need re-export by you"),
 ("5. Pre-processing \u2014 mention it", YES,
  "Already described in V5 section 3.4; now also summarised in the overview diagram",
  "\u00a73.4; " + at("Figure 3.9")),
 ("6. Keep everything in a repository", YES,
  "Already in V5 Appendix A.2; all new experiment code lives in scripts/kbs/",
  "Appendix A.2 (p.95)"),
 ("7. Mention what you did, avoid the programming part", YES,
  "All new text is written at method level. No code listings anywhere in the new sections",
  "throughout Chapters 3 and 4"),
 ("8. Improve the result (optimisation update)", YES,
  "8-model heterogeneous ensemble reaches 89.67%, and 97.00% at 80% coverage. The remaining 4% is traced to annotation "
  "noise in the source corpora, not to the model",
  "\u00a74.5.17 (p.77); " + at("Table 4.14", "Figure 4.24")),
 ("9. Ablation study \u2014 how the performance is happening", YES,
  "Covered by the head ablation plus the 8-encoder base-model study",
  "\u00a74.5.10\u201311; " + at("Table 4.8", "Table 4.7")),
 ("11. Methodology's last part / start of experimental results", YES,
  "Architectural specification placed as the last methodology section, exactly as asked",
  "\u00a73.9 (p.49\u201351)"),
 ("13. Metric extension for each model", YES,
  "The extended suite is applied per model across the classifier, optimizer, backbone, ablation and vision tables",
  at("Table 4.4", "Table 4.6", "Table 4.7", "Table 4.8", "Table 4.11")),
 ("14. More parameters for the evaluation matrix", YES,
  "Accuracy, balanced accuracy, macro P/R/F1, weighted F1, F2, kappa, MCC, FMI, CSI, specificity, G-mean, ROC-AUC, "
  "PR-AUC, top-2, log-loss, Brier and ECE",
  at("Table 4.4")),
 ("15. Extend the curves", YES,
  "Four kinds of curve added: reliability, ROC, precision\u2013recall and lift, plus per-epoch loss curves",
  at("Figure 4.11", "Figure 4.12", "Figure 4.20")),
 ("16. Dialect-wise confusion matrix", YES,
  "V5's two matrices kept and regenerated at 600 dpi (classifier, and T5 output dialect)",
  at("Figure 4.2", "Figure 4.5")),
 ("17. Score-wise comparison of all base models (BanglaBERT)", YES,
  "8 encoders under one protocol: BanglaBERT-Agri, BanglaBERT, BanglishBERT, Bangla-BERT-Base, mBERT, XLM-R, MuRIL, "
  "DistilmBERT. MuRIL came out strongest (87.51%)",
  "\u00a74.5.10 (p.68); " + at("Table 4.7", "Figure 4.15")),
 ("19. Image classification \u2014 two or three comparison", YES,
  "Three backbones compared under an identical recipe",
  at("Table 4.11", "Figure 4.19")),
 ("20. Explainability for disease", YES,
  "Grad-CAM and Grad-CAM++ on ResNet-50 and EfficientNet-B0, local and global",
  at("Figure 4.21", "Figure 4.22", "Table 4.12")),
 ("21. Connect results to agricultural research (cited)", YES,
  "Comparison table against published agricultural and dialect work",
  at("Table 4.15")),
 ("22. Significance", YES,
  "Every comparison carries a confidence interval and a significance test",
  "\u00a74.5.16 (p.76); " + at("Table 4.13")),
 ("23. Future work and limitations \u2014 list down, not many", YES,
  "Four limitations and four future-work items, all as short bullets",
  "\u00a76.3\u20136.4 (p.86\u201387)"),
]

EXTRA = [
 ("Template placeholder text left in V5", "Removed \u2018Write Here\u2019 and \u2018Write Data:\u2019", "\u00a73.5, \u00a75.6"),
 ("Implementation section appeared twice", "Removed the duplicate (it also carried a \u2018Develop\u2019 typo)", "\u00a73.6"),
 ("Key Contributions was a word-for-word copy of 6.1", "Rewritten as six distinct contributions", "\u00a76.2 (p.86)"),
 ("Stale numbers", "\u20187\u00d77 confusion matrix\u2019 \u2192 8\u00d78; \u2018424 samples\u2019 \u2192 2,520 test pairs", "\u00a74.4, Table 3.3"),
 ("Figure 3.6 was listed and cited but the image was missing", "Image inserted at 600 dpi", f"Figure 3.6 (p.{PAGES.get('Figure 3.6','?')})"),
 ("Front matter", "List of Figures, List of Tables and Table of Contents updated with real page numbers", "p.viii\u2013xi"),
]

doc = Document()
_z = doc.settings.element.find(qn("w:zoom"))
if _z is not None and _z.get(qn("w:percent")) is None:
    _z.set(qn("w:percent"), "100")
s = doc.sections[0]
s.page_width, s.page_height = Cm(29.7), Cm(21.0)      # landscape A4
s.left_margin = s.right_margin = s.top_margin = s.bottom_margin = Cm(1.5)
doc.styles["Normal"].font.name = "Calibri"
doc.styles["Normal"].font.size = Pt(10)


def shade(cell, fill):
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    cell._tc.get_or_add_tcPr().append(sh)


def title(t, size, color=NAVY, after=4, italic=False, center=True):
    p = doc.add_paragraph()
    if center:
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(t); r.bold = not italic; r.italic = italic
    r.font.size = Pt(size); r.font.color.rgb = color
    return r


def build(header, rows, widths, tick=True):
    t = doc.add_table(rows=1, cols=len(header)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.width = Cm(widths[i]); shade(c, HEAD)
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(10)
        r.font.color.rgb = RGBColor(255, 255, 255)
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            c = cells[i]; c.width = Cm(widths[i])
            if k % 2:
                shade(c, "F2F2F2")
            par = c.paragraphs[0]; par.paragraph_format.space_after = Pt(0)
            if tick and i == 1:
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = par.add_run(val); r.font.name = "Segoe UI Symbol"; r.font.size = Pt(14)
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "Segoe UI Symbol")
                r.font.color.rgb = GREEN if val == YES else AMBER
            else:
                r = par.add_run(str(val)); r.font.size = Pt(9)
                if i == 0:
                    r.bold = True
    return t


title("Review \u2192 What Was Done \u2192 Where It Is in the Thesis", 16)
title(f"Thesis file: G24_Thesis_Report V6.docx  ({TOTAL} pages)   \u00b7   {YES} done    {NO} not done",
      10.5, GREY, after=10, italic=True)
build(["Review point (as given)", "", "What was done", "Where it is in G24_Thesis_Report V6.docx"],
      [[a, b, c, d] for a, b, c, d in R], [6.6, 1.0, 10.2, 8.5])

doc.add_paragraph()
title("Additional problems found in V5 and fixed", 12, after=6)
build(["Problem in V5", "What was done", "Where"],
      [[a, b, c] for a, b, c in EXTRA], [8.0, 11.0, 7.3], tick=False)

doc.add_paragraph()
title("Still needs you", 12, AMBER, after=6)
for txt in [
    "\u2022  Fractal / anti-fractal test \u2014 tell me which test you mean and I will run it.",
    "\u2022  Five figures still below 600 dpi (Fig 3.1, 3.2, 3.5, 4.1, 4.7) \u2014 re-export from your originals.",
    "\u2022  The KBS manuscript still has placeholder author e-mail, ORCID and repository URL.",
]:
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(2)
    p.add_run(txt).font.size = Pt(10)

doc.save(str(DST))
print("saved", DST)
