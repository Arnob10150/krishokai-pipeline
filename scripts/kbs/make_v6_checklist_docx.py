"""
Tick-box report of the V5 -> V6 thesis integration.
Reads the integration log and the measured page numbers so every 'where'
entry points at a real page of G24_Thesis_Report V6.docx.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "kbs"
V5 = Path(r"F:/Thesis work/v5/G24_Thesis_Report V5.docx")
BAK = Path(r"F:/Thesis work/v5/G24_Thesis_Report V5_BACKUP_original.docx")
V6 = Path(r"F:/Thesis work/v5/G24_Thesis_Report V6.docx")
PDF6 = V6.with_suffix(".pdf")
DST = Path(r"F:/Thesis work/v5/V6_Integration_Checklist.docx")

LOG = json.loads((OUT / "thesis_v6_log.json").read_text(encoding="utf-8"))
PG = json.loads((OUT / "thesis_v6_pages.json").read_text(encoding="utf-8"))
PAGES, TOTAL = PG["pages"], PG["total_pages"]
NAVY, GREEN, AMBER, GREY, HEAD = RGBColor(0x1F, 0x38, 0x64), RGBColor(0x1B, 0x7A, 0x1B), RGBColor(0xB3, 0x6B, 0x00), \
    RGBColor(0x59, 0x59, 0x59), "1F3864"
YES, NO = "\u2611", "\u2610"


def p_(lab):
    return f"p.{PAGES[lab]}" if lab in PAGES else ""


def where(*labels, sec=""):
    parts = [sec] if sec else []
    for lab in labels:
        parts.append(f"{lab} ({p_(lab)})" if p_(lab) else lab)
    return "; ".join(parts)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


doc = Document()
_zoom = doc.settings.element.find(qn("w:zoom"))      # python-docx's default template omits this required attribute
if _zoom is not None and _zoom.get(qn("w:percent")) is None:
    _zoom.set(qn("w:percent"), "100")
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
for side in ("left_margin", "right_margin"):
    setattr(sec, side, Cm(1.8))
sec.top_margin = sec.bottom_margin = Cm(1.8)
st = doc.styles["Normal"]
st.font.name, st.font.size = "Calibri", Pt(10)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def heading(text, size=13):
    p = doc.add_paragraph()
    p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(12), Pt(4)
    r = p.add_run(text); r.bold = True; r.font.size = Pt(size); r.font.color.rgb = NAVY
    return p


def note(text, italic=True):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text); r.italic = italic; r.font.size = Pt(9.5); r.font.color.rgb = GREY


def table(header, rows, widths_cm, tick_col=0):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]; c.width = Cm(widths_cm[i]); shade(c, HEAD)
        r = c.paragraphs[0].add_run(h); r.bold = True; r.font.size = Pt(9.5); r.font.color.rgb = RGBColor(255, 255, 255)
    trPr = t.rows[0]._tr.get_or_add_trPr(); trPr.append(OxmlElement("w:tblHeader"))
    for k, row in enumerate(rows):
        cells = t.add_row().cells
        for i, val in enumerate(row):
            c = cells[i]; c.width = Cm(widths_cm[i])
            if k % 2:
                shade(c, "F2F2F2")
            par = c.paragraphs[0]; par.paragraph_format.space_after = Pt(0)
            if i == tick_col:
                par.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = par.add_run(val); r.font.name = "Segoe UI Symbol"; r.font.size = Pt(13)
                r._element.rPr.rFonts.set(qn("w:eastAsia"), "Segoe UI Symbol")
                r.font.color.rgb = GREEN if val == YES else AMBER
            else:
                r = par.add_run(str(val)); r.font.size = Pt(9)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return t


# ═══════════════════ title ═══════════════════
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("KrishokAI Thesis: V5 \u2192 V6 Integration Checklist"); r.bold = True; r.font.size = Pt(17); r.font.color.rgb = NAVY
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run(f"What was integrated into the thesis, where it is, and what still needs you.  {YES} = done   {NO} = not done / needs you")
r.italic = True; r.font.size = Pt(10); r.font.color.rgb = GREY
r.font.name = "Segoe UI Symbol"

# ═══════════════════ 1. files ═══════════════════
heading("1. Files")
bak_ok = BAK.exists() and sha(BAK) == sha(V5)
table(["", "Item", "Path / detail"], [
    [YES if bak_ok else NO, "Backup of the original made first, verified byte-identical (SHA-256)",
     f"{BAK}  ({sha(BAK)[:16]}\u2026)"],
    [YES, "Original V5 left untouched", str(V5)],
    [YES, "Integrated thesis written as a new version", f"{V6}  ({V6.stat().st_size/1e6:.1f} MB, {TOTAL} pages)"],
    [YES, "PDF of V6 exported for review", str(PDF6)],
    [YES, "Integration is reproducible from V5 with one script", "scripts/kbs/integrate_thesis_v6.py, then thesis_v6_word_pass.py pages | fill | pdf"],
], [1.0, 6.4, 10.0])

# ═══════════════════ 2. review points ═══════════════════
heading("2. Review points, as now reflected in the thesis")
R = [
    (YES, "Optuna", "Bayesian optimisation (TPE, 20 trials, median pruner, fANOVA importance)", where("Table 4.5", "Figure 4.13", sec="\u00a73.8, \u00a74.5.8")),
    (YES, "Bio-inspired optimiser", "Particle swarm optimisation on the same budget, with its update equation (18)", where("Table 4.5", "Figure 4.13", sec="\u00a73.8, \u00a74.5.8")),
    (YES, "Ablation study (model to model)", "Head ablation (7 variants) and base-model study (8 encoders)", where("Table 4.8", "Figure 4.16", "Table 4.7", sec="\u00a74.5.10-11")),
    (YES, "Optimizer to optimizer", "AdamW, Adam, RAdam, NAdam, SGD-Nesterov, RMSprop, Adagrad, Lion", where("Table 4.6", "Figure 4.14", sec="\u00a74.5.9")),
    (YES, "Architectural spec at the end of methodology", "New last methodology section 3.9: all-model spec, final hyper-parameters, organised overview", where("Figure 3.9", "Table 3.9", "Table 3.10", sec="\u00a73.9")),
    (YES, "Hyper-parameter table", "Search space and final settings of every model", where("Table 3.8", "Table 3.10")),
    (YES, "T5 50 epochs + early stop", "18-epoch model trained up to 50 further epochs, early-stopped at 7; no significant change (converged)", where("Table 4.9", "Figure 4.17", sec="\u00a74.5.12")),
    (YES, "Metric extension (CSI, FMI, F2, Cohen's \u03ba)", "Equations (12)-(17) for \u03ba, MCC, F\u03b2, CSI, FMI, ECE; used in every results table", where("Table 4.4", sec="\u00a73.5")),
    (YES, "Knowledge-Based Systems manuscript", "Separate Elsevier CAS paper (not part of the thesis file)", "release/kbs_manuscript/main.pdf"),
    (YES, "More parameters in the evaluation table", "19 metrics \u00d7 3 models", where("Table 4.4")),
    (YES, "Lift, calibration, training and loss curves", "Reliability, ROC, PR, lift; training/validation loss for classifier, T5 and vision", where("Figure 4.11", "Figure 4.12", "Figure 4.17", "Figure 4.20")),
    (YES, "A table with all the models", "16 models with family, depth, parameters, precision, role", where("Table 3.9")),
    (YES, "RAG k = 5 justified with other k, cited", "k \u2208 {1,2,3,5,7,10,15} \u00d7 4 strategies; k = 5 is the exact peak; refs [73]-[76]", where("Table 4.10", "Figure 4.18", sec="\u00a74.5.13")),
    (YES, "Image: two more models", "EfficientNet-B0 and MobileNetV3-Large (97.33%) vs ResNet-50 (96.14%)", where("Table 4.11", "Figure 4.19", sec="\u00a74.5.14")),
    (YES, "Explainability: Grad-CAM, CAM++, local and global, 2 models", "ResNet-50 + EfficientNet-B0; corn-rust disagreement finding", where("Figure 4.21", "Figure 4.22", "Table 4.12", sec="\u00a74.5.15")),
    (YES, "Results compared with agricultural research (cited)", "Positioned against 8 published results", where("Table 4.15", sec="\u00a74.5.18")),
    (YES, "Significance / statistical validation", "Bootstrap CIs and McNemar in every table; Friedman + Nemenyi; Wilcoxon; paired-bootstrap BLEU", where("Table 4.13", "Figure 4.23", sec="\u00a73.5, \u00a74.5.16")),
    (NO, "\u201cFractal / anti-fractal test\u201d", "Not a standard test name; interpreted as the non-parametric battery above. Please confirm what was meant.", "needs you"),
    (YES, "Limitations: fewer", "Four one-line bullets", "\u00a76.3"),
    (YES, "Multi-country, higher volume", "Future work bullets", "\u00a76.4"),
    (YES, "Dataset validation", "Already in V5 \u00a73.4 (dedup, label-ambiguity removal, licences); stale \u20187\u00d77\u2019 fixed", where("Table 3.1", "Table 3.3")),
    (YES, "Related work section by section, specific", "New \u00a72.2.6 with specific reported numbers", "\u00a72.2.6"),
    (YES, "Cited papers: indexing", "48 new refs, indexed venues; arXiv only where no indexed version exists (MuRIL, DistilBERT, GraphRAG, CRAG, Vashantor paper)", "References [39]-[86]"),
    (YES, "Diagram organised, 600-dpi images", "New organised overview (Fig 3.9); 13 existing figures regenerated at 600 dpi; missing Fig 3.6 restored. See section 4 for the 5 images left as they were.", where("Figure 3.9", "Figure 3.6")),
    (YES, "Pre-processing mentioned", "Already in V5 \u00a73.4; summarised in Fig 3.9", "\u00a73.4"),
    (YES, "Keep everything in a repository", "Already in V5 Appendix A.2; all new experiment code in scripts/kbs/", "Appendix A.2"),
    (YES, "Say what you did, avoid programming detail", "All new text is method-level; no code listings", "throughout"),
    (YES, "Improve the result (optimisation)", "8-model ensemble 89.67%; 97.00% at 80% coverage; 4% hard floor traced to annotation noise", where("Table 4.14", "Figure 4.24", sec="\u00a74.5.17")),
    (YES, "Dialect-wise confusion matrix", "V5 figures kept, now 600 dpi", where("Figure 4.2", "Figure 4.5")),
    (YES, "Score-wise comparison of all base models", "8 encoders incl. BanglaBERT, MuRIL, XLM-R, mBERT", where("Table 4.7")),
]
table(["", "#", "Review point", "What happened in V6", "Where in V6"],
      [[t, str(i + 1), a, b, c] for i, (t, a, b, c) in enumerate(R)], [1.0, 0.8, 4.0, 6.7, 4.9])

# ═══════════════════ 3. every integration action ═══════════════════
heading("3. Every change made to the thesis")
note(f"Taken directly from the integration log ({len(LOG['actions'])} actions). "
     f"Totals: {len(LOG['figures'])} new figures, {len(LOG['tables'])} new tables, {LOG['equations_added']} new equations, "
     f"48 new references, 10 new abbreviations.")
table(["", "Section", "Change", "Detail"],
      [[YES, a["section"], a["action"], a["detail"]] for a in LOG["actions"]], [1.0, 3.3, 7.2, 5.9])

# ═══════════════════ 4. not done / needs you ═══════════════════
heading("4. Not done, or needs you")
table(["", "Item", "Why / what's needed"], [
    [NO, "\u201cFractal / anti-fractal test\u201d (review point 18)", "No standard test by that name; substituted McNemar, Wilcoxon, Friedman + Nemenyi and bootstrap. Please tell me the intended test."],
    [NO, "5 V5 images still below 600 dpi", "Fig 3.1 (your draw.io methodology), Fig 3.2 (custom pie), Fig 3.5 (custom BanglaBERT diagram), Fig 4.1 (web-UI screenshot), Fig 4.7 (LLM speed chart): no generator script reproduces these exact images, so regenerating would change your content. Re-export them at 600 dpi from their sources."],
    [NO, "Deployed system not switched to MuRIL / EfficientNet-B0", "The thesis recommends it (\u00a74.5.10, \u00a74.5.14, \u00a76.4); the running KrishokAI app is unchanged."],
    [NO, "KBS paper author placeholders", "Corresponding-author e-mail, ORCID and public repository URL in main.tex (paper only, not the thesis)."],
], [1.0, 5.2, 11.2])

# ═══════════════════ 5. verification ═══════════════════
heading("5. Verification performed")
table(["", "Check", "Result"], [
    [YES, "Office Open XML schema validation of V6", "passed (V5 1,438 paragraphs \u2192 V6 2,612)"],
    [YES, "Every reference cited, every citation resolvable", "86 references, 0 uncited, 0 dangling"],
    [YES, "List of Figures / Tables page numbers", f"{len(PAGES)} of {len(PAGES)} measured by Word and filled; printed footer = physical page"],
    [YES, "Table of Contents refreshed", f"{PG['toc_before']} \u2192 {PG['toc_after']} entries (+2 new sections, \u22121 duplicate removed)"],
    [YES, "Replaced figures show the same data as V5", "pixel comparison at V5 size + visual check of both confusion matrices"],
    [YES, "Visual page review of the rendered PDF", "equations, tables, figures, front-matter lists, TOC, Chapter 6"],
    [YES, "Every new number comes from the result files", "no hand-typed results; generated from outputs/kbs/*.json"],
], [1.0, 6.4, 10.0])

# ═══════════════════ 6. corrections to my earlier reports ═══════════════════
heading("6. Corrections to earlier reports")
table(["", "What I said before", "What is actually true"], [
    [YES, "Checklist: optimizer study included \u201cAdam \u00d72\u201d (with and without decay)", "Only Adam with coupled L2 was run (8 optimizers total). The thesis reports exactly the 8 that exist."],
    [YES, "Checklist: \u201call figures 600 dpi\u201d", "True for the KBS paper only. V5 thesis figures were 124-444 dpi; 13 are now 600 dpi, 5 remain (section 4)."],
    [YES, "KBS paper: \u201c18-epoch vs 50-epoch schedule\u201d", "The 50-epoch run continued from the 18-epoch model. Wording corrected in both the paper and the thesis."],
], [1.0, 7.2, 9.2])

doc.save(str(DST))
print("saved", DST)
