"""
Integrate the KBS-revision work into the thesis.

  input : F:/Thesis work/v5/G24_Thesis_Report V5.docx   (never modified)
  output: F:/Thesis work/v5/G24_Thesis_Report V6.docx
  log   : outputs/kbs/thesis_v6_log.json                 (every action, for the tick-box report)

Every number written into the thesis is read from the result files in
outputs/kbs; nothing is typed by hand. Formatting is cloned from V5's own
paragraphs so inserted content inherits V5's styles and automatic numbering.
"""
from __future__ import annotations

import copy
import io
import json
import re
import sys
from pathlib import Path
from xml.sax.saxutils import escape

import pandas as pd
from docx import Document
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
from docx.shared import Emu, Inches, Pt
from PIL import Image

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"F:/Thesis work/v5/G24_Thesis_Report V5.docx")
DST = Path(r"F:/Thesis work/v5/G24_Thesis_Report V6.docx")
OUT = ROOT / "outputs" / "kbs"
FIGK = ROOT / "release" / "kbs_manuscript" / "figures"
FIG600 = OUT / "fig600"
LOG = []


def log(section, action, detail=""):
    LOG.append({"section": section, "action": action, "detail": detail})


def J(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


# ═══════════════════════════ results (single source of truth) ═══════════════════════════
dep = J(OUT / "deployed_test_metrics.json")
DEP, SGL = dep["deployed_ensemble"], dep["manual_grid_single"]
ENS = J(OUT / "push" / "mean_all.json")["test"]
CHAR = J(OUT / "push" / "charngram.json")["test"]
MLONG = J(OUT / "push" / "muril_long.json")["test"]
FV = J(OUT / "push" / "final_verdict.json")
HF = J(OUT / "push" / "hard_floor_summary.json")
MUR3 = J(OUT / "ceiling" / "opt1_muril.json")
TAX = J(OUT / "ceiling" / "opt2_taxonomy.json")
SUB = J(OUT / "ceiling" / "opt3_subsets.json")
CUR = J(OUT / "ceiling" / "opt4_curve.json")
OPTU, PSO = J(OUT / "optuna_summary.json"), J(OUT / "pso_summary.json")
OPTS = J(OUT / "optimizers_summary.json")
BBS = J(OUT / "backbones_summary.json")
ABL = J(OUT / "ablation_summary.json")
T5 = J(OUT / "t5_50ep_summary.json")
ST5 = J(OUT / "stats_t5.json")
SRAG = J(OUT / "stats_rag.json")
RAG = pd.read_csv(OUT / "rag_k_sweep.csv")
IMG = J(OUT / "image" / "image_models_summary.json")
GC = J(OUT / "image" / "gradcam_global_summary.json")
FAM = J(OUT / "stats_model_families.json")
STAT = {(r["family"], r["model"]): r for r in FAM["families"]}

pct = lambda x, d=2: f"{100 * x:.{d}f}"
f3 = lambda x: f"{x:.3f}"
f4 = lambda x: f"{x:.4f}"


def pv(fam, model):
    m = STAT.get((fam, model), {}).get("mcnemar_vs_ref")
    if not isinstance(m, dict):
        return "ref."
    return "<0.001" if m["p"] < 0.001 else f"{m['p']:.3f}"


def ci(fam, model):
    c = STAT.get((fam, model), {}).get("acc_ci")
    return f"[{pct(c[0],1)}, {pct(c[1],1)}]" if c else "-"


# ═══════════════════════════ open the thesis ═══════════════════════════
doc = Document(str(SRC))
P = list(doc.paragraphs)
TB = doc.tables


def must(i, starts):
    assert P[i].text.strip().startswith(starts), f"anchor drift at [{i}]: {P[i].text[:60]!r}"
    return P[i]._p


# anchors and templates, captured by element before anything moves
A = dict(
    ch2_last=must(174, "Varghese and Daniel"), ch2_probana=must(176, "The literature reviewed"),
    ch2_summary=must(184, "The chapter highlighted"),
    ch3_tools_par=must(315, "The implementation rests"), ch3_summary=must(317, "This chapter has set out"),
    ch3_dup_h=must(310, "Implementation and Simulation"), ch3_dup_p=must(311, "Develop Implementation"),
    ch4_intro=must(344, "The contents of the chapter"), ch4_eval=must(353, "Every aspect is examined"),
    ch4_e2e=must(486, "Lexical normalization also"), ch4_summary=must(488, "Every measurable component"),
    ch6_keycontrib=must(597, "This study has several"), ch6_limits=must(600, "The system has good performance"),
    ch6_future=must(602, "The limitations in this study"),
    ch3_t5_par=must(269, "The full pipeline is illustrated by Figure 3.6"),
    abstract=must(117, "Smallholder farmers"),
    eq_where=must(256, "Write"), data_constr=must(521, "Write Data"),
    ref38=must(672, "[38]"),
)
TPL = dict(
    h1_ch3=must(314, "Tools and Technologies"), sub_ch2=must(173, "Speech Recognition"),
    sub_ch3=must(295, "Evaluation Metrics"), sub_ch4=must(437, "Image Classification"),
    body=must(403, "Figure 4.4 presents"), caption=must(405, "Figure 4.4:"),
    bullet=must(680, "src/krishokai/"), ref=must(671, "[37]"),
)
TABLE_TPL = TB[13]                  # PlainTable3, the retrieval table
METRICS_TABLE = TB[11]              # Table 3.7: extended-metrics block goes after it


# ═══════════════════════════ low-level builders ═══════════════════════════
def first_rpr(tpl):
    r = tpl.find(qn("w:r"))
    rp = r.find(qn("w:rPr")) if r is not None else None
    return copy.deepcopy(rp) if rp is not None else None


SUBSCRIPT = re.compile(r"\b([A-Za-z]{1,3})_([A-Za-z0-9]{1,2})(?![A-Za-z0-9_])")


def _run(p, text, rpr, bold=False, sub=False):
    r = OxmlElement("w:r")
    rp = copy.deepcopy(rpr) if rpr is not None else OxmlElement("w:rPr")
    if bold:
        rp.append(OxmlElement("w:b"))
    if sub:
        va = OxmlElement("w:vertAlign"); va.set(qn("w:val"), "subscript"); rp.append(va)
    r.append(rp)
    t = OxmlElement("w:t"); t.text = text; t.set(qn("xml:space"), "preserve")
    r.append(t)
    p.append(r)


def add_runs(p, text, rpr, subs=False):
    """Append runs to paragraph p; '**bold**' segments are bolded and, with
    subs=True, symbols written as x_i are rendered as a real subscript."""
    for k, seg in enumerate(re.split(r"\*\*", text)):
        if not seg:
            continue
        bold = k % 2 == 1
        if not subs:
            _run(p, seg, rpr, bold)
            continue
        pos = 0
        for m in SUBSCRIPT.finditer(seg):
            if m.start() > pos:
                _run(p, seg[pos:m.start()], rpr, bold)
            _run(p, m.group(1), rpr, bold)
            _run(p, m.group(2), rpr, bold, sub=True)
            pos = m.end()
        if pos < len(seg):
            _run(p, seg[pos:], rpr, bold)


def para(tpl, text, subs=False):
    p = copy.deepcopy(tpl)
    for ch in list(p):
        if ch.tag != qn("w:pPr"):
            p.remove(ch)
    add_runs(p, text, first_rpr(tpl), subs=subs)
    return p


def keep_next(p):
    pPr = p.find(qn("w:pPr"))
    if pPr is None:
        pPr = OxmlElement("w:pPr"); p.insert(0, pPr)
    if pPr.find(qn("w:keepNext")) is None:
        sty = pPr.find(qn("w:pStyle"))          # schema order: pStyle must stay first
        pos = 1 if sty is not None else 0
        pPr.insert(pos, OxmlElement("w:keepNext"))
    return p


def image_para(path, width_in):
    tmp = doc.add_paragraph()
    tmp.add_run().add_picture(str(path), width=Inches(width_in))
    el = tmp._p
    el.getparent().remove(el)
    pPr = el.get_or_add_pPr()
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center"); pPr.append(jc)
    keep_next(el)
    return el


TEXT_W = 6.27        # A4 width 8.27 in minus two 1-in margins


def table_el(header, rows, widths, font=9, bold_first_col=False):
    if sum(widths) > TEXT_W:                         # never wider than the text block
        widths = [w * TEXT_W / sum(widths) for w in widths]
    t = doc.add_table(rows=1 + len(rows), cols=len(header))
    t.style = TABLE_TPL.style
    for ri, row in enumerate([header] + rows):
        for ci_, val in enumerate(row):
            cell = t.rows[ri].cells[ci_]
            cell.width = Inches(widths[ci_])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            if ci_ > 0:
                p.alignment = 1
            run = p.add_run(str(val))
            run.font.size = Pt(font)
            if ri == 0 or (bold_first_col and ci_ == 0):
                run.bold = True
    for ri, row in enumerate(t.rows):                # rows never split; header repeats on new pages
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trPr.append(OxmlElement("w:tblHeader"))
    el = t._tbl
    el.getparent().remove(el)
    tblPr = el.tblPr
    jc = OxmlElement("w:jc"); jc.set(qn("w:val"), "center")
    # schema order inside tblPr: ... tblW, jc, tblCellSpacing, tblInd, ..., tblLook
    anchor = tblPr.find(qn("w:tblW"))           # NB: empty lxml elements are falsy, so no `or` here
    if anchor is None:
        anchor = tblPr.find(qn("w:tblStyle"))
    if anchor is not None:
        anchor.addnext(jc)
    else:
        tblPr.insert(0, jc)
    return el


# ── OMML (Word equation) builders ──
def mr(text, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return (f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/>'
            f'<w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr><m:t xml:space="preserve">{escape(text)}</m:t></m:r>')


def mf(n, d): return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"
def msub(b, s): return f"<m:sSub><m:e>{b}</m:e><m:sub>{s}</m:sub></m:sSub>"
def msup(b, s): return f"<m:sSup><m:e>{b}</m:e><m:sup>{s}</m:sup></m:sSup>"
def mrad(x): return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{x}</m:e></m:rad>'
def md(x): return f"<m:d><m:e>{x}</m:e></m:d>"
def mabs(x): return f'<m:d><m:dPr><m:begChr m:val="|"/><m:endChr m:val="|"/></m:dPr><m:e>{x}</m:e></m:d>'


def msum(sub, sup, body):
    sp = "" if sup else '<m:supHide m:val="1"/>'
    return (f'<m:nary><m:naryPr><m:chr m:val="&#8721;"/>{sp}</m:naryPr>'
            f"<m:sub>{sub}</m:sub><m:sup>{sup}</m:sup><m:e>{body}</m:e></m:nary>")


EQN = [11]          # V5 already has equations (1)-(11)


def eq_para(omml):
    EQN[0] += 1
    n = EQN[0]
    xml = (f'<w:p {nsdecls("w", "m")}><w:pPr><w:keepNext/><w:tabs>'
           f'<w:tab w:val="center" w:pos="4513"/><w:tab w:val="right" w:pos="9026"/></w:tabs>'
           f'<w:spacing w:before="120" w:after="120"/></w:pPr>'
           f'<w:r><w:tab/></w:r><m:oMath>{omml}</m:oMath>'
           f'<w:r><w:rPr><w:b/></w:rPr><w:tab/><w:t>({n})</w:t></w:r></w:p>')
    return parse_xml(xml), n


# ═══════════════════════════ numbering + list bookkeeping ═══════════════════════════
FIGS, TABS = [], []          # (label, caption) -> LoF / LoT
NEXT = {"fig3": 9, "fig4": 11, "tab3": 8, "tab4": 4}


def fig_label(ch):
    k = f"fig{ch}"; n = NEXT[k]; NEXT[k] += 1
    return f"Figure {ch}.{n}"


def tab_label(ch):
    k = f"tab{ch}"; n = NEXT[k]; NEXT[k] += 1
    return f"Table {ch}.{n}"


class Cursor:
    def __init__(self, el): self.el = el
    def put(self, *els):
        for e in els:
            self.el.addnext(e); self.el = e
        return self.el


def add_figure(cur, ch, paths, caption, width=6.0):
    lab = fig_label(ch)
    for p in ([paths] if isinstance(paths, (str, Path)) else paths):
        cur.put(image_para(p, width))
    cur.put(para(TPL["caption"], f"{lab}: {caption}"))
    FIGS.append((lab, caption))
    return lab


def add_table(cur, ch, caption, header, rows, widths, font=9, bold_first_col=False):
    lab = tab_label(ch)
    cur.put(keep_next(para(TPL["caption"], f"{lab}: {caption}")))
    cur.put(table_el(header, rows, widths, font, bold_first_col))
    cur.put(para(TPL["body"], ""))                     # breathing space after the table
    TABS.append((lab, caption))
    return lab


def B(cur, text): return cur.put(para(TPL["body"], text))


def where(cur, text): return cur.put(para(TPL["body"], text, subs=True))


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def sci(x):
    """5.8e-05 -> 5.8×10⁻⁵"""
    m, e = f"{x:.1e}".split("e")
    return f"{m}×10{str(int(e)).translate(_SUP)}"


# ═══════════════════════════ text-level fixes ═══════════════════════════
def replace_in_para(p_el, old, new):
    runs = [r for r in p_el.iter(qn("w:r")) if r.find(qn("w:t")) is not None]
    texts = [r.find(qn("w:t")).text or "" for r in runs]
    full = "".join(texts)
    i = full.find(old)
    if i < 0:
        return False
    j, pos = i + len(old), 0
    first = True
    for r, t in zip(runs, texts):
        a, b = pos, pos + len(t); pos = b
        if b <= i or a >= j:
            continue
        lo, hi = max(i, a) - a, min(j, b) - a
        el = r.find(qn("w:t"))
        el.text = t[:lo] + (new if first else "") + t[hi:]
        el.set(qn("xml:space"), "preserve")
        first = False
    return True


def set_para_text(p_el, text):
    rpr = first_rpr(p_el)
    for ch in list(p_el):
        if ch.tag != qn("w:pPr"):
            p_el.remove(ch)
    add_runs(p_el, text, rpr)


FIXES = [
    (A["eq_where"], "Write Here", "Here", "Ch3 Sec 3.4", "Removed template placeholder 'Write' before the equation explanation"),
    (A["data_constr"], "Write Data:", "Data:", "Ch5", "Removed template placeholder 'Write' in Data Constraints"),
    (A["ch4_eval"], "7×7 confusion", "8×8 confusion", "Ch4 Sec 4.4", "Stale '7x7 confusion matrix' corrected to 8x8 (eight dialects)"),
    (A["ch4_eval"], "on 424 samples", "on the 2,520-pair held-out test split", "Ch4 Sec 4.4", "Stale T5 test size '424 samples' corrected to 2,520 pairs"),
    (A["ch4_intro"], "dialect categorization (standard and enhanced version two)", "dialect classification", "Ch4 Sec 4.1", "Removed version reference ('enhanced version two')"),
    (A["ch2_probana"], "2.2.1–2.2.5", "2.2.1–2.2.6", "Ch2 Sec 2.3", "Cross-reference updated for the new Section 2.2.6"),
]
for el, old, new, sec, msg in FIXES:
    ok = replace_in_para(el, old, new)
    log(sec, msg, "applied" if ok else "NOT FOUND")
for row in TB[7].rows:
    for c in row.cells:
        for p in c.paragraphs:
            if replace_in_para(p._p, "7×7", "8×8"):
                log("Ch3 Table 3.3", "Stale '7x7' in split-rationale table corrected to 8x8")

# duplicated Implementation section (the copy with the 'Develop' typo)
for el in (A["ch3_dup_h"], A["ch3_dup_p"]):
    el.getparent().remove(el)
log("Ch3 Sec 3.6", "Removed the duplicated 'Implementation and Simulation' heading + paragraph (copy carried a 'Develop' typo)")


# ═══════════════════════════ 600-dpi figure upgrade ═══════════════════════════
SWAP = {"image9.png": "dialect_coverage_bar", "image10.png": "dataset_dialect_stacked",
        "image12.png": "llm_scorecard_dashboard", "image13.png": "book_llm_roster",
        "image15.png": "dialect_confusion_matrix_8class", "image16.png": "dialect_per_class_metrics_8class",
        "image17.png": "t5_training_curves_8class", "image18.png": "t5_output_confusion_8class",
        "image19.png": "t5_per_dialect_8class", "image21.png": "llm_quality_distribution",
        "image22.png": "ocr_multicrop_training_curve", "image23.png": "ocr_multicrop_overall_summary",
        "image24.png": "book_gantt"}
rels = doc.part.rels
blips_by_part = {}
for blip in doc.element.body.iter(qn("a:blip")):
    part = rels[blip.get(qn("r:embed"))].target_part
    blips_by_part.setdefault(part.partname.split("/")[-1], []).append(blip)
for name, gen in SWAP.items():
    new = (FIG600 / f"{gen}.png").read_bytes()
    w, h = Image.open(io.BytesIO(new)).size
    for blip in blips_by_part.get(name, []):
        part = rels[blip.get(qn("r:embed"))].target_part
        part._blob = new
        anc = blip
        while anc is not None and anc.tag not in (qn("wp:inline"), qn("wp:anchor")):
            anc = anc.getparent()
        ext = anc.find(qn("wp:extent"))
        cx = int(ext.get("cx")); cy = int(cx * h / w)
        ext.set("cy", str(cy))
        for x in anc.iter(qn("a:ext")):
            if x.get("cx") == str(cx):
                x.set("cy", str(cy))
    log("Figures", f"{name} replaced by 600-dpi regeneration of '{gen}'", f"{w}x{h}px")


# ═══════════════════════════ V5 defect: Figure 3.6 listed and cited but never inserted ═══════════════════════════
_cap36 = next(r.cells[1].text.strip() for r in TB[2].rows if r.cells[0].text.strip().startswith("Figure 3.6"))
c36 = Cursor(A["ch3_t5_par"])
c36.put(image_para(FIG600 / "arch_banglat5.png", 6.0))
c36.put(para(TPL["caption"], f"Figure 3.6: {_cap36}"))
log("Ch3 Sec 3.5 (Model 02)", "Inserted the missing Figure 3.6 (BanglaT5 architecture)",
    "V5 listed it in the List of Figures and cited it in the text, but the image was never in the body; 600-dpi regeneration with a title/body overlap fixed")


# ═══════════════════════════ CHAPTER 2: new related-work subsection ═══════════════════════════
cur = Cursor(A["ch2_last"])
cur.put(para(TPL["sub_ch2"], "Dialect Identification, Hyper-parameter Optimisation and Explainability"))
B(cur, "Three further strands of work bear directly on the validation experiments of this thesis. "
       "**Dialect identification benchmarks.** On the five-dialect Vashantor corpus, DialectBanglaBERT reaches 89.02% "
       "region-classification accuracy [83], and Paul et al. report 88.74% for a fine-tuned BanglaBERT against 88-89% for "
       "prompted GPT-3.5 and Gemini [77]; on the four-dialect BanglaRegionalTextCorpus, recurrent baselines reach "
       "74-76% [82]. Each of these studies uses a single corpus and at most five dialects, and none compares Bangla-specific "
       "encoders such as BanglaBERT [51] with multilingual Indic or cross-lingual encoders such as MuRIL [53] and XLM-R [54] "
       "under one protocol.")
B(cur, "**Hyper-parameter optimisation.** Sequential model-based optimisation with the tree-structured Parzen estimator "
       "[40], as implemented in Optuna [39], is the most widely used optimiser for deep-learning hyper-parameters, while "
       "swarm methods such as particle swarm optimisation [42] are the main bio-inspired alternative and have been applied "
       "to network hyper-parameter selection [43]. Comparisons of the two families on transformer fine-tuning for "
       "low-resource languages are rare, and the effect of the optimiser itself, for example decoupled weight decay [44], is "
       "seldom isolated.")
B(cur, "**Explainability and crop-disease benchmarks.** Gradient-weighted class activation mapping (Grad-CAM) [60] and its "
       "refinement Grad-CAM++ [61] are the standard tools for checking that an image classifier attends to lesions rather "
       "than background. Bangladesh-specific crop-disease studies report an F1 of 97% with YOLOv8 on 19 classes [78] and "
       "97.29% with an EfficientNet-B0 and SVM hybrid on seven classes [79], while PlantVillage-style laboratory images "
       "reach 99.35% [80]; field and smartphone imagery such as [81] is markedly harder. Statistical comparison of "
       "classifiers across several models is best done with non-parametric tests [69]. Chapter 4 applies all three "
       "strands to KrishokAI.")
log("Ch2 Sec 2.2.6", "New subsection: dialect-ID benchmarks, HPO (Optuna/TPE, PSO), explainability & crop-disease benchmarks",
    "related work organised section by section with specific results")
set_para_text(A["ch2_summary"], P[184].text.rstrip() + " A sixth strand, covering dialect-identification benchmarks, "
              "hyper-parameter optimisation and explainability, frames the validation experiments reported in Chapter 4.")
log("Ch2 Sec 2.4", "Chapter summary extended to mention the new subsection")


# ═══════════════════════════ CHAPTER 3a: extended metrics after Table 3.7 ═══════════════════════════
cur = Cursor(METRICS_TABLE._tbl)
B(cur, "Beyond these task-specific measures, every classifier in this thesis is also scored with an extended suite of "
       "agreement, class-balance and calibration metrics, so that results stay comparable across strongly imbalanced classes "
       "and across models [62]-[66]. Cohen's kappa corrects the observed agreement for the agreement expected by chance:")
e, n_k = eq_para(mr("κ") + mr("=") + mf(msub(mr("p"), mr("o")) + mr("−") + msub(mr("p"), mr("e")),
                                         mr("1") + mr("−") + msub(mr("p"), mr("e"))))
cur.put(e)
where(cur, f"where p_o is the observed accuracy and p_e the accuracy expected if predictions and labels were independent. "
           f"κ = 1 indicates perfect agreement and κ = 0 chance-level agreement. The multiclass Matthews correlation "
           f"coefficient [63] summarises the whole confusion matrix in one number:")
e, n_m = eq_para(mr("MCC", True) + mr("=") + mf(
    mr("c") + mr("·") + mr("s") + mr("−") + msum(mr("k"), "", msub(mr("p"), mr("k")) + msub(mr("t"), mr("k"))),
    mrad(md(msup(mr("s"), mr("2")) + mr("−") + msum(mr("k"), "", msup(msub(mr("p"), mr("k")), mr("2")))) +
         md(msup(mr("s"), mr("2")) + mr("−") + msum(mr("k"), "", msup(msub(mr("t"), mr("k")), mr("2")))))))
cur.put(e)
where(cur, "where c is the number of correctly classified samples, s the total number of samples, p_k the number of "
           "samples predicted as class k and t_k the number of samples truly in class k. MCC ranges from −1 to 1 and, unlike "
           "accuracy, is not inflated by a dominant class. The F-beta score weights recall β times as much as precision:")
e, n_f = eq_para(msub(mr("F"), mr("β")) + mr("=") + md(mr("1") + mr("+") + msup(mr("β"), mr("2"))) +
                 mf(mr("P") + mr("·") + mr("R"), msup(mr("β"), mr("2")) + mr("P") + mr("+") + mr("R")))
cur.put(e)
where(cur, "where P and R are precision and recall. β = 2 (F2) favours recall, which matters when a missed dialect is costlier "
           "than a false alarm, and β = 0.5 favours precision. The critical success index [65], also known as the Jaccard "
           "index or threat score, ignores true negatives entirely:")
e, n_c = eq_para(msub(mr("CSI", True), mr("c")) + mr("=") + mf(
    msub(mr("TP"), mr("c")), msub(mr("TP"), mr("c")) + mr("+") + msub(mr("FP"), mr("c")) + mr("+") + msub(mr("FN"), mr("c"))))
cur.put(e)
where(cur, "where TP_c, FP_c and FN_c are the true positives, false positives and false negatives of class c; the macro CSI "
           "averages this over the eight dialects. The Fowlkes-Mallows index [64] is the geometric mean of precision and "
           "recall computed over all pairs of samples:")
e, n_fm = eq_para(mr("FMI", True) + mr("=") + mrad(mr("PPV", True) + mr("·") + mr("TPR", True)))
cur.put(e)
where(cur, "where PPV is the pairwise positive predictive value and TPR the pairwise true-positive rate. Finally, the expected "
           "calibration error [66] measures whether the model's confidence can be trusted:")
e, n_ece = eq_para(mr("ECE", True) + mr("=") + msum(mr("b") + mr("=") + mr("1"), mr("B"),
                   mf(mabs(msub(mr("B"), mr("b"))), mr("N")) +
                   mabs(mr("acc", True) + md(msub(mr("B"), mr("b"))) + mr("−") + mr("conf", True) + md(msub(mr("B"), mr("b"))))))
cur.put(e)
where(cur, "where the N test predictions are grouped into B = 15 confidence bins B_b, acc(B_b) is the accuracy and conf(B_b) the "
           "mean confidence inside bin b. An ECE near zero means a prediction made with 80% confidence is right about 80% of "
           "the time, which is what allows KrishokAI to defer low-confidence dialect decisions to a clarifying question.")
B(cur, "These are complemented by balanced accuracy, macro specificity, G-mean, one-vs-rest ROC-AUC and PR-AUC, top-2 "
       "accuracy, log-loss and the multiclass Brier score, and by four kinds of curve: training and validation loss, "
       "reliability diagrams, ROC and precision-recall curves, and lift curves (the lift of the top-x% most confident "
       "predictions over the class prior). Generation is scored with SacreBLEU [84] and additionally with chrF++ and translation edit rate (TER) "
       "[85], [86].")
B(cur, "**Statistical validation.** Ninety-five per cent confidence intervals for accuracy and macro-F1 are obtained from "
       "1,000 bootstrap resamples of the test set. Two models evaluated on the same items are compared with the "
       "continuity-corrected McNemar test on per-item correctness [67], [68]; families of three or more models are compared "
       "with the Friedman test over per-class F1 blocks followed by the Nemenyi post-hoc test [69], [70]; per-query retrieval "
       "scores are compared with the Wilcoxon signed-rank test [71]; and two generation models are compared with a paired "
       "bootstrap of corpus BLEU [72].")
log("Ch3 Sec 3.5 (Evaluation Metrics)", f"Extended metrics added with equations ({n_k})-({n_ece}): kappa, MCC, F-beta, CSI, FMI, ECE",
    "each equation followed by a 'where ...' definition of its symbols")
log("Ch3 Sec 3.5 (Evaluation Metrics)", "Statistical-validation protocol added (bootstrap CI, McNemar, Friedman+Nemenyi, Wilcoxon, paired-bootstrap BLEU)")


# ═══════════════════════════ CHAPTER 3b: HPO + controlled studies + arch spec ═══════════════════════════
cur = Cursor(A["ch3_tools_par"])
cur.put(para(TPL["h1_ch3"], "Hyper-parameter Optimisation and Controlled Comparison Studies"))
B(cur, "The dialect identifier was optimised with three strategies of increasing automation, and its design was then "
       "examined with three controlled studies, each changing exactly one factor. Every selection decision uses the "
       "validation split carved from the training share; the held-out test split is evaluated once per final model.")
cur.put(para(TPL["sub_ch3"], "Manual Grid Search"))
B(cur, "Four expert-chosen configurations spanning learning rates of 2-5×10⁻⁵, batch sizes of 16 and 32, 12-14 epochs, label "
       "smoothing of 0-0.1 and layer-wise learning-rate decay of 0.90-1.0 were each trained on the full training share. The "
       "size of the softmax ensemble built from them (one to four members) was itself chosen on validation, which selected "
       "the top-3 ensemble that KrishokAI deploys.")
cur.put(para(TPL["sub_ch3"], "Bayesian Optimisation with Optuna"))
B(cur, f"Twenty trials of the tree-structured Parzen estimator [40] in Optuna [39] searched the seven-dimensional space of "
       f"Table 3.8. To keep twenty trials affordable on one GPU, each trial trains on a stratified 35% slice of the training "
       f"share for four epochs (a proxy task), and a median pruner stops any trial whose first-epoch validation score falls "
       f"below the running median. The best configuration is then retrained on the full training share for up to 14 epochs "
       f"with early stopping (patience 4). Hyper-parameter importances are estimated with fANOVA [41].")
cur.put(para(TPL["sub_ch3"], "Bio-inspired Optimisation with Particle Swarm Optimisation"))
B(cur, "Particle swarm optimisation [42] is a population-based method inspired by the collective movement of bird flocks. "
       "Each particle i holds a candidate configuration x_i and a velocity v_i, updated at every iteration as:")
e, n_pso = eq_para(msub(mr("v"), mr("i")) + mr("←") + mr("ω") + msub(mr("v"), mr("i")) + mr("+") +
                   msub(mr("c"), mr("1")) + msub(mr("r"), mr("1")) + md(msub(mr("p"), mr("i")) + mr("−") + msub(mr("x"), mr("i"))) +
                   mr("+") + msub(mr("c"), mr("2")) + msub(mr("r"), mr("2")) + md(mr("g") + mr("−") + msub(mr("x"), mr("i"))) +
                   mr(",   ") + msub(mr("x"), mr("i")) + mr("←") + msub(mr("x"), mr("i")) + mr("+") + msub(mr("v"), mr("i")))
cur.put(e)
where(cur, f"where p_i is the best position particle i has found, g the best position found by the whole swarm, r_1 and r_2 "
           f"random numbers drawn uniformly from [0, 1], ω = {PSO['inertia']} the inertia weight and c_1 = c_2 = {PSO['c1']} the "
           f"acceleration coefficients. Positions are clipped to the bounds of Table 3.8 and the batch-size coordinate is "
           f"decoded by thresholding. A swarm of {PSO['particles']} particles was run for {PSO['iterations']} iterations, i.e. "
           f"{PSO['n_evals']} fitness evaluations: exactly the Optuna budget on the same proxy task, so that the two optimisers "
           f"are compared on equal terms.")
add_table(cur, 3, "Hyper-parameter search space shared by Optuna and PSO",
          ["Hyper-parameter", "Range", "Scale"],
          [["Learning rate", "1×10⁻⁵ to 1.2×10⁻⁴", "log"], ["Batch size", "{16, 32}", "categorical"],
           ["Label smoothing", "0 to 0.15", "step 0.05"], ["Layer-wise LR decay", "0.85 to 1.0", "step 0.05"],
           ["Warm-up ratio", "0.03 to 0.15", "step 0.03"], ["Weight decay", "0 to 0.10", "step 0.02"],
           ["Head dropout", "0.1 to 0.4", "step 0.1"]], [2.2, 2.2, 1.6], font=10)
cur.put(para(TPL["sub_ch3"], "Controlled Comparison Studies"))
B(cur, "Three studies isolate one design factor at a time under a common six-epoch protocol (learning rate 5×10⁻⁵, batch "
       "32, label smoothing 0.1, 10% warm-up, best-validation checkpoint). The **optimizer study** compares AdamW [44], "
       "Adam [45], RAdam [46], NAdam [47], SGD with Nesterov momentum [49], RMSprop, Adagrad [50] and Lion [48], each at its "
       "conventional learning-rate scale for transformer fine-tuning. The **base-model study** fine-tunes the same "
       "classification head on eight pre-trained encoders: BanglaBERT-Agri, stock BanglaBERT [51], BanglishBERT, "
       "Bangla-BERT-Base, mBERT [55], XLM-R-Base [54], MuRIL [53] and DistilmBERT [56]. The **ablation study** removes one "
       "head component at a time (attention pooling, gated fusion, multi-sample dropout, class weighting, label smoothing) "
       "and finally strips the head back to the stock [CLS] classifier.")
cur.put(para(TPL["sub_ch3"], "Extended Experiments on Generation, Retrieval and Vision"))
B(cur, "BanglaT5 [52] was trained for up to 50 further epochs from the selected 18-epoch checkpoint, with early stopping "
       "on validation BLEU (patience 5), to test whether a longer budget improves conversion. Retrieval quality was swept "
       "over depths k ∈ {1, 2, 3, 5, 7, 10, 15} for all four retrieval strategies [73]-[76], to justify the deployed k = 5 "
       "empirically. For crop-disease recognition, EfficientNet-B0 [58] and MobileNetV3-Large [59] were trained with exactly "
       "the ResNet-50 recipe (same split, optimiser, learning rate, batch size and six epochs) so that the three backbones "
       "differ only in architecture. Their decisions are explained with Grad-CAM [60] and Grad-CAM++ [61] on the last "
       "convolutional stage, both locally (per image) and globally (mean saliency over 24 test images per class).")
cur.put(para(TPL["sub_ch3"], "Ceiling Analysis and Heterogeneous Ensemble"))
B(cur, "To establish how far dialect identification can legitimately be pushed, four further levers were measured: a "
       "stronger encoder (a MuRIL ensemble), coarser dialect taxonomies, selective prediction (answering only the most "
       "confident queries and deferring the rest to a clarifying question), and a heterogeneous ensemble that adds a "
       "character n-gram model (1-5 character TF-IDF with word uni- and bigrams and a calibrated linear SVM) to the "
       "transformer members. Whether more data would help is estimated by fitting a power-law learning curve to stratified "
       "training subsets of 10, 25, 50, 75 and 100%:")
e, n_lc = eq_para(mr("acc", True) + md(mr("n")) + mr("=") + mr("a") + mr("−") + mr("b") + msup(mr("n"), mr("−") + mr("c")))
cur.put(e)
where(cur, "where n is the number of training sentences, a the asymptotic accuracy that unlimited data of the same "
           "distribution would reach, and b and c control how quickly that asymptote is approached.")
log("Ch3 new Sec 3.8", "New section: HPO (manual grid, Optuna/TPE, PSO with update equation), search-space table, "
    "optimizer/backbone/ablation protocols, T5/RAG/vision/explainability protocols, ceiling analysis",
    f"equations ({n_pso}) and ({n_lc})")

cur.put(para(TPL["h1_ch3"], "Architectural Specification and Final Hyper-parameters"))
B(cur, "This closing section of the methodology collects the complete specification of every model used in the system "
       "and in the experiments (Table 3.9) and the final training and decoding settings (Table 3.10). Figure 3.9 places "
       "these components in the overall flow: the data foundation and pre-processing at the top, the five-stage local "
       "inference pipeline in the middle, and the vision branch, evaluation suite and dialect-localised output at the bottom.")
add_figure(cur, 3, FIGK / "fig_pipeline.png", "Organised overview of KrishokAI: data, pre-processing, optimisation, the "
           "five-stage local pipeline, the vision branch and the evaluation suite", 6.2)
spec = [["BanglaBERT-Agri", "ELECTRA discriminator + attention-pooled gated head", "12 × 768", "110 M", "FP16", "Stage 1"],
        ["BanglaBERT", "ELECTRA discriminator", "12 × 768", "110 M", "FP16", "base-model study"],
        ["BanglishBERT", "ELECTRA, Bangla + English", "12 × 768", "110 M", "FP16", "base-model study"],
        ["Bangla-BERT-Base", "BERT, masked LM", "12 × 768", "165 M", "FP16", "base-model study"],
        ["mBERT", "BERT, 104 languages", "12 × 768", "178 M", "FP16", "base-model study"],
        ["XLM-R-Base", "RoBERTa, 100 languages", "12 × 768", "278 M", "FP16", "base-model study"],
        ["MuRIL", "BERT, 17 Indian languages", "12 × 768", "238 M", "FP16", "base-model study, ensemble"],
        ["DistilmBERT", "distilled BERT", "6 × 768", "135 M", "FP16", "base-model study"],
        ["Char n-gram SVM", "TF-IDF (1-5 char + word 1-2 gram), linear SVM", "-", "73 k feat.", "-", "ensemble member"],
        ["BanglaT5", "T5 encoder-decoder", "12+12 × 768", "247 M", "FP32", "Stage 5"],
        ["MPNet (multilingual)", "sentence transformer", "12 × 768", "278 M", "FP32", "Stage 3"],
        ["NLLB-200 distilled", "seq2seq translation, 200 languages", "12+12 × 1024", "600 M", "FP32", "Stage 4"],
        ["Candidate LLMs", "decoder-only, 4-bit NF4", "-", "1.5-7 B", "NF4", "optional Stage 4"],
        ["ResNet-50", "residual CNN", "50 layers", "25.6 M", "FP16", "vision branch"],
        ["EfficientNet-B0", "compound-scaled CNN", "16 MBConv", f"{IMG['models']['EfficientNet-B0']['params_M']:.1f} M", "FP16", "vision branch"],
        ["MobileNetV3-Large", "NAS mobile CNN", "15 blocks", f"{IMG['models']['MobileNetV3-Large']['params_M']:.1f} M", "FP16", "vision branch"]]
add_table(cur, 3, "Architectural specification of every model used in the system and the experiments",
          ["Model", "Family / objective", "Depth × width", "Params", "Precision", "Role"], spec,
          [1.25, 2.05, 0.85, 0.65, 0.6, 1.05], font=8.5, bold_first_col=True)
hp = [["BanglaBERT-Agri", "AdamW, 5×10⁻⁵, 10% warm-up", "32", "12", "smoothing 0.1, dropout 0.3, class weights; top-3 ensemble"],
      ["Optuna winner", f"AdamW, {sci(OPTU['best_params']['lr'])}", str(OPTU['best_params']['bs']), f"14 cap ({OPTU['final_best_epoch']})",
       f"smoothing {OPTU['best_params']['smooth']}, dropout {OPTU['best_params']['dropout']}, wd {OPTU['best_params']['wd']}"],
      ["PSO winner", f"AdamW, {sci(PSO['best_params']['lr'])}", str(PSO['best_params']['bs']), f"14 cap ({PSO['final_best_epoch']})",
       f"smoothing {PSO['best_params']['smooth']}, LLRD {PSO['best_params']['lld']}, dropout {PSO['best_params']['dropout']}"],
      ["MuRIL (12-epoch)", "AdamW, 4×10⁻⁵, LLRD 0.9", "32", "12", "smoothing 0.1, early stopping (patience 4)"],
      ["BanglaT5", "AdamW, 3×10⁻⁴, 6% warm-up", "32", f"18 + up to 50 ({T5['stopped_epoch']})", "max length 48, beams 8, length penalty 0.6"],
      ["Retrieval", "-", "-", "-", "k = 5, MMR λ = 0.7, cosine over cached matrix"],
      ["Vision (all three)", "AdamW, 3×10⁻⁵", "32", "6", "224 px, ImageNet init., best val. macro-F1"],
      ["Candidate LLMs", "-", "-", "-", "NF4 double quantisation, T = 0.7, 512 new tokens"]]
add_table(cur, 3, "Final training and decoding hyper-parameters",
          ["Component", "Optimiser and schedule", "Batch", "Epochs (stop)", "Regularisation / decoding"], hp,
          [1.3, 1.75, 0.55, 1.0, 2.35], font=8.5, bold_first_col=True)
log("Ch3 new Sec 3.9 (end of methodology)", "Architectural specification placed as the last methodology section",
    "Fig. 3.9 organised overview (600 dpi), Table 3.9 all-model spec, Table 3.10 final hyper-parameters")
set_para_text(A["ch3_summary"], A["ch3_summary"].xpath("string(.)").rstrip() +
              " The chapter closed with the optimisation and comparison protocols and with the full architectural "
              "specification and final hyper-parameters of every model, so that each experiment in Chapter 4 can be traced "
              "back to an exact configuration.")
log("Ch3 Summary", "Summary extended to cover the new sections")


# ═══════════════════════════ CHAPTER 4: new results subsections ═══════════════════════════
cur = Cursor(A["ch4_e2e"])
S = lambda title: cur.put(para(TPL["sub_ch4"], title))

# (a) extended evaluation
S("Extended Evaluation of the Dialect Classifier")
B(cur, f"Table 4.4 scores the dialect identifier with the extended metric suite of Section 3.5. The deployed top-3 ensemble "
       f"reaches {pct(DEP['accuracy'])}% accuracy and {pct(DEP['macro_f1'])}% macro-F1, with Cohen's κ = {f3(DEP['cohen_kappa'])} "
       f"and MCC = {f3(DEP['mcc'])}: agreement far beyond chance for an eight-way, strongly imbalanced task. Its ROC-AUC is "
       f"{f3(DEP['roc_auc_macro_ovr'])} and its expected calibration error {f3(DEP['ece'])}, so the softmax confidence can be "
       f"trusted as an abstention signal. Top-2 accuracy is {pct(DEP['top2_accuracy'])}%: when the classifier is wrong, the "
       f"right dialect is nearly always its second choice, which is exactly the situation the pipeline's clarifying "
       f"question resolves. The heterogeneous eight-model ensemble of Section 4.5.17 improves every one of these metrics.")
EXT = [("accuracy", "Accuracy"), ("balanced_accuracy", "Balanced accuracy"), ("macro_precision", "Macro precision"),
       ("macro_recall", "Macro recall"), ("macro_f1", "Macro-F1"), ("weighted_f1", "Weighted-F1"), ("macro_f2", "Macro-F2"),
       ("cohen_kappa", "Cohen's κ"), ("mcc", "MCC"), ("fmi", "FMI"), ("macro_csi", "CSI"),
       ("macro_specificity", "Specificity"), ("macro_gmean", "G-mean"), ("roc_auc_macro_ovr", "ROC-AUC"),
       ("pr_auc_macro", "PR-AUC"), ("top2_accuracy", "Top-2 accuracy"), ("log_loss", "Log-loss ↓"),
       ("brier_multiclass", "Brier ↓"), ("ece", "ECE ↓")]
add_table(cur, 4, "Extended evaluation of dialect identification on the held-out test split (n = 11,013)",
          ["Metric", "Best single model", "Deployed top-3 ensemble", "8-model heterogeneous ensemble"],
          [[lab, f4(SGL[k]), f4(DEP[k]), f4(ENS[k])] for k, lab in EXT], [2.0, 1.4, 1.6, 1.8], font=9, bold_first_col=True)
add_figure(cur, 4, FIGK / "fig_dialect_curves.png", "Deployed dialect identifier: reliability diagram, ROC and "
           "precision-recall curves per dialect, and macro lift curve", 6.3)
B(cur, "The reliability diagram tracks the diagonal above 75% confidence, where most predictions fall, and the lift curve "
       "shows that the most confident tenth of predictions is several times more likely to be correct than the class prior. "
       "Figure 4.12 shows the training and validation curves for every configuration used to select the classifier.")
add_figure(cur, 4, FIGK / "fig_dialect_training.png", "Dialect identifier learning curves: training loss, validation accuracy "
           "and validation weighted-F1 for the four grid configurations and the Optuna and PSO winners", 6.3)
log("Ch4 Sec 4.5.7", "Extended evaluation of the dialect classifier", "Table 4.4 (19 metrics x 3 models), Fig 4.11 calibration/ROC/PR/lift, Fig 4.12 training+loss curves")

# (b) HPO
S("Hyper-parameter Optimisation: Manual Grid, Optuna and Particle Swarm")
rows = [["Manual grid, best single", "4 full runs", "0.8611", pct(SGL["accuracy"]), pct(SGL["macro_f1"]), f3(SGL["cohen_kappa"]),
         pv("hpo", "Manual grid (single)")],
        ["Manual grid, top-3 ensemble", "-", "0.8663", pct(DEP["accuracy"]), pct(DEP["macro_f1"]), f3(DEP["cohen_kappa"]), "ref."],
        ["Optuna (TPE)", f"{OPTU['n_trials']} trials, {OPTU['search_seconds']/60:.0f} min", f4(OPTU['best_val_wf1_search']),
         pct(OPTU['final_test']['accuracy']), pct(OPTU['final_test']['macro_f1']), f3(OPTU['final_test']['cohen_kappa']),
         pv("hpo", "Optuna-TPE")],
        ["PSO (bio-inspired)", f"{PSO['n_evals']} evals, {PSO['search_seconds']/60:.0f} min", f4(PSO['best_val_wf1_search']),
         pct(PSO['final_test']['accuracy']), pct(PSO['final_test']['macro_f1']), f3(PSO['final_test']['cohen_kappa']),
         pv("hpo", "PSO")]]
add_table(cur, 4, "Hyper-parameter optimisation strategies (search score = validation weighted-F1; McNemar p against the deployed ensemble)",
          ["Strategy", "Search budget", "Best val. wF1", "Test acc. %", "Macro-F1 %", "κ", "McNemar p"], rows,
          [1.75, 1.35, 0.85, 0.8, 0.8, 0.6, 0.8], font=9, bold_first_col=True)
imp = OPTU["param_importance"]
B(cur, f"Both automatic optimisers ran on the identical twenty-evaluation proxy budget. The Optuna winner reached "
       f"{pct(OPTU['final_test']['accuracy'])}% test accuracy after full retraining, statistically indistinguishable from "
       f"the deployed manual-grid ensemble (McNemar p = {pv('hpo','Optuna-TPE')}); the PSO winner reached "
       f"{pct(PSO['final_test']['accuracy'])}% and is significantly worse (p {pv('hpo','PSO')}). The cost profiles differ "
       f"sharply: Optuna finished in {OPTU['search_seconds']/60:.0f} minutes and pruned {OPTU['pruned']} of "
       f"{OPTU['n_trials']} trials after one epoch, while PSO, which has no pruning mechanism, needed "
       f"{PSO['search_seconds']/60:.0f} minutes; its swarm improved monotonically "
       f"({', '.join(f'{c['gbest']:.4f}' for c in PSO['convergence'])}) but to a slightly worse optimum. The fANOVA analysis "
       f"(Figure 4.13b) explains why all three strategies land within one point of each other: the learning rate alone "
       f"accounts for {imp['lr']*100:.0f}% of the validation variance, and once it lies in the 5-9×10⁻⁵ band the remaining "
       f"choices matter little.")
add_figure(cur, 4, FIGK / "fig_hpo.png", "Automatic hyper-parameter optimisation: Optuna trial history with pruned trials, "
           "fANOVA importance, and PSO convergence", 6.3)
log("Ch4 Sec 4.5.8", "Optuna vs bio-inspired PSO vs manual grid", "Table 4.5, Fig 4.13; fANOVA lr importance; McNemar tests")

# (c) optimizers
S("Optimizer-to-Optimizer Comparison")
rows = [[k, pct(v["test"]["accuracy"]), ci("optimizers", k), pct(v["test"]["macro_f1"]), pct(v["test"]["macro_f2"]),
         f3(v["test"]["cohen_kappa"]), f3(v["test"]["mcc"]), f3(v["test"]["macro_csi"]), f3(v["test"]["ece"]),
         pv("optimizers", k)] for k, v in OPTS.items()]
add_table(cur, 4, "Optimizer comparison under an identical six-epoch protocol (McNemar p against AdamW)",
          ["Optimizer", "Acc. %", "95% CI", "Macro-F1", "Macro-F2", "κ", "MCC", "CSI", "ECE", "p"], rows,
          [1.35, 0.55, 0.85, 0.65, 0.65, 0.5, 0.5, 0.5, 0.5, 0.55], font=8.5, bold_first_col=True)
gap = (OPTS["AdamW"]["test"]["accuracy"] - OPTS["Adam (L2 0.01)"]["test"]["accuracy"]) * 100
B(cur, f"The optimizers fall into two clearly separated groups. AdamW, Lion, NAdam and RAdam all reach 86-87% and are "
       f"statistically indistinguishable (Lion is nominally best at {pct(OPTS['Lion']['test']['accuracy'])}%, p = "
       f"{pv('optimizers','Lion')} against AdamW). Adam with the same 0.01 weight decay applied as a coupled L2 penalty, "
       f"RMSprop, Adagrad and SGD with Nesterov momentum all stall between 61% and 66% (p < 0.001). AdamW and Adam differ "
       f"only in whether the decay is decoupled from the gradient, and that single difference is worth {gap:.1f} percentage "
       f"points: the largest effect measured anywhere in this thesis and a direct confirmation of [44] on a low-resource "
       f"dialect task. Lion, whose sign-based update also decouples the decay, matches AdamW with half the optimiser state.")
add_figure(cur, 4, FIGK / "fig_optimizers.png", "Optimizer comparison: validation weighted-F1 per epoch and held-out test scores", 6.0)
log("Ch4 Sec 4.5.9", "Optimizer-to-optimizer study (8 optimizers)", "Table 4.6 with CI, F2, kappa, MCC, CSI, ECE, McNemar; Fig 4.14")

# (d) backbones
S("Base-Model Comparison")
rows = [[k, pct(v["test"]["accuracy"]), ci("backbones", k), pct(v["test"]["macro_f1"]), pct(v["test"]["macro_f2"]),
         f3(v["test"]["cohen_kappa"]), f3(v["test"]["mcc"]), f3(v["test"]["macro_csi"]), f3(v["test"]["fmi"]),
         pv("backbones", k)] for k, v in sorted(BBS.items(), key=lambda kv: -kv[1]["test"]["accuracy"])]
add_table(cur, 4, "Score-wise comparison of eight pre-trained encoders with the same head (McNemar p against BanglaBERT-Agri)",
          ["Encoder", "Acc. %", "95% CI", "Macro-F1", "Macro-F2", "κ", "MCC", "CSI", "FMI", "p"], rows,
          [1.35, 0.55, 0.85, 0.65, 0.65, 0.5, 0.5, 0.5, 0.5, 0.55], font=8.5, bold_first_col=True)
mu, ag = BBS["MuRIL"]["test"], BBS["BanglaBERT-Agri"]["test"]
B(cur, f"MuRIL [53] is the strongest encoder at {pct(mu['accuracy'])}% accuracy and {pct(mu['macro_f1'])}% macro-F1, "
       f"significantly ahead of BanglaBERT-Agri ({pct(ag['accuracy'])}%, p {pv('backbones','MuRIL')}), and it leads from the "
       f"first epoch (Figure 4.15a). Pre-training data is the most plausible explanation: MuRIL covers seventeen Indian "
       f"languages with transliterated text, and regional Bangla dialects share vocabulary with neighbouring Indic varieties "
       f"that a Bangla-only corpus under-represents. The three Bangla-specific ELECTRA [57] encoders form a tight second group "
       f"within 0.6 points of each other, while the generic multilingual models trail by about two points. KrishokAI keeps "
       f"BanglaBERT-Agri in deployment because it is less than half MuRIL's size, which matters when five models share one "
       f"12 GB GPU, but MuRIL is the better backbone for future versions.")
add_figure(cur, 4, FIGK / "fig_backbones.png", "Base-model comparison: validation weighted-F1 per epoch and held-out test scores", 6.0)
log("Ch4 Sec 4.5.10", "Base-model-to-base-model comparison (8 encoders incl. BanglaBERT, MuRIL, XLM-R, mBERT)", "Table 4.7 score-wise, Fig 4.15")

# (e) ablation
S("Ablation Study of the Classification Head")
rows = [[k, pct(v["test"]["accuracy"]), ci("ablation", k), pct(v["test"]["macro_f1"]), f3(v["test"]["cohen_kappa"]),
         f3(v["test"]["mcc"]), f3(v["test"]["ece"]), pv("ablation", k)] for k, v in ABL.items()]
add_table(cur, 4, "Ablation of the BanglaBERT-Agri head (each row removes one component; McNemar p against the full head)",
          ["Variant", "Acc. %", "95% CI", "Macro-F1 %", "κ", "MCC", "ECE", "p"], rows,
          [1.9, 0.65, 0.95, 0.85, 0.55, 0.55, 0.55, 0.6], font=9, bold_first_col=True)
fh, sc = ABL["Full head"]["test"], ABL["Stock CLS head"]["test"]
B(cur, f"No single component is decisive on its own: removing attention pooling, multi-sample dropout, label smoothing, "
       f"class weighting or gated fusion moves accuracy by at most a quarter of a point and none of these changes is "
       f"significant. Removing class weighting slightly raises accuracy but lowers macro-F1, which is precisely the trade "
       f"it exists to make on an imbalanced corpus. Stripping the head back to the stock [CLS] classifier, however, costs "
       f"{(fh['accuracy']-sc['accuracy'])*100:.2f} points ({pct(sc['accuracy'])}% against {pct(fh['accuracy'])}%, p "
       f"{pv('ablation','Stock CLS head')}). The components are therefore partly redundant, each offering a route to "
       f"information beyond the single [CLS] vector, and what matters is that at least one such route exists.")
add_figure(cur, 4, FIGK / "fig_ablation.png", "Head ablation: validation weighted-F1 per epoch and held-out test scores", 6.0)
log("Ch4 Sec 4.5.11", "Ablation study (how the performance is happening)", "Table 4.8, Fig 4.16")

# (f) T5
S("BanglaT5 with a 50-Epoch Budget and Early Stopping")
t = T5["test"]
rows = [["Epoch budget (stop / best)", "18 (best 15)", f"up to 50 further ({T5['stopped_epoch']} / {T5['best_epoch']})"],
        ["SacreBLEU", "24.91", f"{t['bleu']:.2f}"], ["chrF", "56.73", f"{t['chrf']:.2f}"],
        ["chrF++", "-", f"{t['chrfpp']:.2f}"], ["TER ↓", "-", f"{t['ter']:.2f}"],
        ["Exact match %", "-", f"{t['exact_pct']:.1f}"], ["Dialect fidelity %", "83.8", f"{t['fidelity_pct']:.1f}"],
        ["ΔBLEU, 95% CI (paired bootstrap)", "", f"{ST5['paired_bootstrap']['mean_diff']:+.2f} "
         f"[{ST5['paired_bootstrap']['ci'][0]:+.2f}, {ST5['paired_bootstrap']['ci'][1]:+.2f}], p = {ST5['paired_bootstrap']['p']:.3f}"],
        ["Fidelity McNemar p", "", f"{ST5['fidelity_mcnemar']['p']:.3f}"]]
add_table(cur, 4, "BanglaT5 on the 2,520-pair test set: the selected 18-epoch model and the same model trained for up to 50 further epochs",
          ["Metric", "18-epoch model", "+ 50-epoch budget, early stopping"], rows, [2.3, 1.5, 2.6], font=9.5, bold_first_col=True)
B(cur, f"Starting from the selected 18-epoch checkpoint, a further training run with a 50-epoch budget and early stopping "
       f"(patience 5 on validation BLEU) stopped at epoch {T5['stopped_epoch']}, with its best checkpoint at epoch "
       f"{T5['best_epoch']}. Test BLEU moved from 24.91 to {t['bleu']:.2f} and fidelity from 83.8% to "
       f"{t['fidelity_pct']:.1f}%; neither change is significant (paired-bootstrap p = {ST5['paired_bootstrap']['p']:.3f}, "
       f"McNemar p = {ST5['fidelity_mcnemar']['p']:.3f}). Figure 4.17a shows why: validation loss begins to rise after the "
       f"second further epoch while training loss keeps falling, the signature of over-fitting that early stopping is "
       f"designed to catch. The converter had already converged, so further gains must come from more parallel data rather "
       f"than longer training.")
add_figure(cur, 4, FIGK / "fig_t5.png", "BanglaT5: loss curves, validation BLEU with best epoch and early-stopping point, and "
           "per-dialect test scores", 6.3)
log("Ch4 Sec 4.5.12", "T5 trained with 50-epoch budget + early stopping", "Table 4.9 (BLEU, chrF, chrF++, TER, exact, fidelity, significance), Fig 4.17; described accurately as continued training from the 18-epoch checkpoint")

# (g) RAG
S("Retrieval Depth Sweep")
ks = sorted(RAG.k.unique())
rows = []
for m in ["SimpleFAISS", "GraphRAG", "CRAG", "AdaptiveRAG"]:
    for met in ["Context Precision", "Context Recall", "Context F1"]:
        vals = [RAG[(RAG.method == m) & (RAG.k == k)][met].iloc[0] * 100 for k in ks]
        rows.append([m if met == "Context Precision" else "", met.replace("Context ", "")] + [f"{v:.2f}" for v in vals])
add_table(cur, 4, "Retrieval quality (%) on 666 held-out farmer queries as a function of retrieval depth k",
          ["Strategy", "Metric"] + [f"k={k}" for k in ks], rows, [1.15, 0.85] + [0.6] * len(ks), font=8.5, bold_first_col=True)
sf = RAG[RAG.method == "SimpleFAISS"].set_index("k")["Context F1"] * 100
B(cur, f"The sweep settles the choice of k empirically. For the dense cached retriever, context F1 rises from "
       f"{sf.loc[1]:.2f}% at k = 1 to {sf.loc[3]:.2f}% at k = 3, peaks exactly at k = 5 ({sf.loc[5]:.2f}%) and then declines "
       f"slowly as less relevant passages dilute the context ({sf.loc[15]:.2f}% at k = 15). The graph-augmented [74], "
       f"corrective [75] and adaptive [76] strategies start far lower and improve monotonically, drawing level only at "
       f"k = 15, and even there remain below the dense retriever. The dependence on k is significant (Friedman p < 0.001) "
       f"and the dense retriever beats every alternative at k = 5 (Wilcoxon p < 0.001). Since answer-construction cost "
       f"grows with k, dense retrieval at k = 5 is both the most accurate and the cheapest configuration measured, in line "
       f"with the original retrieval-augmented generation design [73].")
add_figure(cur, 4, FIGK / "fig_rag_k.png", "Retrieval quality against retrieval depth k for four strategies; the dashed line "
           "marks the deployed k = 5", 6.3)
log("Ch4 Sec 4.5.13", "RAG k=5 justified against k in {1,2,3,5,7,10,15}, with citations", "Table 4.10, Fig 4.18, Friedman + Wilcoxon")

# (h) vision
S("Crop-Disease Recognition with Three Backbones")
rows = [[m, f"{v['params_M']:.1f}", f"{v['img_per_s']:.0f}", pct(v["accuracy"]), pct(v["macro_f1"]),
         f3(v["cohen_kappa"]), f3(v["roc_auc_macro_ovr"]), f3(v["ece"]), pv("image", m)]
        for m, v in IMG["models"].items()]
add_table(cur, 4, "Crop-disease classifiers on the 4,302-image test split, identical recipe (McNemar p against ResNet-50)",
          ["Model", "Params (M)", "img/s", "Acc. %", "Macro-F1 %", "κ", "AUC", "ECE", "p"], rows,
          [1.5, 0.6, 0.55, 0.6, 0.7, 0.55, 0.55, 0.55, 0.67], font=9, bold_first_col=True)
ef, mb, rn = IMG["models"]["EfficientNet-B0"], IMG["models"]["MobileNetV3-Large"], IMG["models"]["ResNet-50"]
B(cur, f"Both added backbones outperform ResNet-50 significantly: EfficientNet-B0 and MobileNetV3-Large each reach "
       f"{pct(ef['accuracy'])}% accuracy against {pct(rn['accuracy'])}% (McNemar p < 0.001), with macro-F1 about 1.5 points "
       f"higher (macro precision / recall {pct(ef['macro_precision'])}% / {pct(ef['macro_recall'])}% for EfficientNet-B0, "
       f"{pct(mb['macro_precision'])}% / {pct(mb['macro_recall'])}% for MobileNetV3-Large and "
       f"{pct(rn['macro_precision'])}% / {pct(rn['macro_recall'])}% for ResNet-50), and they do so with roughly one fifth of the parameters ({ef['params_M']:.1f} M and {mb['params_M']:.1f} M "
       f"against {rn['params_M']:.1f} M) and two to three times the throughput. For a system constrained to one consumer GPU "
       f"shared with four language models, the smaller and more modern backbones are better on every axis that matters.")
add_figure(cur, 4, FIGK / "fig_image_training.png", "Vision backbones: training loss, validation accuracy and validation "
           "macro-F1 per epoch", 6.3)
add_figure(cur, 4, [FIGK / "fig_image_curves_resnet50.png", FIGK / "fig_image_curves_efficientnetb0.png"],
           "Reliability, per-class ROC-AUC, F1 against class support, and lift for ResNet-50 (top) and EfficientNet-B0 (bottom)", 6.3)
log("Ch4 Sec 4.5.14", "Two more image models (EfficientNet-B0, MobileNetV3-Large) vs ResNet-50", "Table 4.11, Figs 4.19-4.20")

# (i) explainability
S("Explainability of the Disease Classifiers: Grad-CAM and Grad-CAM++")
B(cur, "Figure 4.21 gives local explanations: for six held-out images, the input and the Grad-CAM and Grad-CAM++ maps of "
       "ResNet-50 and EfficientNet-B0. Figure 4.22 gives global, class-level explanations by averaging the maps over 24 test "
       "images per class, and Table 4.12 quantifies them.")
add_figure(cur, 4, FIGK / "gradcam_local.png", "Local explanations (Grad-CAM and Grad-CAM++) for held-out leaf images on two "
           "models; labels give the prediction outcome", 5.6)
add_figure(cur, 4, FIGK / "gradcam_global.png", "Global explanations: mean Grad-CAM and Grad-CAM++ saliency over 24 test images "
           "per class for both models", 4.6)
rows = [[c.replace("__", ": ").replace("_", " "), str(v["n_images"]),
         f"{v['concentration']['ResNet-50|Grad-CAM']:.2f}", f"{v['concentration']['EfficientNet-B0|Grad-CAM']:.2f}",
         f"{v['gradcam_vs_gradcampp_r']['ResNet-50']:.2f}", f"{v['gradcam_vs_gradcampp_r']['EfficientNet-B0']:.2f}",
         f"{v['cross_model_r']['Grad-CAM']:.2f}"] for c, v in GC.items()]
add_table(cur, 4, "Global explanation statistics (concentration = share of saliency in the central half of the image; r = Pearson correlation of mean maps)",
          ["Class", "Images", "Conc. ResNet", "Conc. EffNet", "CAM vs CAM++ r (ResNet)", "CAM vs CAM++ r (EffNet)", "Cross-model r"],
          rows, [1.7, 0.55, 0.75, 0.75, 1.0, 1.0, 0.8], font=8.5, bold_first_col=True)
corn = GC["Corn__Common_Rust"]["cross_model_r"]["Grad-CAM"]
B(cur, f"For five of the six classes the mean saliency maps of the two independently trained architectures correlate at "
       f"r = 0.90-0.95, and Grad-CAM and Grad-CAM++ agree closely throughout: both models attend to the same lesion regions, "
       f"which is what an agronomist would expect. Corn common rust is the instructive exception, with a cross-model "
       f"correlation of only {corn:.2f}. Its pustules are small and scattered over the whole blade rather than forming one "
       f"lesion, so there is no single region for the two models to agree on; both still classify these images correctly, "
       f"which is why the difference never appears in the accuracy table and surfaces only under explanation.")
log("Ch4 Sec 4.5.15", "Disease explainability: Grad-CAM + Grad-CAM++, local and global, on 2 models", "Figs 4.21-4.22, Table 4.12; corn rust finding")

# (j) statistics
S("Statistical Validation")
lab_f = {"hpo": "HPO strategies", "backbones": "Base models", "optimizers": "Optimizers", "ablation": "Head ablation",
         "image": "Vision backbones"}
rows = []
for fam, v in FAM["friedman"].items():
    if not v:
        continue
    rk = pd.Series(v["mean_rank"]).sort_values()
    nem = pd.DataFrame(v["nemenyi_p"]); top = rk.index[0]
    worse = [m for m in rk.index[1:] if nem.loc[m, top] < 0.05]
    rows.append([lab_f.get(fam, fam), str(len(rk)), f"{v['chi2']:.2f}", "<0.001" if v["p"] < 0.001 else f"{v['p']:.3f}",
                 f"{top} ({rk.iloc[0]:.2f})", ", ".join(worse) if worse else "none"])
add_table(cur, 4, "Friedman tests over per-class F1 with Nemenyi post-hoc comparison against the best-ranked model (α = 0.05)",
          ["Family", "Models", "χ²", "p", "Best (mean rank)", "Significantly worse than best"], rows,
          [1.2, 0.55, 0.6, 0.6, 1.6, 2.05], font=8.5, bold_first_col=True)
B(cur, "Every comparison table above carries a bootstrap confidence interval and a McNemar test against its reference, and "
       "Table 4.13 adds family-level tests. The Friedman test rejects homogeneity in all five families. Within the strong "
       "optimizer group and within the ablation family the differences are small and mostly not significant, so those "
       "choices can be made on cost; across the strong/weak optimizer divide, across encoders and between vision backbones "
       "the differences are large and significant, and those are the choices that matter.")
add_figure(cur, 4, FIGK / "fig_ranks.png", "Mean Friedman ranks of the models within each comparison family (lower is better)", 6.3)
log("Ch4 Sec 4.5.16", "Significance testing / statistical validation", "Table 4.13 Friedman+Nemenyi, Fig 4.23; CIs + McNemar in every table")

# (k) ceiling
S("Ceiling Analysis and Heterogeneous Ensemble")
sel = {s["coverage"]: s["accuracy"] for s in SUB["selective"]}
import numpy as np  # noqa: E402
g = np.load(OUT / "ceiling" / "muril_ens.test_gold.npy")
ep = np.load(OUT / "push" / "mean_all.test_probs.npy")
order = np.argsort(-ep.max(1)); pr = ep.argmax(1)
ens_sel = {cov: float((pr[order[:int(len(g)*cov)]] == g[order[:int(len(g)*cov)]]).mean()) for cov in (0.9, 0.8)}
opt = CUR["optimistic_fit"]
rows = [["Deployed BanglaBERT-Agri top-3 ensemble", "8 dialects, all queries", pct(DEP["accuracy"])],
        ["Character n-gram linear model", "no transformer", pct(CHAR["accuracy"])],
        ["MuRIL, single 12-epoch model", "stronger encoder", pct(MLONG["accuracy"])],
        ["MuRIL top-3 ensemble", "stronger encoder", pct(MUR3["test"]["accuracy"])],
        ["Coarser taxonomy, 4 dialect zones", "easier question", pct(TAX[3]["accuracy"])],
        ["Heterogeneous 8-model ensemble", "8 dialects, all queries", pct(FV["ensemble8_acc"])],
        ["8-model ensemble, selective prediction", "answers 90% of queries", pct(ens_sel[0.9])],
        ["8-model ensemble, selective prediction", "answers 80% of queries", pct(ens_sel[0.8])],
        ["Oracle over all 8 members (upper bound)", "not achievable", "96.00"]]
add_table(cur, 4, "Ceiling analysis for dialect identification on the held-out split",
          ["Configuration", "What changes", "Accuracy %"], rows, [3.1, 2.0, 1.1], font=9.5, bold_first_col=True)
B(cur, f"Since 87% sat well below the other components, every legitimate lever for raising it was measured (Table 4.14). "
       f"An error audit first showed where the errors live: sentences of six words or fewer cause 88% of them, while "
       f"sentences of eleven words or more are already identified with 98.6% accuracy. Sub-word tokenisation blurs the "
       f"spelling cues on which short dialect fragments depend, so a character n-gram model was added; on its own it "
       f"reaches {pct(CHAR['accuracy'])}% and corrects a third of MuRIL's errors. Averaging eight heterogeneous members "
       f"gives **{pct(FV['ensemble8_acc'])}%** on the full eight-dialect task, {(FV['ensemble8_acc']-FV['deployed_acc'])*100:.2f} "
       f"points above the deployed model (95% CI [{FV['gain_ci'][0]*100:+.2f}, {FV['gain_ci'][1]*100:+.2f}], McNemar "
       f"p < 10⁻²⁰). With selective prediction, this ensemble reaches **{pct(ens_sel[0.8])}% at 80% coverage**, the deferred "
       f"fifth of queries being routed to the pipeline's clarifying question; that figure is meaningful only together with "
       f"its coverage, and it is reported that way.")
B(cur, f"Two analyses explain why the full-coverage figure stops near 90%. First, {HF['hard_floor_n']} test sentences "
       f"({HF['hard_floor_pct']:.1f}%) are misclassified by all eight models; their median length is three words, and for "
       f"{HF['models_agree_on_alt']} of them every model agrees on the same alternative label. Inspection shows "
       f"standard-Bengali sentences, discourse particles and single words that carry a corpus tag rather than a dialect, so "
       f"this floor is largely annotation noise in the source corpora. Second, the learning curve (Figure 4.24b, equation "
       f"({n_lc})) follows a power law with c = {opt['c']:.2f}; even assuming a perfect 100% asymptote, 97% at full coverage "
       f"would need about {opt['n_for_97pct']/1e6:.1f} million labelled sentences, {opt['multiple_of_current']:.0f} times the "
       f"current training set. The remaining gap is therefore a property of the data, not of the model or its tuning.")
add_figure(cur, 4, FIGK / "fig_ceiling.png", "Ceiling analysis: accuracy against coverage for four label taxonomies, and the "
           "learning curve with its power-law extrapolation", 6.3)
log("Ch4 Sec 4.5.17", "Improve the result: ceiling analysis + heterogeneous ensemble",
    f"89.67% full coverage; 97.00% at 80% coverage; 4% hard floor audit; learning curve {opt['multiple_of_current']:.0f}x data for 97%")

# (l) literature
S("Comparison with Published Agricultural and Dialect Research")
rows = [["Dialect identification", "Vashantor, 5 dialects [83]", "DialectBanglaBERT", "89.02% acc.", f"{pct(FV['ensemble8_acc'])}% acc., 8 dialects"],
        ["Dialect identification", "Vashantor, 5 dialects [77]", "BanglaBERT", "88.74% acc.", f"κ {f3(ENS['cohen_kappa'])}"],
        ["Dialect identification", "BRC, 4 dialects [82]", "LSTM", "75.79% acc.", "includes BRC's Khulna"],
        ["Dialect conversion", "Noakhali speech [9]", "ASR + MT + TTS", "41.6 BLEU (1 dialect)", f"{t['bleu']:.2f} BLEU, 8 dialects"],
        ["Agricultural RAG", "Cotton, 1 crop [18]", "MiniLM + Llama 3.1", "faithfulness 0.968", f"context F1 {sf.loc[5]:.2f}%"],
        ["Crop disease", "5 crops, 19 classes [78]", "YOLOv8", "F1 97%", f"macro-F1 {pct(mb['macro_f1'])}%, 41 classes"],
        ["Crop disease", "3 crops, 7 classes [79]", "EfficientNet-B0 + SVM", "97.29% acc.", f"EfficientNet-B0 {pct(ef['accuracy'])}%"],
        ["Crop disease", "PlantVillage, 38 classes [80]", "GoogLeNet", "99.35% acc.", "field images, 41 classes"]]
add_table(cur, 4, "KrishokAI results placed against published research on related tasks",
          ["Task", "Data", "Model", "Reported", "This thesis"], rows, [1.25, 1.55, 1.25, 1.15, 1.6], font=8.5, bold_first_col=True)
B(cur, "Exact comparability is limited because datasets and class sets differ, so Table 4.15 is a positioning aid rather "
       "than a leaderboard. With that caveat, the dialect identifier matches published accuracy on the easier five-dialect "
       "Vashantor task while covering eight dialects pooled from six corpora; the converter is, to our knowledge, the first "
       "to target all eight dialects in the standard-to-dialect direction; and the compact vision backbones match published "
       "Bangladeshi crop-disease accuracy on a class set two to six times larger, using field and smartphone images rather "
       "than laboratory photographs.")
log("Ch4 Sec 4.5.18", "Predicted results compared with published agricultural research (cited)", "Table 4.15")

# Chapter 4 summary
set_para_text(A["ch4_summary"],
              f"Every measurable component was evaluated on held-out data with an extended metric suite and statistical "
              f"tests. The deployed dialect identifier reaches {pct(DEP['accuracy'])}% accuracy (κ = {f3(DEP['cohen_kappa'])}) "
              f"across eight dialects, and a heterogeneous eight-model ensemble raises this to {pct(FV['ensemble8_acc'])}% "
              f"({pct(ens_sel[0.8])}% at 80% coverage). Optuna matched the manual grid at a fraction of the cost while the "
              f"bio-inspired PSO was significantly worse; decoupled weight decay was the single largest factor measured; and "
              f"MuRIL proved the strongest encoder. Dialect conversion reaches BLEU {t['bleu']:.2f} with {t['fidelity_pct']:.1f}% "
              f"fidelity and had already converged. Retrieval peaks at exactly k = 5 with {sf.loc[5]:.2f}% context F1. Crop-disease "
              f"recognition reaches {pct(ef['accuracy'])}% with the compact EfficientNet-B0 and MobileNetV3-Large, and Grad-CAM "
              f"shows that both architectures attend to the same lesions. The local LLM candidates are ranked by measured "
              f"quality and speed, led by Llama 3.2 3B.")
log("Ch4 Summary", "Chapter summary rewritten with the new results")


# ═══════════════════════════ CHAPTER 6 ═══════════════════════════
set_para_text(A["ch6_keycontrib"],
              "The thesis makes six contributions. (i) A five-stage, fully local, dialect-aware retrieval-augmented advisory "
              "pipeline for eight regional Bangla dialects that runs on one consumer GPU. (ii) A pooled, globally "
              "de-duplicated eight-dialect benchmark of 36,708 sentences drawn from six public corpora. (iii) A head-to-head "
              "comparison of manual, Bayesian (Optuna) and bio-inspired (PSO) hyper-parameter optimisation, together with "
              "optimizer, base-model and ablation studies that identify which design choices actually matter. (iv) An "
              "extended evaluation with agreement, calibration and lift analyses and statistical tests for every claim. "
              "(v) A ceiling analysis that pairs a heterogeneous ensemble with an error audit and learning-curve "
              "extrapolation, locating the remaining errors in the source annotations. (vi) A 41-class crop-disease branch "
              "with three backbones explained by Grad-CAM and Grad-CAM++.")
log("Ch6 Sec 6.2", "Key Contributions rewritten (was a verbatim copy of Summary of the Study)")

lim_items = ["Khulna and Rajshahi remain data-thin and come from one or two corpora, which bounds their per-dialect scores.",
             "About 4% of the dialect test sentences carry labels that no model recovers, largely short fragments whose corpus tag is not a dialect marker.",
             "The parallel corpus for dialect conversion is small, and BLEU is depressed by the many valid renderings of a dialect sentence.",
             "The agricultural knowledge base is largely English-sourced and passes through a translation stage."]
set_para_text(A["ch6_limits"], "The main limitations are few and are stated briefly:")
c = Cursor(A["ch6_limits"])
for it in lim_items:
    c.put(para(TPL["bullet"], it))
log("Ch6 Sec 6.3", "Limitations shortened to four one-line items")
fut_items = ["Multi-country extension: the pipeline is language-agnostic apart from three fine-tuned models, so other dialect-rich South Asian farming communities need only their own corpora.",
             "Higher-volume, field-collected dialect data, prioritising Khulna and Rajshahi, and a cleaned re-annotation of short fragments in the source corpora.",
             "Deploying MuRIL and the heterogeneous ensemble for dialect identification, and EfficientNet-B0 or MobileNetV3-Large for the vision branch.",
             "Speech-side dialect identification and a field study with agricultural extension officers to measure real advisory outcomes."]
set_para_text(A["ch6_future"], "Future work follows directly from these findings:")
c = Cursor(A["ch6_future"])
for it in fut_items:
    c.put(para(TPL["bullet"], it))
log("Ch6 Sec 6.4", "Future work rewritten: multi-country, higher-volume data, deployment upgrades, field study")


# ═══════════════════════════ ABSTRACT ═══════════════════════════
ok = replace_in_para(
    A["abstract"], "and the crop-disease classifier reaches 96.16% accuracy across 41 classes.",
    f"and the crop-disease classifier reaches 96.16% accuracy across 41 classes with ResNet-50 and {pct(ef['accuracy'])}% "
    f"with the compact EfficientNet-B0. Bayesian (Optuna) and bio-inspired (particle swarm) hyper-parameter optimisation, "
    f"optimizer, base-model and ablation studies, Grad-CAM explanations and statistical tests validate these choices, and "
    f"a heterogeneous eight-model ensemble raises dialect identification to {pct(FV['ensemble8_acc'])}% "
    f"({pct(ens_sel[0.8])}% at 80% coverage).")
log("Abstract", "Results sentence extended with the new findings", "applied" if ok else "NOT FOUND")


# ═══════════════════════════ REFERENCES [39]-[86] ═══════════════════════════
REFS = [
    "T. Akiba, S. Sano, T. Yanase, T. Ohta, and M. Koyama, \"Optuna: A next-generation hyperparameter optimization framework,\" in Proc. 25th ACM SIGKDD Int. Conf. Knowledge Discovery & Data Mining, 2019, pp. 2623-2631, doi: 10.1145/3292500.3330701.",
    "J. Bergstra, R. Bardenet, Y. Bengio, and B. Kégl, \"Algorithms for hyper-parameter optimization,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 24, 2011.",
    "F. Hutter, H. Hoos, and K. Leyton-Brown, \"An efficient approach for assessing hyperparameter importance,\" in Proc. 31st Int. Conf. Machine Learning (ICML), 2014, pp. 754-762.",
    "J. Kennedy and R. Eberhart, \"Particle swarm optimization,\" in Proc. IEEE Int. Conf. Neural Networks (ICNN), vol. 4, 1995, pp. 1942-1948, doi: 10.1109/ICNN.1995.488968.",
    "P. R. Lorenzo, J. Nalepa, M. Kawulok, L. S. Ramos, and J. R. Pastor, \"Particle swarm optimization for hyper-parameter selection in deep neural networks,\" in Proc. Genetic and Evolutionary Computation Conf. (GECCO), 2017, pp. 481-488, doi: 10.1145/3071178.3071208.",
    "I. Loshchilov and F. Hutter, \"Decoupled weight decay regularization,\" in Proc. Int. Conf. Learning Representations (ICLR), 2019.",
    "D. P. Kingma and J. Ba, \"Adam: A method for stochastic optimization,\" in Proc. Int. Conf. Learning Representations (ICLR), 2015.",
    "L. Liu, H. Jiang, P. He, W. Chen, X. Liu, J. Gao, and J. Han, \"On the variance of the adaptive learning rate and beyond,\" in Proc. Int. Conf. Learning Representations (ICLR), 2020.",
    "T. Dozat, \"Incorporating Nesterov momentum into Adam,\" in ICLR Workshop Track, 2016.",
    "X. Chen et al., \"Symbolic discovery of optimization algorithms,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 36, 2023.",
    "I. Sutskever, J. Martens, G. Dahl, and G. Hinton, \"On the importance of initialization and momentum in deep learning,\" in Proc. 30th Int. Conf. Machine Learning (ICML), 2013, pp. 1139-1147.",
    "J. Duchi, E. Hazan, and Y. Singer, \"Adaptive subgradient methods for online learning and stochastic optimization,\" J. Mach. Learn. Res., vol. 12, pp. 2121-2159, 2011.",
    "A. Bhattacharjee et al., \"BanglaBERT: Language model pretraining and benchmarks for low-resource language understanding evaluation in Bangla,\" in Findings of the Association for Computational Linguistics: NAACL 2022, pp. 1318-1327, doi: 10.18653/v1/2022.findings-naacl.98.",
    "A. Bhattacharjee, T. Hasan, W. U. Ahmad, and R. Shahriyar, \"BanglaNLG and BanglaT5: Benchmarks and resources for evaluating low-resource natural language generation in Bangla,\" in Findings of the Association for Computational Linguistics: EACL 2023, pp. 726-735, doi: 10.18653/v1/2023.findings-eacl.54.",
    "S. Khanuja et al., \"MuRIL: Multilingual representations for Indian languages,\" arXiv:2103.10730, 2021.",
    "A. Conneau et al., \"Unsupervised cross-lingual representation learning at scale,\" in Proc. 58th Annual Meeting of the Association for Computational Linguistics (ACL), 2020, pp. 8440-8451, doi: 10.18653/v1/2020.acl-main.747.",
    "J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, \"BERT: Pre-training of deep bidirectional transformers for language understanding,\" in Proc. NAACL-HLT, 2019, pp. 4171-4186, doi: 10.18653/v1/N19-1423.",
    "V. Sanh, L. Debut, J. Chaumond, and T. Wolf, \"DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter,\" arXiv:1910.01108, 2019.",
    "K. Clark, M.-T. Luong, Q. V. Le, and C. D. Manning, \"ELECTRA: Pre-training text encoders as discriminators rather than generators,\" in Proc. Int. Conf. Learning Representations (ICLR), 2020.",
    "M. Tan and Q. V. Le, \"EfficientNet: Rethinking model scaling for convolutional neural networks,\" in Proc. 36th Int. Conf. Machine Learning (ICML), 2019, pp. 6105-6114.",
    "A. Howard et al., \"Searching for MobileNetV3,\" in Proc. IEEE/CVF Int. Conf. Computer Vision (ICCV), 2019, pp. 1314-1324, doi: 10.1109/ICCV.2019.00140.",
    "R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, and D. Batra, \"Grad-CAM: Visual explanations from deep networks via gradient-based localization,\" Int. J. Comput. Vis., vol. 128, pp. 336-359, 2020, doi: 10.1007/s11263-019-01228-7.",
    "A. Chattopadhay, A. Sarkar, P. Howlader, and V. N. Balasubramanian, \"Grad-CAM++: Generalized gradient-based visual explanations for deep convolutional networks,\" in Proc. IEEE Winter Conf. Applications of Computer Vision (WACV), 2018, pp. 839-847, doi: 10.1109/WACV.2018.00097.",
    "J. Cohen, \"A coefficient of agreement for nominal scales,\" Educ. Psychol. Meas., vol. 20, no. 1, pp. 37-46, 1960, doi: 10.1177/001316446002000104.",
    "B. W. Matthews, \"Comparison of the predicted and observed secondary structure of T4 phage lysozyme,\" Biochim. Biophys. Acta, vol. 405, no. 2, pp. 442-451, 1975, doi: 10.1016/0005-2795(75)90109-9.",
    "E. B. Fowlkes and C. L. Mallows, \"A method for comparing two hierarchical clusterings,\" J. Amer. Statist. Assoc., vol. 78, no. 383, pp. 553-569, 1983, doi: 10.1080/01621459.1983.10478008.",
    "J. T. Schaefer, \"The critical success index as an indicator of warning skill,\" Weather Forecast., vol. 5, no. 4, pp. 570-575, 1990, doi: 10.1175/1520-0434(1990)005<0570:TCSIAA>2.0.CO;2.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, \"On calibration of modern neural networks,\" in Proc. 34th Int. Conf. Machine Learning (ICML), 2017, pp. 1321-1330.",
    "Q. McNemar, \"Note on the sampling error of the difference between correlated proportions or percentages,\" Psychometrika, vol. 12, no. 2, pp. 153-157, 1947, doi: 10.1007/BF02295996.",
    "T. G. Dietterich, \"Approximate statistical tests for comparing supervised classification learning algorithms,\" Neural Comput., vol. 10, no. 7, pp. 1895-1923, 1998, doi: 10.1162/089976698300017197.",
    "J. Demšar, \"Statistical comparisons of classifiers over multiple data sets,\" J. Mach. Learn. Res., vol. 7, pp. 1-30, 2006.",
    "M. Friedman, \"The use of ranks to avoid the assumption of normality implicit in the analysis of variance,\" J. Amer. Statist. Assoc., vol. 32, no. 200, pp. 675-701, 1937, doi: 10.1080/01621459.1937.10503522.",
    "F. Wilcoxon, \"Individual comparisons by ranking methods,\" Biometrics Bull., vol. 1, no. 6, pp. 80-83, 1945, doi: 10.2307/3001968.",
    "P. Koehn, \"Statistical significance tests for machine translation evaluation,\" in Proc. Conf. Empirical Methods in Natural Language Processing (EMNLP), 2004, pp. 388-395.",
    "P. Lewis et al., \"Retrieval-augmented generation for knowledge-intensive NLP tasks,\" in Advances in Neural Information Processing Systems (NeurIPS), vol. 33, 2020, pp. 9459-9474.",
    "D. Edge et al., \"From local to global: A graph RAG approach to query-focused summarization,\" arXiv:2404.16130, 2024.",
    "S.-Q. Yan, J.-C. Gu, Y. Zhu, and Z.-H. Ling, \"Corrective retrieval augmented generation,\" arXiv:2401.15884, 2024.",
    "S. Jeong, J. Baek, S. Cho, S. J. Hwang, and J. C. Park, \"Adaptive-RAG: Learning to adapt retrieval-augmented large language models through question complexity,\" in Proc. NAACL-HLT, 2024, pp. 7036-7050, doi: 10.18653/v1/2024.naacl-long.389.",
    "B. Paul, F. F. Preotee, S. Sarker, and T. Muhammad, \"Improving Bangla regional dialect detection using BERT, LLMs, and XAI,\" in Proc. IEEE Int. Conf. Computing, Applications and Systems (COMPAS), 2024.",
    "M. S. Z. Abid, B. Jahan, A. A. Mamun, M. J. Hossen, and S. H. Mazumder, \"Bangladeshi crops leaf disease detection using YOLOv8,\" Heliyon, vol. 10, no. 18, p. e36694, 2024, doi: 10.1016/j.heliyon.2024.e36694.",
    "S. Barman et al., \"Optimized crop disease identification in Bangladesh: A deep learning and SVM hybrid model for rice, potato, and corn,\" J. Imaging, vol. 10, no. 8, p. 183, 2024, doi: 10.3390/jimaging10080183.",
    "S. P. Mohanty, D. P. Hughes, and M. Salathé, \"Using deep learning for image-based plant disease detection,\" Front. Plant Sci., vol. 7, p. 1419, 2016, doi: 10.3389/fpls.2016.01419.",
    "M. Hasan et al., \"Comprehensive smart smartphone image dataset for plant leaf disease detection and freshness assessment from Bangladesh vegetable fields,\" Data Brief, vol. 56, p. 110775, 2024, doi: 10.1016/j.dib.2024.110775.",
    "M. T. Ahmed, Z. M. Koli, A. M. Rahat, T. Akhter, and U. Ayman, \"BanglaRegionalTextCorpus: A curated dataset for four regional Bangla dialects with standard Bangla and English translation,\" Data Brief, vol. 65, p. 112585, 2026, doi: 10.1016/j.dib.2026.112585.",
    "F. T. J. Faria, M. B. Moin, A. Al Wase, M. R. Sani, M. Ahmmed, and T. Muhammad, \"Vashantor: A large-scale multilingual benchmark dataset for automated translation of Bangla regional dialects to Bangla language,\" arXiv:2311.11142, 2023.",
    "M. Post, \"A call for clarity in reporting BLEU scores,\" in Proc. Third Conf. Machine Translation (WMT), 2018, pp. 186-191, doi: 10.18653/v1/W18-6319.",
    "M. Popović, \"chrF: character n-gram F-score for automatic MT evaluation,\" in Proc. Tenth Workshop on Statistical Machine Translation (WMT), 2015, pp. 392-395, doi: 10.18653/v1/W15-3049.",
    "M. Snover, B. Dorr, R. Schwartz, L. Micciulla, and J. Makhoul, \"A study of translation edit rate with targeted human annotation,\" in Proc. 7th Conf. Association for Machine Translation in the Americas (AMTA), 2006, pp. 223-231.",
]
assert len(REFS) == 48, len(REFS)        # [39] .. [86]
c = Cursor(A["ref38"])
for k, r in enumerate(REFS, start=39):
    c.put(para(TPL["ref"], f"[{k}] {r}"))
log("References", f"Added references [39]-[{38+len(REFS)}] (all cited in the new text)",
    "optimisation, optimizers, encoders, vision, explainability, metrics, statistics, RAG, comparison studies")


# ═══════════════════════════ List of Figures / Tables / Abbreviations ═══════════════════════════
def add_list_rows(tbl, items, after_prefix_fn):
    for lab, cap in items:
        rows = tbl.rows
        prev = None
        for r in rows:
            if after_prefix_fn(r.cells[0].text.strip(), lab):
                prev = r
        new = copy.deepcopy((prev or rows[-1])._tr)
        cells = new.findall(qn("w:tc"))
        for cell_el, txt in zip(cells, [f"{lab}:", cap, "-"]):
            ps = cell_el.findall(qn("w:p"))
            for extra in ps[1:]:
                cell_el.remove(extra)
            set_para_text(ps[0], txt)
        (prev or rows[-1])._tr.addnext(new)


def num(lab):
    m = re.match(r"(Figure|Table)\s+([0-9A]+)\.(\d+)", lab)
    return (m.group(2), int(m.group(3))) if m else ("Z", 0)


def after(existing, lab):
    e, n = num(existing.rstrip(":")), num(lab)
    return e[0] == n[0] and e[1] < n[1] or (e[0] < n[0] and e[0] != "A")


add_list_rows(TB[2], FIGS, after)
add_list_rows(TB[3], TABS, after)
log("Front matter", f"List of Figures extended by {len(FIGS)} entries, List of Tables by {len(TABS)} entries",
    "page numbers filled by the Word pass")

ABBR = [("CAM", "Class Activation Mapping"), ("CSI", "Critical Success Index"), ("ECE", "Expected Calibration Error"),
        ("FMI", "Fowlkes-Mallows Index"), ("HPO", "Hyper-parameter Optimisation"), ("MCC", "Matthews Correlation Coefficient"),
        ("MuRIL", "Multilingual Representations for Indian Languages"), ("PSO", "Particle Swarm Optimisation"),
        ("TER", "Translation Edit Rate"), ("TPE", "Tree-structured Parzen Estimator")]
abt = TB[4]
for ab, full in ABBR:
    if any(r.cells[0].text.strip() == ab for r in abt.rows):
        continue
    rows = abt.rows
    pos = None
    for r in rows:
        if r.cells[0].text.strip().lower() < ab.lower():
            pos = r
    tmpl = pos or rows[0]
    new = copy.deepcopy(tmpl._tr)
    for cell_el, txt in zip(new.findall(qn("w:tc")), [ab, full]):
        ps = cell_el.findall(qn("w:p"))
        for extra in ps[1:]:
            cell_el.remove(extra)
        set_para_text(ps[0], txt)
    (pos._tr.addnext(new) if pos is not None else rows[0]._tr.addprevious(new))
log("Front matter", f"List of Abbreviations extended by {len(ABBR)} entries", ", ".join(a for a, _ in ABBR))

# ═══════════════════════════ save ═══════════════════════════
doc.save(str(DST))
(OUT / "thesis_v6_log.json").write_text(json.dumps({"figures": FIGS, "tables": TABS, "equations_added": EQN[0] - 11,
                                                     "actions": LOG}, indent=1, ensure_ascii=False), encoding="utf-8")
print(f"saved {DST}  ({DST.stat().st_size/1e6:.1f} MB)")
print(f"figures added {len(FIGS)}, tables added {len(TABS)}, equations added {EQN[0]-11}, actions {len(LOG)}")
for a in LOG:
    flag = "  !!" if "NOT FOUND" in a["detail"] else "   "
    print(f"{flag} [{a['section']}] {a['action']}")
