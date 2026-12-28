"""
Word (COM) pass over G24_Thesis_Report V6.docx:

  step "pages" : update the TOC field, read the real page of every figure/table
                 caption (incl. captions inside text boxes), save, and write
                 outputs/kbs/thesis_v6_pages.json
  step "fill"  : (python-docx) write those page numbers into the List of
                 Figures / List of Tables tables
  step "pdf"   : export a PDF for visual review, read-only, never saving the docx

Late-bound COM gotchas (from earlier work on this thesis): positional args only,
DisplayAlerts = 0 so Quit() never raises a modal dialog, and always Quit.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCX = Path(r"F:/Thesis work/v5/G24_Thesis_Report V6.docx")
PDF = DOCX.with_suffix(".pdf")
PAGES = ROOT / "outputs" / "kbs" / "thesis_v6_pages.json"
CAP = re.compile(r"^\s*(Figure|Table)\s+([0-9A]+\.\d+)\s*:")
step = sys.argv[1]


def word():
    import win32com.client
    w = win32com.client.DispatchEx("Word.Application")
    w.Visible = False
    w.DisplayAlerts = 0
    return w


if step == "pages":
    w = word()
    try:
        d = w.Documents.Open(str(DOCX), False, False, False)
        toc_before = toc_after = None
        if d.TablesOfContents.Count >= 1:
            toc = d.TablesOfContents(1)
            toc_before = toc.Range.Paragraphs.Count
            toc.Update()
            toc_after = d.TablesOfContents(1).Range.Paragraphs.Count
            print(f"TOC entries {toc_before} -> {toc_after}")
            if toc_after - toc_before > 20:
                raise SystemExit("TOC grew suspiciously; aborting without saving")
        pages = {}
        for p in d.Paragraphs:
            t = p.Range.Text
            m = CAP.match(t)
            if not m or p.Range.Information(12):          # 12 = wdWithInTable (skip the list tables)
                continue
            lab = f"{m.group(1)} {m.group(2)}"
            pages.setdefault(lab, p.Range.Information(3))  # 3 = wdActiveEndPageNumber
        for sh in d.Shapes:                                  # captions living in text boxes
            try:
                if sh.TextFrame.HasText:
                    m = CAP.match(sh.TextFrame.TextRange.Text)
                    if m:
                        pages.setdefault(f"{m.group(1)} {m.group(2)}", sh.Anchor.Information(3))
            except Exception:
                pass
        total = d.ComputeStatistics(2)                      # 2 = wdStatisticPages
        d.Save()
        d.Close(0)
        PAGES.write_text(json.dumps({"pages": pages, "total_pages": total, "toc_before": toc_before,
                                     "toc_after": toc_after}, indent=1), encoding="utf-8")
        print(f"captions located: {len(pages)}   total pages: {total}")
    finally:
        w.Quit()

elif step == "fill":
    from docx import Document
    from docx.oxml.ns import qn
    info = json.loads(PAGES.read_text(encoding="utf-8"))["pages"]
    d = Document(str(DOCX))
    missing, filled = [], 0
    for tb in (d.tables[2], d.tables[3]):
        for r in tb.rows:
            lab = r.cells[0].text.strip().rstrip(":")
            if lab not in info:
                missing.append(lab)
                continue
            cell = r.cells[-1]
            p = cell.paragraphs[0]
            runs = p.runs
            if runs:
                runs[0].text = str(info[lab])
                for extra in runs[1:]:
                    extra.text = ""
            else:
                p.add_run(str(info[lab]))
            filled += 1
    d.save(str(DOCX))
    print(f"page numbers filled: {filled}   unresolved: {missing}")

elif step == "pdf":
    w = word()
    try:
        d = w.Documents.Open(str(DOCX), False, True, False)  # read-only
        d.SaveAs2(str(PDF), 17)                               # 17 = wdFormatPDF
        d.Close(0)
        print("pdf ->", PDF)
    finally:
        w.Quit()
