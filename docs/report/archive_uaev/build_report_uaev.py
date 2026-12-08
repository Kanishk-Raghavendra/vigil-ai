"""Builds the Capstone Phase-3 project report (.docx) following the PES report guidelines.

  python docs/report/build_report.py docs/report/VIGIL_Capstone_Report.docx

Layout per the guidelines: A4, 2 cm margins, Times New Roman 12 pt body at 1.5 line spacing, justified;
chapter number + title centred (18 pt), sections 16 pt, subsections 14 pt (Bookman Old Style);
figures and tables numbered chapter-wise; header (project title left, PES logo right) and footer
(department | semester | page number) from the Introduction onwards; no header on a chapter's first page.
All result tables are read from docs/uaev_results (the experiment outputs).
"""

import csv
import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK, WD_TAB_ALIGNMENT, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor, Twips

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "docs" / "report" / "figures"
RES = ROOT / "docs" / "uaev_results"
LOGO = FIG / "logos" / "Page_1-2_image1.png"

TITLE = "VIGIL: Uncertainty-Aware False-Alarm Filtering for Edge CCTV Detectors in Real Bad Weather"
HEADER_TITLE = "VIGIL – Uncertainty-Aware False-Alarm Filtering for Edge CCTV"
TEAM = [("Keshav JK", "PES1UG23CS298"), ("D Karthikeyan", "PES1UG23AM139"),
        ("Hariraam K", "PES1UG23AM129"), ("Kanishk Raghavendra", "PES1UG23AM135")]
GUIDE = "Dr. Mohammad Asif Raibag"
GUIDE_DESIG = "Designation"  # TODO(team): fill in the guide's designation
PERIOD = "August – Dec, 2026"
BODY = "Times New Roman"
HEAD = "Bookman Old Style"

# ----------------------------------------------------------------------------- data

M = json.loads((RES / "metrics.json").read_text())
STUDY = json.loads((RES / "real" / "study.json").read_text())
AAU = json.loads((RES / "real" / "aau_rainsnow_clean.json").read_text())
PAPER = json.loads((RES / "paper" / "paper_study.json").read_text())
UNSEEN = list(csv.DictReader(open(RES / "unseen_corruption.csv")))
PERCOND = list(csv.DictReader(open(RES / "per_condition.csv")))
MAIN_OP = M["operating_points"]["Main result: same recall as stock YOLO"]
LAT = M["latency_ms"]


def pct(x, d=1, sign=False):
    s = f"{100 * x:+.{d}f}%" if sign else f"{100 * x:.{d}f}%"
    return s.replace("-", "−")


def ci(c):
    return f"[{pct(c[0], sign=True)}, {pct(c[1], sign=True)}]"


# ----------------------------------------------------------------------------- docx helpers

doc = Document()
_fig_no, _tab_no, _eq_no, _alg_no = {}, {}, {}, {}
CUR_CH = [0]
# entries for the template-style contents tables: filled while the chapters are built
ENTRIES = {"toc": [], "fig": [], "tab": []}
TOC_PAGES_FILE = Path(__file__).resolve().parent / "toc_pages.json"


def set_cell_shading(cell, hex_fill):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tcPr.append(shd)


def para_border(p, side="bottom", sz=6, color="000000"):
    pPr = p._p.get_or_add_pPr()
    bdr = pPr.find(qn("w:pBdr"))
    if bdr is None:
        bdr = OxmlElement("w:pBdr")
        pPr.append(bdr)
    el = OxmlElement(f"w:{side}")
    el.set(qn("w:val"), "single")
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "1")
    el.set(qn("w:color"), color)
    bdr.append(el)


def add_field(run, instr, placeholder=""):
    f1 = OxmlElement("w:fldChar")
    f1.set(qn("w:fldCharType"), "begin")
    it = OxmlElement("w:instrText")
    it.set(qn("xml:space"), "preserve")
    it.text = instr
    f2 = OxmlElement("w:fldChar")
    f2.set(qn("w:fldCharType"), "separate")
    t = OxmlElement("w:t")
    t.text = placeholder
    f3 = OxmlElement("w:fldChar")
    f3.set(qn("w:fldCharType"), "end")
    for el in (f1, it, f2, t, f3):
        run._r.append(el)


def no_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        el = OxmlElement(f"w:{side}")
        el.set(qn("w:val"), "nil")
        borders.append(el)
    tblPr.append(borders)


def setup_styles():
    st = doc.styles
    normal = st["Normal"]
    normal.font.name = BODY
    normal.font.size = Pt(12)
    normal.element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    pf = normal.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(6)
    for name, size, align in (("Heading 1", 18, WD_ALIGN_PARAGRAPH.CENTER), ("Heading 2", 16, WD_ALIGN_PARAGRAPH.LEFT),
                              ("Heading 3", 14, WD_ALIGN_PARAGRAPH.LEFT)):
        s = st[name]
        s.font.name = HEAD
        rf = s.element.rPr.rFonts
        for att in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(att)) is not None:
                del rf.attrib[qn(att)]  # theme fonts would override Bookman Old Style
        rf.set(qn("w:ascii"), HEAD)
        rf.set(qn("w:hAnsi"), HEAD)
        rf.set(qn("w:cs"), HEAD)
        s.font.size = Pt(size)
        s.font.bold = True
        s.font.italic = False
        s.font.color.rgb = RGBColor(0, 0, 0)
        s.paragraph_format.alignment = align
        s.paragraph_format.space_before = Pt(18 if name != "Heading 1" else 6)
        s.paragraph_format.space_after = Pt(10)
        s.paragraph_format.keep_with_next = True
        s.paragraph_format.line_spacing = 1.15
    cn = st.add_style("Chapter Number", WD_STYLE_TYPE.PARAGRAPH)
    cn.base_style = st["Normal"]
    cn.font.name, cn.font.size, cn.font.bold = HEAD, Pt(18), True
    cn.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cn.paragraph_format.space_before = Pt(24)
    cn.paragraph_format.space_after = Pt(4)
    cn.paragraph_format.keep_with_next = True
    for nm in ("Figure Caption", "Table Caption", "Algorithm Caption"):
        c = st.add_style(nm, WD_STYLE_TYPE.PARAGRAPH)
        c.base_style = st["Normal"]
        c.font.size, c.font.bold = Pt(11), True
        c.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.line_spacing = 1.15
        c.paragraph_format.space_before = Pt(4)
        c.paragraph_format.space_after = Pt(12)
    st["Table Caption"].paragraph_format.keep_with_next = True
    st["Algorithm Caption"].paragraph_format.keep_with_next = True
    code = st.add_style("Code Block", WD_STYLE_TYPE.PARAGRAPH)
    code.base_style = st["Normal"]
    code.font.name, code.font.size = "Courier New", Pt(9.5)
    code.paragraph_format.line_spacing = 1.0
    code.paragraph_format.space_after = Pt(0)
    code.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    cell = st.add_style("Cell", WD_STYLE_TYPE.PARAGRAPH)
    cell.base_style = st["Normal"]
    cell.font.size = Pt(10.5)
    cell.paragraph_format.line_spacing = 1.0
    cell.paragraph_format.space_after = Pt(0)
    cell.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for nm in ("List Bullet", "List Number"):
        st[nm].font.name = BODY
        st[nm].font.size = Pt(12)
        st[nm].paragraph_format.line_spacing = 1.5
        st[nm].paragraph_format.space_after = Pt(3)
    toc_s = [s for s in st if s.name.lower().startswith("toc")]
    for i in (1, 2, 3):
        try:
            s = st[f"TOC {i}"] if f"TOC {i}" in [x.name for x in st] else st.add_style(f"TOC {i}", WD_STYLE_TYPE.PARAGRAPH)
            s.font.name, s.font.size = BODY, Pt(12)
            s.paragraph_format.line_spacing = 1.15
        except Exception:
            pass


def P(text="", style=None, align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False, italic=False, size=None, space_after=None,
      font=None):
    p = doc.add_paragraph(style=style)
    if style is None:
        p.alignment = align
    if text:
        _rich(p, text, bold=bold, italic=italic, size=size, font=font)
    if space_after is not None:
        p.paragraph_format.space_after = Pt(space_after)
    return p


def _rich(p, text, bold=False, italic=False, size=None, font=None):
    """Supports **bold** spans inside text."""
    parts = text.split("**")
    for i, part in enumerate(parts):
        if not part:
            continue
        r = p.add_run(part)
        r.bold = bold or (i % 2 == 1)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        if font:
            r.font.name = font
    return p


def bullets(items, numbered=False):
    for it in items:
        p = doc.add_paragraph(style="List Number" if numbered else "List Bullet")
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        _rich(p, it)


def H2(t):
    if isinstance(CUR_CH[0], int):
        ENTRIES["toc"][-1][3].append(t)
    return doc.add_paragraph(t, style="Heading 2")


def H3(t):
    return doc.add_paragraph(t, style="Heading 3")


def figure(path, caption, width_in=6.3):
    ch = CUR_CH[0]
    _fig_no[ch] = _fig_no.get(ch, 0) + 1
    num = f"{ch}.{_fig_no[ch]}" if isinstance(ch, int) else f"{ch}.{_fig_no[ch]}"
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.line_spacing = 1.0
    p.add_run().add_picture(str(path), width=Inches(width_in))
    doc.add_paragraph(f"Figure {num}: {caption}", style="Figure Caption")
    ENTRIES["fig"].append((num, caption))
    return num


def table(rows, widths, caption, header=True, font_size=10.5, bold_first_col=False, align_right_cols=()):
    ch = CUR_CH[0]
    _tab_no[ch] = _tab_no.get(ch, 0) + 1
    num = f"{ch}.{_tab_no[ch]}"
    doc.add_paragraph(f"Table {num}: {caption}", style="Table Caption")
    ENTRIES["tab"].append((num, caption))
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)  # grid widths: Word lays the table out from these
    for i, row in enumerate(rows):
        tr = t.rows[i]
        trPr = tr._tr.get_or_add_trPr()
        cant = OxmlElement("w:cantSplit")
        trPr.append(cant)
        if i == 0 and header:
            th = OxmlElement("w:tblHeader")
            trPr.append(th)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            cell.text = ""
            p = cell.paragraphs[0]
            p.style = doc.styles["Cell"]
            if j in align_right_cols and i > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size = Pt(font_size)
            r.bold = (i == 0 and header) or (bold_first_col and j == 0)
            if i == 0 and header:
                set_cell_shading(cell, "D9D9D9")
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return num


def equation(expr, label=True):
    ch = CUR_CH[0]
    _eq_no[ch] = _eq_no.get(ch, 0) + 1
    num = f"{ch}.{_eq_no[ch]}"
    p = doc.add_paragraph()
    p.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(17), WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run("\t" + expr)
    r.italic = True
    r.font.name = "Cambria Math"
    if label:
        p.add_run(f"\t({num})")
    return num


def algorithm(title, lines):
    ch = CUR_CH[0]
    _alg_no[ch] = _alg_no.get(ch, 0) + 1
    num = f"{ch}.{_alg_no[ch]}"
    doc.add_paragraph(f"Algorithm {num}: {title}", style="Algorithm Caption")
    t = doc.add_table(rows=1, cols=1)
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.cell(0, 0)
    cell.width = Inches(6.3)
    set_cell_shading(cell, "F4F5F7")
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    cell.text = ""
    first = True
    for ln in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.style = doc.styles["Code Block"]
        p.add_run(ln)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)
    return num


def page_break():
    doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)


# ----------------------------------------------------------------------------- page furniture

def set_page(section):
    section.page_width, section.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(section, side, Cm(2.0))
    section.header_distance = Cm(1.0)
    section.footer_distance = Cm(1.0)


def _footer_into(footer):
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.text = ""
    para_border(p, "bottom", 8)
    p.paragraph_format.space_after = Pt(2)
    t = footer.add_table(rows=1, cols=3, width=Cm(17))
    no_table_borders(t)
    texts = ["Dept. of CSE(AI&ML)", PERIOD, None]
    aligns = [WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.RIGHT]
    for j in range(3):
        c = t.cell(0, j)
        c.width = Cm(17 / 3)
        cp = c.paragraphs[0]
        cp.alignment = aligns[j]
        cp.paragraph_format.line_spacing = 1.0
        cp.paragraph_format.space_after = Pt(0)
        r = cp.add_run()
        r.font.size = Pt(10.5)
        if texts[j] is None:
            r.add_text("Page ")
            r2 = cp.add_run()
            r2.font.size = Pt(10.5)
            add_field(r2, "PAGE", "1")
        else:
            r.add_text(texts[j])


def _header_into(header):
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.text = ""
    p.paragraph_format.tab_stops.add_tab_stop(Cm(17), WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.line_spacing = 1.0
    r = p.add_run(HEADER_TITLE)
    r.font.size = Pt(10.5)
    r.italic = True
    p.add_run("\t").add_picture(str(LOGO), height=Cm(1.0))
    para_border(p, "bottom", 8)


def chapter_section(first=False):
    sec = doc.add_section(WD_SECTION.NEW_PAGE)
    set_page(sec)
    if first:
        sec.different_first_page_header_footer = True
        _header_into(sec.header)
        _footer_into(sec.footer)
        sec.first_page_header.is_linked_to_previous = False
        sec.first_page_header.paragraphs[0].text = ""
        _footer_into(sec.first_page_footer)
        pg = OxmlElement("w:pgNumType")
        pg.set(qn("w:start"), "1")
        sec._sectPr.append(pg)
    else:
        sec.different_first_page_header_footer = True
        # add_section copies the previous sectPr: drop the inherited "restart at 1" so numbering continues
        for el in sec._sectPr.findall(qn("w:pgNumType")):
            sec._sectPr.remove(el)
    return sec


def chapter(num, title):
    chapter_section(first=(num == 1))
    CUR_CH[0] = num
    ENTRIES["toc"].append(("ch", num, title.upper(), []))
    doc.add_paragraph(f"CHAPTER {num}", style="Chapter Number")
    doc.add_paragraph(title.upper(), style="Heading 1")


def unnumbered_chapter(title, key):
    chapter_section()
    CUR_CH[0] = key
    ENTRIES["toc"].append(("un", key, title.upper(), []))
    doc.add_paragraph(title.upper(), style="Heading 1")


# ----------------------------------------------------------------------------- front matter

def title_page():
    sec = doc.sections[0]
    set_page(sec)
    p = P(align=WD_ALIGN_PARAGRAPH.CENTER)
    p.add_run().add_picture(str(LOGO), width=Inches(2.6))
    def C(text, size, bold=True, after=4, italic=False):
        q = P(text, align=WD_ALIGN_PARAGRAPH.CENTER, bold=bold, size=size, font="Arial", italic=italic)
        q.paragraph_format.space_after = Pt(after)
        q.paragraph_format.line_spacing = 1.15
        return q
    C("", 6, after=6)
    C("Dissertation on", 16, after=10)
    C(f"“{TITLE}”", 16, after=24)
    C("Submitted in partial fulfilment of the requirements for the award of degree of", 12.5, bold=False, after=16)
    C("Bachelor of Technology", 16, after=4)
    C("in", 16, after=4)
    C("Computer Science & Engineering (AI&ML)", 16, after=18)
    C("UE23AM441A – Capstone Project Phase - 3", 14.5, after=24)
    C("Submitted by:", 12, after=8)
    team_table(font="Arial")
    C("Under the guidance of", 12, bold=False, after=4)
    g = doc.add_table(rows=1, cols=1)
    g.alignment = WD_TABLE_ALIGNMENT.CENTER
    no_table_borders(g)
    gc = g.cell(0, 0)
    for i, (txt, b) in enumerate([(GUIDE, True), (GUIDE_DESIG, False), ("PES University", False)]):
        q = gc.paragraphs[0] if i == 0 else gc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.CENTER
        q.paragraph_format.line_spacing = 1.15
        q.paragraph_format.space_after = Pt(0)
        r = q.add_run(txt)
        r.font.name, r.bold, r.font.size = "Arial", b, Pt(12)
        if txt == GUIDE_DESIG:
            r.font.highlight_color = 7  # yellow: to be filled by the team
    C("", 6, after=14)
    C(PERIOD, 12, after=30)
    C("DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING (AI&ML)", 12, after=2)
    C("FACULTY OF ENGINEERING", 12, bold=False, after=2)
    C("PES UNIVERSITY", 12, after=2)
    C("(Established under Karnataka Act No. 16 of 2013)", 10, bold=False, after=2)
    C("100ft Ring Road, Bengaluru – 560 085, Karnataka, India", 10, bold=False, after=0)
    page_break()


def team_table(font="Arial", size=12):
    t = doc.add_table(rows=len(TEAM), cols=2)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    no_table_borders(t)
    for i, (n, s) in enumerate(TEAM):
        for j, txt in enumerate((n, s)):
            c = t.cell(i, j)
            c.width = Inches(2.6)
            q = c.paragraphs[0]
            q.alignment = WD_ALIGN_PARAGRAPH.LEFT if j == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            q.paragraph_format.line_spacing = 1.15
            q.paragraph_format.space_after = Pt(0)
            r = q.add_run(txt)
            r.font.name, r.bold, r.font.size = font, True, Pt(size)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def certificate():
    p = P(align=WD_ALIGN_PARAGRAPH.CENTER)
    p.add_run().add_picture(str(LOGO), width=Inches(2.2))
    def C(text, size, bold=False, after=2):
        q = P(text, align=WD_ALIGN_PARAGRAPH.CENTER, bold=bold, size=size, font="Arial")
        q.paragraph_format.space_after = Pt(after)
        q.paragraph_format.line_spacing = 1.15
        return q
    C("(Established under Karnataka Act No. 16 of 2013)", 8)
    C("100ft Ring Road, Bengaluru – 560 085, Karnataka, India", 10)
    C("FACULTY OF ENGINEERING", 12, True, after=14)
    C("CERTIFICATE", 20, True, after=10)
    C("This is to certify that the dissertation entitled", 12, after=6)
    C(f"‘{TITLE}’", 14, True, after=6)
    C("is a bonafide work carried out by", 12, after=6)
    team_table(size=11)
    q = P("in partial fulfilment for the completion of seventh semester Capstone Project Phase - 3 (UE23AM441A) in the "
          "Program of Study - Bachelor of Technology in Computer Science and Engineering (AI&ML) under rules and "
          "regulations of PES University, Bengaluru during the period August – December, 2026. It is certified that all "
          "corrections / suggestions indicated for internal assessment have been incorporated in the report. The "
          "dissertation has been approved as it satisfies the 7th semester academic requirements in respect of project "
          "work.", size=10, font="Arial")
    q.paragraph_format.line_spacing = 1.15
    P("", space_after=18)
    sig = doc.add_table(rows=1, cols=3)
    sig.alignment = WD_TABLE_ALIGNMENT.CENTER
    no_table_borders(sig)
    for j, lines in enumerate([("Signature", GUIDE, GUIDE_DESIG), ("Signature", "Dr. Jayashree R", "Chairperson"),
                               ("Signature", "Dr. Sridhar K S", "Registrar")]):
        c = sig.cell(0, j)
        c.width = Inches(2.2)
        for i, txt in enumerate(lines):
            q = c.paragraphs[0] if i == 0 else c.add_paragraph()
            q.alignment = WD_ALIGN_PARAGRAPH.CENTER
            q.paragraph_format.line_spacing = 1.15
            q.paragraph_format.space_after = Pt(0)
            r = q.add_run(txt)
            r.font.name, r.font.size, r.bold = "Arial", Pt(10), i == 1
            if txt == GUIDE_DESIG:
                r.font.highlight_color = 7
    P("", space_after=18)
    P("External Viva", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=10, font="Arial")
    ev = doc.add_table(rows=3, cols=2)
    ev.style = doc.styles["Table Grid"]
    ev.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, (a, b) in enumerate([("Name of the Examiners", "Signature with Date"), ("1.", ""), ("2.", "")]):
        for j, txt in enumerate((a, b)):
            c = ev.cell(i, j)
            c.width = Inches(3.0)
            q = c.paragraphs[0]
            q.paragraph_format.line_spacing = 1.6
            r = q.add_run(txt)
            r.font.name, r.font.size, r.bold = "Arial", Pt(10), i == 0
    page_break()


def declaration():
    P("DECLARATION", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=16, space_after=18)
    P(f"We hereby declare that the Capstone Project Phase - 3 entitled “{TITLE}” has been carried out by us under the "
      f"guidance of {GUIDE}, {GUIDE_DESIG}, and submitted in partial fulfilment of the course requirements for the award "
      "of degree of Bachelor of Technology in Computer Science and Engineering (AI&ML) of PES University, Bengaluru "
      "during the academic semester August – December, 2026. The matter embodied in this report has not been submitted "
      "to any other university or institution for the award of any degree.", size=13)
    P("", space_after=24)
    t = doc.add_table(rows=len(TEAM), cols=3)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    no_table_borders(t)
    for i, (n, s) in enumerate(TEAM):
        for j, txt in enumerate((s, n, "____________________")):
            c = t.cell(i, j)
            c.width = Inches(2.1)
            q = c.paragraphs[0]
            q.paragraph_format.line_spacing = 2.0
            q.add_run(txt).bold = j < 2
    page_break()


def acknowledgement():
    P("ACKNOWLEDGEMENT", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=16, space_after=18)
    paras = [
        f"We would like to express our gratitude to {GUIDE}, Department of Computer Science and Engineering (AI&ML), "
        "PES University, for the continuous guidance, assistance, and encouragement throughout the development of this "
        "UE23AM441A - Capstone Project Phase – 3.",
        "We are deeply grateful to Prof. Jawahar Doreswamy, Chancellor – PES University, and Dr. Suryaprasad J, "
        "Vice-Chancellor, PES University, for providing us various opportunities and enlightenment every step of the way.",
        "We would like to thank Dr. Sridhar K S, Registrar, PES University, for his help. We take this opportunity to "
        "thank Dr. Jayashree R, Chairperson, Department of Computer Science and Engineering (AI&ML), PES University, for "
        "all the knowledge and support we have received from the department.",
        "We are grateful to the project coordinator, Dr. Chetana Srinivas, for organizing, managing, and helping with "
        "the entire process.",
        "Finally, this project could not have been completed without the continual support and encouragement we have "
        "received from our families and friends.",
    ]
    for t in paras:
        P(t)
    page_break()


ABSTRACT = [
    "Small detectors running on CCTV cameras raise many wrong alerts in rain, snow, darkness or compressed video, and "
    "operators soon stop trusting them. We built VIGIL, a light filter placed after an unmodified YOLO detector that "
    "decides which detections should become alerts. It uses a logistic model over image quality measured against the "
    "camera's normal behaviour, recent tracking history and box cues, constrained so that poorer image quality can "
    "never raise trust. It adds about 7 ms of CPU time per frame and explains every alert it holds back.",
    "With synthetic degradations of VIRAT footage the filter removed 37.5% of false alarms without losing real "
    "detections, but this gain vanished on real rain and snow. Trained on real footage (AAU RainSnow, MOT17), it "
    "removed 25–45% of false alarms on unseen intersections and was the only method tested that never did worse on a "
    "new dataset.",
]


def abstract():
    P("ABSTRACT", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=16, space_after=18)
    for t in ABSTRACT:
        P(t)
    page_break()


def toc_page(title, brk=True):
    """Title + placeholder; the template-style table is inserted here once the chapters exist."""
    P(title, align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=16, space_after=12)
    marker = doc.add_paragraph()
    if brk:
        page_break()
    return marker


def _load_pages():
    try:
        return json.loads(TOC_PAGES_FILE.read_text())
    except Exception:
        return {}


def _pg(pages, key):
    n = pages.get(key)
    return f"{int(n):02d}" if n else ""


def _cell_par(cell, text, bold=False, align=None, indent=0, first=True, spacing=1.0, after=0):
    par = cell.paragraphs[0] if first else cell.add_paragraph()
    par.paragraph_format.line_spacing = spacing
    par.paragraph_format.space_after = Pt(after)
    par.paragraph_format.space_before = Pt(0)
    par.alignment = align if align is not None else WD_ALIGN_PARAGRAPH.LEFT
    if indent:
        par.paragraph_format.left_indent = Twips(indent)
    if text:
        r = par.add_run(text)
        r.bold = bold
        r.font.size = Pt(12)
        r.font.name = BODY
    return par


def _contents_table(marker, head1, widths, rows):
    """Borderless 3-column table like the PES template (Page 3-8): No. | Title | Page No."""
    t = doc.add_table(rows=1 + len(rows), cols=3)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    mar = OxmlElement("w:tblCellMar")
    for side in ("top", "left", "bottom", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "55")
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)
    for j, w in enumerate(widths):
        t.columns[j].width = Twips(w)
        for c in t.columns[j].cells:
            c.width = Twips(w)
    for j, h in enumerate((head1, "Title", "Page No.")):
        _cell_par(t.cell(0, j), h, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER, spacing=1.5)
    for i, fill in enumerate(rows, start=1):
        fill(t.rows[i])
    marker._p.addprevious(t._tbl)
    marker._p.getparent().remove(marker._p)


def fill_contents(m_toc, m_fig, m_tab):
    pages = _load_pages()
    C = WD_ALIGN_PARAGRAPH.CENTER

    def ch_row(e):
        kind, key, title, secs = e
        def f(row):
            if kind == "ch":
                _cell_par(row.cells[0], f"{key}.", bold=True, align=C, spacing=1.5)
                cell = row.cells[1]
            else:
                cell = row.cells[0].merge(row.cells[1])
            _cell_par(cell, title, bold=True, spacing=1.5)
            for sct in secs:
                _cell_par(cell, sct, indent=720, first=False, spacing=1.5)
            _cell_par(row.cells[2], _pg(pages, f"{kind}:{key}"), bold=True, align=C, spacing=1.5)
        return f

    def item_row(prefix):
        def make(e):
            num, cap = e
            def f(row):
                _cell_par(row.cells[0], num, align=C, after=6)
                _cell_par(row.cells[1], cap, after=6)
                _cell_par(row.cells[2], _pg(pages, f"{prefix}:{num}"), align=C, after=6)
            return f
        return make

    _contents_table(m_toc, "Chapter No.", (1410, 7255, 1091), [ch_row(e) for e in ENTRIES["toc"]])
    _contents_table(m_fig, "Figure No.", (1431, 7186, 1139), [item_row("fig")(e) for e in ENTRIES["fig"]])
    _contents_table(m_tab, "Table No.", (1431, 7186, 1139), [item_row("tab")(e) for e in ENTRIES["tab"]])


# ----------------------------------------------------------------------------- chapters

def ch1():
    chapter(1, "Introduction")
    H2("1.1 Background")
    P("Most CCTV systems no longer just record video for someone to watch later. A small object detector, very often a "
      "member of the YOLO family, now runs on or beside each camera and flags people and vehicles as they appear. "
      "Doing this at the edge keeps latency low and avoids sending every frame to a central server, which also helps "
      "with bandwidth and privacy. The price is that the models have to be tiny. YOLO11n, the model we use most in "
      "this project, has about 2.6 million parameters and handles a frame in a few tens of milliseconds on a laptop GPU.")
    P("These small models learn mostly from clear daytime photographs, while an outdoor camera spends much of its life "
      "looking through rain, snow, fog, night-time noise, glare and aggressive video compression. In those conditions "
      "the detector starts reporting things that are not there, or reports the wrong thing. Figure 1.1 shows a case we "
      "ran into early on: in synthetic rain, YOLO11n decided that a row of parked cars were boats. Every such mistake "
      "can end up as an alert in front of an operator.")
    figure(FIG / "fig1_1_demo_rain.jpg", "Stock YOLO11n (left) under synthetic rain labels parked cars as “boat”; the "
                                         "proposed wrapper (right) suppresses these alerts and keeps a reason for each.",
           6.3)
    H2("1.2 Motivation")
    P("Wrong alerts are not just an annoyance. Security staff who see many of them each hour start to dismiss alerts "
      "without looking, and then a real event slips through. This is usually called alert fatigue. The two common "
      "fixes both have problems. Retraining the detector for every site and season needs labelled footage from each "
      "installation and a fresh deployment each time. Raising the confidence threshold is easy, but it throws away "
      "real detections along with the false ones.")
    P("We wanted something in between: a small component that sits after the detector, leaves the detector itself "
      "untouched, and removes false alarms while keeping the real ones. If it could also say why it rejected a "
      "detection, an operator or auditor would be able to check its decisions.")
    H2("1.3 Evolution of the Project")
    P("The project did not start in its current form. In the earlier phases, VIGIL looked at hallucinations in "
      "vision-language captions, that is, checking whether statements produced by a captioning model were actually "
      "supported by the image. For Review 2 we moved to a rule-based verifier for CCTV detections. When we audited "
      "that pipeline at the start of Phase 3, we found that some of its components were running on simulated detector "
      "output and that some reported numbers came from hard-coded tables rather than from experiments. We withdrew "
      "those results.")
    P("We then refocused the project on a question we could answer with real measurements: can a cheap, "
      "uncertainty-aware filter reduce false alarms from an edge detector, and does it still work on real bad-weather "
      "footage labelled by people? Everything reported in this document comes from code in the project repository, "
      "and Appendix B lists the commands needed to reproduce it.")
    H2("1.4 Objectives")
    P("The objectives of Phase 3 were:")
    bullets([
        "to build a wrapper that gives each detection from an unmodified detector a trust score, holds back "
        "untrustworthy detections, and records a readable reason for each one;",
        "to keep the wrapper cheap, at a few milliseconds of CPU time per frame;",
        "to create a reproducible set of synthetic degradations on real CCTV video for studying failure cases;",
        "to evaluate the wrapper on human-labelled real footage, on sites and datasets it was not trained on, against "
        "established baselines, and to report what did not work as well as what did;",
        "to provide an application that shows the wrapper running live and presents all of our results.",
    ])
    H2("1.5 Scope")
    P("We consider fixed outdoor CCTV cameras running COCO-trained YOLO detectors (YOLO11n and YOLOv8n). The wrapper only "
      "removes detections. It cannot find an object the detector missed, and it never retrains or changes the detector. "
      "Our evaluation covers road users: people, cars, trucks, buses, bicycles and motorcycles. All timing "
      "measurements were taken on an Apple M3 laptop, because we did not have access to an embedded board.")
    H2("1.6 Contributions")
    P("The main outcomes of the project are the following.")
    P("First, we designed the UAEV gate, a logistic model whose weights are restricted by sign. Cues such as sharpness "
      "or a long, stable track may only increase trust, while cues such as noise or compression artefacts may only "
      "decrease it. We added this after an unconstrained version learned the shortcut “noisy frames are more "
      "trustworthy” and failed badly on a condition it had not seen.")
    P("Second, we set up an evaluation that is hard to fool. Thresholds are chosen on training data only, results are "
      "reported on held-out sites and on a completely different dataset, threshold-free comparisons are made within each "
      "held-out site, and every headline number has a bootstrap confidence interval.")
    P("Third, the experiments produced several findings that we did not expect: a rule based only on image quality "
      "brings no improvement; results on synthetic corruptions overstate the benefit on real weather; a strong "
      "meta-classifier (MetaDetect-style) is the best method within a dataset but becomes much worse on a new one; our "
      "gate is the only method that never got worse across datasets; and most real false alarms are actually boxes "
      "on real objects rather than on empty background.")
    P("Finally, the work is packaged as a tested Python library, a FastAPI service and a React dashboard with a live "
      "side-by-side demonstration.")
    H2("1.7 Organisation of the Report")
    P("Chapter 2 states the problem formally, and Chapter 3 reviews related work. Chapter 4 lists the requirements and "
      "Chapter 5 describes the high-level and low-level design. Chapter 6 explains the method: the degradation testbed, "
      "the evidence the gate uses, the gate itself and how we evaluate it. Chapter 7 covers implementation, pseudocode "
      "and testing. Chapter 8 presents and discusses the results, and Chapter 9 concludes. Appendix A lists acronyms and "
      "Appendix B is a short user manual.")


def ch2():
    chapter(2, "Problem Statement")
    H2("2.1 Problem Statement")
    P("A fixed CCTV camera produces a stream of detections from an edge detector that we are not allowed to change. "
      "For each detection we must decide, in real time, whether it should raise an alert. The aim is to cut the false "
      "alarms caused by bad weather, low light, blur and compression, while alerting on at least as many real objects "
      "as the detector does with its default confidence threshold. The decision has to be cheap to compute, has to work "
      "on cameras and scenes that were not part of training, and has to come with a reason when a detection is held back.")
    H2("2.2 Formal Definition")
    P("Frame I_t gives a set of detections d_i = (b_i, c_i, s_i): a bounding box b_i, a class c_i and a confidence s_i. "
      "From the image, the camera's recent history and the detection itself we compute an evidence vector x_i, and from "
      "it a trust score:")
    equation("t_i = f_w(x_i) ∈ [0, 1]")
    P("A detection becomes an alert when t_i ≥ τ. If TP(τ) and FP(τ) are the numbers of true and false positives that "
      "survive the threshold, we want:")
    equation("min_{w, τ}  FP(τ)   subject to   TP(τ) ≥ TP_YOLO(s ≥ 0.25)")
    P("In words, fewer false alarms than the stock detector without losing recall. Since no labels exist once the "
      "system is deployed, τ has to be fixed using training data, and f_w has to carry over to cameras it never saw.")
    H2("2.3 Challenges")
    P("Several things make this harder than it first looks. Bad conditions damage real detections and create false ones "
      "at the same time: rain blurs a real car just as much as it creates a spurious box, so image quality on its own "
      "cannot tell the two apart. Cameras also differ a great deal in resolution, sensor noise, compression settings "
      "and viewpoint, so a cue that is meaningful for one camera can mean something quite different for another.")
    P("Choosing the operating point is a problem of its own, because a threshold that keeps 95% of real objects on one "
      "site may keep far fewer on another. The filter must also remain cheap compared with the detector. Finally, there "
      "is little labelled bad-weather CCTV footage, and the datasets that exist label only some classes and some parts "
      "of the image. If this is not handled carefully, correctly detected but unlabelled objects get counted as false "
      "alarms.")
    H2("2.4 Assumptions")
    P("We assume fixed cameras whose frames are sampled at roughly 10 frames per second, a COCO-trained YOLO detector "
      "used exactly as released, and access to some labelled footage from other sites for training the gate.")


REFS = [
    "J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788.",
    "G. Jocher, A. Chaurasia, and J. Qiu, “Ultralytics YOLOv8,” 2023. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "G. Jocher and J. Qiu, “Ultralytics YOLO11,” 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "Y. Zhao et al., “DETRs beat YOLOs on real-time object detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.",
    "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.",
    "C. Michaelis et al., “Benchmarking robustness in object detection: Autonomous driving when winter is coming,” arXiv:1907.07484, 2019.",
    "Y. Gal and Z. Ghahramani, “Dropout as a Bayesian approximation: Representing model uncertainty in deep learning,” in Proc. Int. Conf. Mach. Learn. (ICML), 2016.",
    "B. Lakshminarayanan, A. Pritzel, and C. Blundell, “Simple and scalable predictive uncertainty estimation using deep ensembles,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
    "D. Miller, L. Nicholson, F. Dayoub, and N. Sünderhauf, “Dropout sampling for robust object detection in open-set conditions,” in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2018.",
    "A. Kendall and Y. Gal, “What uncertainties do we need in Bayesian deep learning for computer vision?,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
    "D. Hendrycks and K. Gimpel, “A baseline for detecting misclassified and out-of-distribution examples in neural networks,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2017.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. Int. Conf. Mach. Learn. (ICML), 2017.",
    "F. Küppers, J. Kronenberger, A. Shantia, and A. Haselhoff, “Multivariate confidence calibration for object detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), 2020.",
    "J. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in Advances in Large Margin Classifiers. Cambridge, MA, USA: MIT Press, 1999.",
    "M. Schubert, K. Kahl, and M. Rottmann, “MetaDetect: Uncertainty quantification and prediction quality estimates for object detection,” in Proc. Int. Joint Conf. Neural Netw. (IJCNN), 2021.",
    "A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, “Simple online and realtime tracking,” in Proc. IEEE Int. Conf. Image Process. (ICIP), 2016.",
    "Y. Zhang et al., “ByteTrack: Multi-object tracking by associating every detection box,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2022.",
    "J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, and J. Fernández-Valdivia, “Diatom autofocusing in brightfield microscopy: A comparative study,” in Proc. Int. Conf. Pattern Recognit. (ICPR), 2000.",
    "J. Immerkær, “Fast noise variance estimation,” Comput. Vis. Image Underst., vol. 64, no. 2, pp. 300–302, 1996.",
    "S. Oh et al., “A large-scale benchmark dataset for event recognition in surveillance video,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2011.",
    "C. H. Bahnsen and T. B. Moeslund, “Rain removal in traffic surveillance: Does it matter?,” IEEE Trans. Intell. Transp. Syst., 2019, doi: 10.1109/TITS.2018.2872502.",
    "A. Milan, L. Leal-Taixé, I. Reid, S. Roth, and K. Schindler, “MOT16: A benchmark for multi-object tracking,” arXiv:1603.00831, 2016.",
    "M. A. Kenk and M. Hassaballah, “DAWN: Vehicle detection in adverse weather nature dataset,” arXiv:2008.05402, 2020.",
    "C. Sakaridis, D. Dai, and L. Van Gool, “ACDC: The adverse conditions dataset with correspondences for semantic driving scene understanding,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021.",
]


def ch3():
    chapter(3, "Literature Review")
    P("Our work draws on several areas: fast object detectors, studies of how detectors behave on corrupted images, ways "
      "of estimating and calibrating a detector's uncertainty, methods that learn to spot false positives, tracking, "
      "simple image-quality measures, and datasets recorded in poor conditions. We go through them in that order and "
      "end the chapter by describing the gap this project tries to fill.")
    H2("3.1 Real-Time Object Detection at the Edge")
    P("Real-time detection became practical with single-stage detectors. YOLO [1] predicts boxes and class scores for "
      "the whole image in one pass instead of first proposing regions. The Ultralytics releases YOLOv8 [2] and YOLO11 [3] "
      "each come in a “nano” size meant for small devices, and more recent designs such as RT-DETR [4] use transformers "
      "and do away with non-maximum suppression. We chose YOLO11n and YOLOv8n because these are the sizes most often "
      "found on cameras, and we treat the detector strictly as a black box.")
    H2("3.2 Robustness to Image Corruptions")
    P("Hendrycks and Dietterich [5] built a benchmark of everyday corruptions, including noise, blur, weather effects "
      "and digital artefacts, each at five strengths, and showed that image classifiers lose much of their accuracy on it. "
      "Michaelis et al. [6] carried the same idea over to object detection and reported large drops for standard "
      "detectors. Our synthetic testbed borrows this design, with seeded corruptions at graded strengths, but applies it "
      "to CCTV video. What these benchmarks do not tell us is whether a filter tuned on synthetic corruptions also helps "
      "in real weather, and that is one of the questions we test.")
    H2("3.3 Uncertainty Estimation for Detectors")
    P("One family of methods estimates uncertainty by running a network several times with small changes, for example "
      "Monte-Carlo dropout [7] or an ensemble of independently trained models [8]. Miller et al. [9] used dropout "
      "sampling for detection when unknown objects may appear, and Kendall and Gal [10] separated uncertainty caused by "
      "the data from uncertainty caused by the model. All of these need several forward passes or several networks, which "
      "is costly on a camera. A much cheaper signal is the highest softmax probability, which Hendrycks and Gimpel [11] "
      "proposed as a baseline for spotting misclassified inputs. We take a different route and compute evidence outside "
      "the network, where it costs very little.")
    H2("3.4 Confidence Calibration")
    P("Deep networks tend to be more confident than they should be. Temperature scaling [12] and Platt scaling [14] fix "
      "this by fitting a single function that maps raw scores to better probabilities. Küppers et al. [13] found that, for "
      "detectors, how well calibrated a score is also depends on where the box is and how large it is, and they proposed a "
      "calibration that takes this into account. We use per-class Platt scaling of the detector's confidence as one of "
      "our baselines.")
    H2("3.5 Learned Prediction of False Positives")
    P("MetaDetect [15] is the work closest to ours. It trains a second, small model on descriptions of each box, such as "
      "its position, size, confidence and statistics of the overlapping candidates that non-maximum suppression removed, "
      "to predict whether the box is correct. A later version adds statistics collected over video frames. These features "
      "describe the detector's output rather than the conditions in the image. We implemented a version of MetaDetect "
      "that works after non-maximum suppression and used it as our strongest baseline. As Chapter 8 shows, it does very "
      "well inside one dataset and poorly when moved to another.")
    H2("3.6 Temporal Filtering and Tracking")
    P("Tracking-by-detection methods such as SORT [16] and ByteTrack [17] link detections from frame to frame using motion "
      "models and box overlap. Many commercial systems build a simple rule on top of tracking: only alert once an object "
      "has been tracked for a few frames. We use a small overlap-based tracker to describe each detection's history "
      "(track age, how often it was seen, how stable its confidence was), and we test the “alert after k frames” rule as "
      "a baseline.")
    H2("3.7 No-Reference Image Quality Cues")
    P("Some image-quality measures need no reference image at all. The variance of the Laplacian is a long-established "
      "focus measure [18], and Immerkær's method [19] estimates sensor noise with a single convolution. Jumps in "
      "intensity along 8-pixel block edges reveal compression. These measures are quick to compute and easy to interpret. "
      "We compute them for each detection and for the whole frame, and, more importantly, we compare them with what is "
      "normal for that particular camera instead of using raw values.")
    H2("3.8 Datasets for Surveillance and Adverse Conditions")
    P("VIRAT [20] offers high-resolution outdoor surveillance video. AAU RainSnow [21] has 22 traffic-camera clips from "
      "seven intersections, all recorded in rain or snow, with every road user outlined by hand. MOT16 and MOT17 [22] "
      "provide pedestrian sequences labelled in every frame, some of them at night or from a moving camera. DAWN [23] and "
      "ACDC [24] contain driving images in bad weather. We used VIRAT for the synthetic experiments and AAU RainSnow and "
      "MOT17 for the evaluation on real footage.")
    H2("3.9 Summary and Research Gap")
    table([
        ["Approach", "Extra cost at the edge", "Uses image conditions", "Uses time", "Cross-dataset tested", "Limitation"],
        ["Raise confidence threshold", "none", "no", "no", "—", "removes real objects"],
        ["Retrain detector [1]–[3]", "retraining per site", "implicitly", "no", "rarely", "needs labels, redeployment"],
        ["MC dropout / ensembles [7]–[9]", "N forward passes", "implicitly", "no", "rarely", "too expensive at edge"],
        ["Calibration [12]–[14]", "negligible", "no", "no", "rarely", "same ranking as confidence"],
        ["MetaDetect [15]", "small", "no", "variant", "no", "learns scene geometry"],
        ["Track confirmation [16], [17]", "small", "no", "yes", "—", "delays alerts, misses flicker"],
        ["This project (UAEV)", "≈ 7 ms CPU / frame", "yes, camera-relative", "yes", "yes", "needs labelled sites"],
    ], [1.6, 1.15, 1.05, 0.7, 0.85, 1.25], "Comparison of approaches to reducing detector false alarms", font_size=9.5)
    P("Table 3.1 sums up the situation. Existing approaches either change the detector, multiply its running cost, or "
      "learn only from what the detector outputs. Robustness benchmarks show that detectors degrade on synthetic "
      "corruptions, but they do not check whether a filter trained on such corruptions helps in real weather. We did not "
      "find any study that evaluates after-the-fact false-alarm filters on hand-labelled bad-weather CCTV, across sites "
      "and across datasets, while holding recall fixed. That is the gap this project addresses, and the filter we propose "
      "was designed with this kind of transfer in mind.")


def ch4():
    chapter(4, "Project Requirements Specification")
    H2("4.1 Purpose and Intended Users")
    P("This chapter sets out what the system has to do. We had three kinds of user in mind: operators in a security or "
      "traffic control room who receive the alerts, integrators who would install the wrapper next to an existing "
      "detector, and researchers who want to repeat or extend our experiments.")
    H2("4.2 Product Perspective")
    P("VIGIL is a piece of software that sits between an edge detector and whatever system raises alerts. It takes in "
      "frames and detections and passes the same detections on, each with a trust score, a keep-or-hold decision and a "
      "reason. For demonstrations, a web service and dashboard put a user interface on top of it, and a separate "
      "evaluation package reproduces all of the experiments in this report.")
    H2("4.3 Functional Requirements")
    table([
        ["ID", "Requirement"],
        ["FR1", "Run an unmodified YOLO detector (YOLO11n or YOLOv8n) on each frame of a video file or upload."],
        ["FR2", "Compute per-frame and per-detection image-quality evidence and maintain a per-camera quality baseline."],
        ["FR3", "Track detections across frames and compute track statistics (age, hit rate, confidence mean and spread)."],
        ["FR4", "Score each detection with a trust gate loaded from a JSON file and decide alert or suppress."],
        ["FR5", "Attach a human-readable reason to every suppressed detection."],
        ["FR6", "Apply seven reproducible synthetic degradations at five severities for testing."],
        ["FR7", "Stream side-by-side results (stock detector vs wrapper) to a browser in real time."],
        ["FR8", "Allow upload of user video clips and selection among trained gates."],
        ["FR9", "Load human-labelled datasets (MOT, COCO-JSON, YOLO-txt) and evaluate methods on them."],
        ["FR10", "Present all experiment results (tables and charts) in the dashboard, read from result files."],
    ], [0.6, 5.7], "Functional requirements")
    H2("4.4 Non-Functional Requirements")
    table([
        ["Category", "Requirement", "How verified"],
        ["Performance", "Wrapper overhead ≤ 10 ms per frame on a laptop CPU", f"Measured: {LAT['Wrapper: quality + temporal features']:.1f} ms"],
        ["Effectiveness", "Fewer false alarms than stock YOLO at no loss of recall on unseen sites", "Chapter 8"],
        ["Robustness", "Never substantially worse than the baseline on an unseen dataset", "Cross-dataset tests"],
        ["Explainability", "Every suppression carries a reason", "Unit test and UI"],
        ["Reproducibility", "Every number regenerated from one command per stage; fixed seeds", "Appendix B"],
        ["Security", "No path traversal; uploads validated by type and decoding", "API tests"],
        ["Maintainability", "Modular package with automated tests", "41 tests pass"],
        ["Portability", "CPU fallback; CUDA or Apple MPS when available", "Device auto-selection"],
    ], [1.3, 3.3, 1.7], "Non-functional requirements")
    H2("4.5 Hardware and Software Requirements")
    table([
        ["Item", "Specification used"],
        ["Hardware", "Apple M3 laptop (MPS GPU for the detector, CPU for the wrapper); any x86/ARM machine with ≥ 8 GB RAM"],
        ["Operating system", "macOS (tested); Linux and Windows supported by the Python stack"],
        ["Language / runtime", "Python 3.12; Node.js 22 for building the web UI"],
        ["Deep learning", "PyTorch 2.10, Ultralytics 8.4 (YOLO11n, YOLOv8n, YOLO11x for pseudo-labels)"],
        ["Vision and numerics", "OpenCV, NumPy, SciPy, scikit-learn, pandas"],
        ["Service and UI", "FastAPI, Uvicorn, React 18, Vite, Tailwind CSS, Recharts"],
        ["Testing", "pytest, FastAPI TestClient"],
    ], [1.6, 4.7], "Hardware and software requirements")
    H2("4.6 Data Requirements")
    table([
        ["Dataset", "Content", "Labels", "Use in project", "Licence"],
        ["VIRAT Ground", "3 outdoor CCTV videos (1080p, parking lots)", "Pseudo-labels from YOLO11x on clean frames", "Synthetic degradation study", "Research use"],
        ["AAU RainSnow", "22 clips, 7 intersections, rain/snow, 640×480", "Human instance labels of road users (2,198 frames)", "Real-weather evaluation", "CC BY 4.0"],
        ["MOT17Det (train)", "7 street sequences incl. night, moving cameras", "Human pedestrian boxes", "Second real dataset", "Research use"],
    ], [1.1, 1.6, 1.6, 1.15, 0.85], "Datasets used", font_size=9.5)
    H2("4.7 Constraints, Assumptions and Risks")
    P("We had no embedded board, so latency was measured on a laptop. Publicly available bad-weather CCTV with human "
      "labels is scarce; a promising third dataset, TSBOW, requires a formal access request that we have not yet "
      "completed.")
    P("The largest technical risk was that a gate trained on one type of camera would not work on another. We tried to "
      "reduce it in three ways: by measuring quality relative to each camera's own baseline, by restricting the signs "
      "of the gate's weights, and by testing directly on a different dataset. A second risk was that a dataset's "
      "labelling conventions, such as classes or image regions that are simply not labelled, would make correct "
      "detections look like false alarms. Section 6.6 explains how we deal with this using ignore regions, "
      "region-of-interest masks and class-aware matching.")


def ch5():
    chapter(5, "System Design")
    H2("5.1 High-Level Design")
    P("The overall structure is shown in Figure 5.1. Frames come from a camera at about 10 frames per second and go "
      "through the detector unchanged. For each detection, an evidence extractor works out image-quality, "
      "camera-baseline, tracking and box cues, and the trust gate turns these into a score and a decision. Decisions go "
      "to the alert manager. For the demonstration they are also sent to a FastAPI service that streams them to a React "
      "dashboard. Because the gate is just a small JSON file, a different gate can be swapped in without touching the code.")
    figure(FIG / "fig5_1_hld.png", "High-level architecture of the VIGIL system", 6.3)
    H3("5.1.1 Design Principles")
    P("A few principles guided the design. We never modify the detector, so a certified or vendor-supplied model stays "
      "exactly as it was. All the evidence comes from classical image statistics and a light tracker that run on the CPU "
      "in a few milliseconds. The gate is a linear model over named cues, which makes it possible to give a reason for "
      "every suppression. Physical knowledge is built in as sign constraints, so that worse image quality can only lower "
      "trust. Lastly, the same feature code is used by the experiments, by the evaluator and by the live application, so "
      "what we measure is exactly what we deploy.")
    H2("5.2 Data Flow")
    P("Figure 5.2 follows a single frame. The detector runs with a low confidence floor of 0.10, rather than the usual "
      "0.25, so that the gate also has the chance to keep reasonably confident real objects that the default threshold "
      "would discard. Four groups of evidence are computed and joined into a vector of 30 values, which is standardised, "
      "clipped to ±3 standard deviations and passed to the gate.")
    figure(FIG / "fig5_2_dataflow.png", "Per-frame data flow from detector output to decision", 6.3)
    H2("5.3 Low-Level Design")
    H3("5.3.1 Module Decomposition")
    P("Table 5.1 lists the modules of the uaev package and what each one is responsible for.")
    table([
        ["Module (uaev/)", "Responsibility"],
        ["degrade.py", "Seven seeded corruptions × five severities"],
        ["quality.py", "Frame and crop quality: Laplacian variance, Immerkær noise, brightness, contrast, blockiness"],
        ["features.py", "Per-detection feature vector, feature sets, human-readable cue names"],
        ["temporal.py / tracking.py", "Persistence over recent frames; IoU tracker with track statistics"],
        ["stream.py", "StreamState: per-camera evidence including the rolling camera baseline and box-context cues"],
        ["gate.py", "Rule gate, unconstrained and sign-constrained logistic gates; JSON save/load; explanations"],
        ["detector.py / wrapper.py", "YOLO wrapper; UncertaintyAwareDetector, the deployable per-frame API"],
        ["degrade/extract/evaluate.py", "Synthetic study: pseudo-labelling, extraction, leave-one-video-out evaluation"],
        ["datasets.py / real_eval.py", "Human-label loaders (MOT, COCO, YOLO), ROI masks, false-alarm typing"],
        ["real_study.py / paper_study.py", "Real-footage studies, baselines, ablations, cross-dataset evaluation, figures"],
        ["api.py", "FastAPI service: streaming, uploads, results, gate selection; serves the built UI"],
    ], [2.2, 4.1], "Modules and their responsibilities")
    H3("5.3.2 Class Design")
    P("The main classes appear in Figure 5.3. An UncertaintyAwareDetector holds a detector, a gate and a StreamState. "
      "The StreamState keeps everything that belongs to one camera, namely the recent persistence history, the open "
      "tracks and the quality baseline, so that several camera streams never interfere with each other. The LearnedGate "
      "stores the standardisation statistics, the weights and the threshold, and it is also the class that produces "
      "explanations.")
    figure(FIG / "fig5_3_classes.png", "Class diagram of the core package", 6.3)
    H3("5.3.3 Evidence Features")
    P("Table 5.2 groups the 30 evidence values and shows which ones carry a sign constraint.")
    table([
        ["Group", "Features", "Sign constraint"],
        ["Detector", "confidence", "≥ 0"],
        ["Within-frame quality", "crop sharpness, edge density, under/over-exposure, crop vs frame sharpness, noise, contrast, brightness", "sharpness ≥ 0; noise, exposure ≤ 0"],
        ["Camera-relative quality", "frame sharpness, noise, brightness, contrast, blockiness minus 30 s median", "sharpness, contrast ≥ 0; noise, blockiness ≤ 0"],
        ["Temporal", "persistence, persistence IoU, track age, hit rate, confidence mean, confidence std", "≥ 0 except confidence std ≤ 0"],
        ["Box context", "aspect ratio, normalised position and size, max overlap, number of overlapping boxes", "free"],
    ], [1.5, 3.3, 1.5], "Evidence features used by the proposed gate", font_size=9.5)
    H3("5.3.4 Service Interface")
    table([
        ["Endpoint", "Method", "Purpose"],
        ["/api/health", "GET", "Model, device and available gates"],
        ["/api/videos", "GET / POST", "List clips (including datasets) / upload a clip"],
        ["/api/stream", "GET (SSE)", "Process a clip and stream per-frame results"],
        ["/api/analyze-image", "POST", "Score a single uploaded image"],
        ["/api/gates, /api/gate", "GET", "Available gates; weights of one gate"],
        ["/api/results, /api/results/real, /study, /paper", "GET", "Experiment outputs for the dashboard"],
    ], [2.6, 1.0, 2.7], "REST and streaming endpoints", font_size=9.5)
    P("Each message on the stream carries the frame as a JPEG image, the alerts the stock detector would raise, the "
      "wrapper's decisions with their trust scores and reasons, the frame-quality values, the time taken by each stage "
      "and running totals.")
    H2("5.4 Detailed Design")
    H3("5.4.1 Deployment")
    figure(FIG / "fig5_4_deployment.png", "Deployment of the demonstration application", 6.3)
    P("All streams share one copy of the detector, protected by a lock, while each stream gets its own StreamState. This "
      "way several people can watch the demo at once without affecting each other's results. The compiled React "
      "application is served by the same FastAPI process, so a single command starts the whole system.")
    H3("5.4.2 Error Handling and Security")
    P("Video names supplied by the browser are only resolved inside the data directory, and any path that tries to step "
      "outside it is rejected; this is covered by a test. Uploaded files must have a video extension and must actually "
      "decode as video, otherwise they are deleted. If a model or gate file is missing, the system reports an error "
      "instead of quietly falling back to fake output, which was one of the problems we found in the Review-2 code. "
      "Degenerate boxes and empty frames are handled explicitly in the quality and labelling code, and these cases are "
      "tested as well.")
    H3("5.4.3 User Interface")
    P("The dashboard has three pages. The Live demo page shows the stock detector and the wrapper side by side, together "
      "with alert counters, latency, frame-quality meters, a breakdown of suppression reasons and a table of decisions. "
      "The Results page brings together the synthetic, real-footage and publication-study results. The How it works page "
      "summarises the pipeline, the evaluation protocol, the findings and the commands for reproducing them. Screenshots "
      "are in Chapter 7.")
    H2("5.5 Design Alternatives Considered")
    P("Before settling on this design we considered several other options. Table 5.4 lists them with the reason each "
      "was set aside.")
    table([
        ["Alternative", "Why it was not chosen"],
        ["Retrain the detector per site", "Needs labelled data and redeployment for every camera; changes a certified model"],
        ["MC dropout or ensembles", "Several forward passes multiply edge cost; no dropout in YOLO at inference"],
        ["Vision-language verification", "Hundreds of milliseconds per frame; not real time on edge hardware"],
        ["Hand-written quality rules", "Tested: best fitted strength was zero (Chapter 8)"],
        ["Gradient-boosted gate", "Higher in-dataset gains but loses recall and transfers worst (Chapter 8)"],
    ], [2.2, 4.1], "Design alternatives")


def ch6():
    chapter(6, "Proposed Methodology")
    H2("6.1 Overview")
    P("Our method has four parts. We first built a testbed of synthetic degradations to see how the detector fails. We "
      "then defined cheap pieces of evidence that can be computed for every detection. Third, we trained a trust gate "
      "with physical constraints and chose its operating point on training data. Finally, we evaluated everything on "
      "real footage labelled by people, paying particular attention to how well results carry over to new sites and "
      "datasets.")
    H2("6.2 Synthetic Degradation Testbed")
    P("We apply seven kinds of corruption to CCTV frames at five strengths. The random parts of each corruption are "
      "seeded from the video name, frame number and corruption type, so running an experiment twice gives exactly the "
      "same images. Figure 6.1 shows all seven at strength 3, and Table 6.1 gives the parameters.")
    figure(FIG / "fig6_1_corruptions.png", "The seven synthetic corruptions at severity 3 on a VIRAT frame", 6.3)
    table([
        ["Corruption", "Model", "Severity 1 → 5"],
        ["Low light", "gamma crush, exposure gain, shot + read noise", "gain 0.55 → 0.11, σ 3 → 13"],
        ["Sensor noise", "additive Gaussian noise", "σ 8 → 52 grey levels"],
        ["Motion blur", "linear kernel at random angle", "length 7 → 35 px"],
        ["Defocus", "disk kernel", "radius 2 → 9 px"],
        ["Compression", "JPEG re-encoding", "quality 30 → 5"],
        ["Rain", "random streaks, darkening, lens softening", "density 0.08% → 0.6% of pixels"],
        ["Fog", "transmission blend with airlight and spatial variation", "transmission 0.75 → 0.26"],
    ], [1.3, 3.0, 2.0], "Corruption models and parameters")
    H2("6.3 Evidence")
    H3("6.3.1 Image Quality")
    P("For sharpness we use the variance of the Laplacian of the grey-level image [18]. We compute it on the detection's "
      "crop after resizing it to 64×64 pixels, so that large and small objects can be compared fairly:")
    equation("Q_sharp(I) = Var(∇²I)")
    P("Noise is estimated with Immerkær's operator [19]. Here N is the 3×3 mask [1 −2 1; −2 4 −2; 1 −2 1], and W and H "
      "are the width and height of the image:")
    equation("σ_n = √(π/2) · (1 / (6(W−2)(H−2))) · Σ |I ∗ N|")
    P("To detect compression we measure blockiness: the average intensity jump across the borders of 8×8 blocks, divided "
      "by the average jump inside blocks. A value close to 1 means there are no visible block artefacts. We also record "
      "mean brightness, contrast (the standard deviation of intensity) and the share of pixels that are nearly black or "
      "nearly white.")
    H3("6.3.2 Camera-Relative and Within-Frame Evidence")
    P("Raw quality values depend heavily on the camera model, which is one reason absolute cues transferred so poorly in "
      "our early tests. We therefore also express every frame-level quality value q relative to the median of the same "
      "value over that camera's last 300 frames, which is 30 seconds at 10 frames per second:")
    equation("q_cam(t) = q(t) − median{ q(t−299), …, q(t) }")
    P("Detection-level cues are treated the same way relative to their own frame. For example, we use crop noise minus "
      "frame noise. An object that is noticeably blurrier or noisier than the rest of the image then stands out no matter "
      "which camera recorded it.")
    H3("6.3.3 Temporal Evidence")
    P("A small tracker links boxes of the same class from one frame to the next, matching pairs greedily in order of "
      "overlap as long as the IoU is at least 0.3. A track survives up to two frames without a match. For each detection "
      "the tracker reports the track's age (capped at 8 frames), its hit rate (the share of frames in which it was "
      "actually detected) and the mean and spread of its confidence. Separately, a persistence score counts in how many "
      "of the previous four frames an overlapping box of the same class was present.")
    H3("6.3.4 Box-Context Evidence")
    P("Following MetaDetect [15], we also describe the box itself: its position and size relative to the frame, how much "
      "it overlaps other detections, and how many detections overlap it. Unlike the cues above, these describe the "
      "detector's output rather than the image.")
    H2("6.4 Physics-Constrained Trust Gate")
    P("Let z be the evidence vector after standardisation, clipped to ±3 so that one extreme value cannot dominate when "
      "the camera sees something unusual. The trust score is a logistic function of z:")
    equation("t = σ(w · clip(z, −3, 3) + b),   σ(u) = 1 / (1 + e^(−u))")
    P("We learn the weights by minimising the usual regularised logistic loss, but with limits on their signs. More "
      "sharpness, a longer track or a higher confidence may only increase trust, so their weights must be at least zero "
      "(the set K₊). More noise, stronger compression artefacts or a less stable confidence may only decrease trust, so "
      "their weights must be at most zero (the set K₋):")
    equation("min_{w,b}  Σ_i log(1 + e^(−y_i (w·z_i + b))) + ‖w‖² / (2C)")
    equation("subject to   w_k ≥ 0 for k ∈ K₊,   w_k ≤ 0 for k ∈ K₋")
    P("We solve this with L-BFGS-B, a quasi-Newton optimiser that supports simple bounds on each variable. We only added "
      "the constraints after seeing what the unconstrained model did: from the training mix it learned that a noisy frame "
      "is a sign of a trustworthy detection, and on a noise level it had not seen during training it doubled the number "
      "of false alarms (Section 8.2.3). When a detection is held back, the cue with the most negative contribution "
      "w_k·z_k is reported as the reason.")
    H2("6.5 Operating Point")
    P("Because labels are not available after deployment, the threshold τ has to be fixed using training data. We set it "
      "so that, on the training data, the gate keeps the same share r of real detections that the stock detector keeps "
      "at its default threshold:")
    equation("τ = quantile_{1−r}{ t_i : y_i = 1, i ∈ training },   r = P(s ≥ 0.25 | y = 1)")
    P("A flexible model scores its own training examples too optimistically, so for the publication study we compute τ "
      "from out-of-fold scores within the training sites instead.")
    H2("6.6 Ground Truth and Labelling")
    P("**Synthetic study.** Here we had no human labels, so we used YOLO11x, a much larger detector, on the clean frame "
      "at 1280 pixels as a reference. Its boxes with confidence of at least 0.40 count as objects, and boxes between 0.15 "
      "and 0.40 are treated as uncertain and ignored. A detection on the degraded frame is a true positive if it overlaps "
      "an object of the same class with an IoU of at least 0.5, matching the most confident detections first.")
    P("**AAU RainSnow.** This dataset is labelled by people, but it needed some care. It contains 1,503 placeholder boxes "
      "with coordinates [1000, 1000, −1000, −1000], which we remove. It also labels only road users inside a marked area "
      "of each clip, so we apply each clip's region mask; a parked car outside that area is real, and counting it as a "
      "false alarm would be unfair. Each labelled frame is scored only after the wrapper has processed the four "
      "preceding video frames at 10 frames per second, so that the tracking evidence has a real history to work with.")
    P("**MOT17.** We use the human pedestrian boxes and, as in the official evaluation, treat static people, distractors "
      "and heavily occluded pedestrians as regions to ignore. Sequences are sampled at about 10 frames per second.")
    P("Detections of classes a dataset does not label at all, such as a bench in a road-user dataset, are ignored. "
      "Detections of classes that cannot appear in a road scene, such as a boat, train, aeroplane or animal, are counted "
      "and reported separately. Since many alerting rules do not care whether a vehicle is a car, a bus or a truck, we "
      "also run a second evaluation in which car, bus and truck are merged, and bicycle and motorcycle are merged.")
    P("Finally, to understand what kind of mistakes remain, we sort every false alarm into one of four types: a "
      "duplicate (it overlaps an object that another box already matched), a wrong class (IoU of at least 0.5 with an "
      "object of a different class), a badly placed box (IoU between 0.1 and 0.5) or background (IoU below 0.1).")
    H2("6.7 Evaluation Protocol and Metrics")
    figure(FIG / "fig6_2_protocol.png", "Evaluation protocol", 6.3)
    P("For each method we report precision, recall and false alarms per frame at that method's own threshold. Changes "
      "are given relative to a confidence threshold that was tuned on the same training data with the same rule, and the "
      "95% confidence intervals come from bootstrap resampling of clips (for AAU) or of 3-second blocks (for MOT17).")
    P("There is one subtlety. In leave-one-site-out testing, scores for different held-out sites come from different "
      "trained models, so they are not on a common scale and should not be pooled. We therefore make threshold-free "
      "comparisons inside each held-out site: the area under the ROC curve (AUROC) is averaged over sites, and for the "
      "“false alarms at equal true positives” measure we first match the baseline's number of true positives within each "
      "site and then count false positives. Calibration is measured with the expected calibration error (ECE) over ten bins.")
    H2("6.8 Baselines")
    P("We compare against four baselines. The simplest is the stock detector at confidence 0.25, together with a "
      "confidence threshold tuned using the same rule as our gates. The second is per-class calibrated confidence, which "
      "applies Platt scaling [14] to the logit of the confidence separately for each class. The third is track "
      "confirmation, which only raises an alert once an object has been tracked for k frames; k (from 1 to 4) and the "
      "threshold are chosen on training data. The fourth and strongest is a MetaDetect-style meta-classifier [15]: "
      "gradient-boosted trees over box geometry, overlap with neighbouring boxes and confidence statistics over time. "
      "Ultralytics does not expose the detector's candidates before non-maximum suppression, so our version uses only "
      "the boxes that remain afterwards.")


def ch7():
    chapter(7, "Implementation and Pseudocode")
    H2("7.1 Technology Stack")
    P("We wrote the system in Python 3.12 as a package called uaev. Detection runs through Ultralytics YOLO on PyTorch, "
      "which used the Apple MPS GPU on our development laptop. The evidence is computed with OpenCV and NumPy, and the "
      "gate is trained with SciPy's L-BFGS-B optimiser and scikit-learn. The web service is built on FastAPI and sends "
      "results with server-sent events, and the dashboard uses React, Vite, Tailwind CSS and Recharts.")
    P("The four algorithms below describe the core of the system in pseudocode: what happens for every frame, how the "
      "tracker builds its features, how the gate is trained, and how we evaluate a method on held-out sites.")
    H2("7.2 Core Algorithms")
    algorithm("Per-frame wrapper (UncertaintyAwareDetector.process)", [
        "Input : frame I_t, detector D, gate (w, b, mu, sd, tau),",
        "        per-camera stream state S",
        "Output: list of (detection, trust, decision, reason)",
        " 1  dets <- D(I_t, conf >= 0.10)",
        " 2  q <- FrameQuality(I_t)         # sharpness, noise, light, blocks",
        " 3  c <- S.baseline.update(q)      # minus 300-frame rolling median",
        " 4  P <- S.persistence.step(dets)  # overlap in the last 4 frames",
        " 5  T <- S.tracker.step(dets)      # age, hit rate, conf mean/std",
        " 6  for each d in dets:",
        " 7      x <- [conf, crop-vs-frame quality, c, P[d], T[d], box cues]",
        " 8      z <- clip((x - mu) / sd, -3, 3)",
        " 9      trust <- sigmoid(w . z + b)",
        "10      if trust >= tau: emit (d, trust, ALERT)",
        "11      else: k <- argmin_k (w_k * z_k)",
        "12            emit (d, trust, SUPPRESS, reason = label(k))",
    ])
    algorithm("IoU track featuriser (TrackFeaturizer.step)", [
        "Input : boxes B, classes C, confidences s; live tracks T",
        "1  M <- IoU(B, T.boxes) if same class, else 0",
        "2  match pairs greedily by decreasing IoU while IoU >= 0.3",
        "3  for every live track: age += 1; misses += 1 if unmatched",
        "4  matched box  : update box, hits += 1, append s",
        "   unmatched box: start a new track",
        "5  features: age/8, hits/age, mean(s), std(s) over last 8 frames",
        "6  drop tracks with misses > 2",
    ])
    algorithm("Training the physics-constrained gate (LearnedGate.fit)", [
        "Input : features X, labels y, sign table S, regularisation C,",
        "        target retention r",
        "1  mu, sd <- column mean and std of X",
        "   Z <- clip((X - mu) / sd, -3, 3)",
        "2  bound_k <- [0, inf) if S_k = +1; (-inf, 0] if S_k = -1; else free",
        "3  (w, b) <- L-BFGS-B minimise",
        "             sum log(1 + exp(-y'(Z w + b))) + |w|^2 / (2C)",
        "             subject to the bounds",
        "4  tau <- (1 - r) quantile of trust over true positives",
        "          (out-of-fold scores in the study)",
        "5  save {features, mu, sd, w, b, tau, z_clip, physics} as JSON",
    ])
    algorithm("Leave-one-group-out evaluation with out-of-fold thresholds (paper_study)", [
        "for each group g (intersection or sequence):",
        "    train <- all other groups;  test <- g",
        "    r <- share of training true positives with conf >= 0.25",
        "    for each method m:",
        "        model <- fit(m, train)",
        "        oof   <- scores from 3-fold GroupKFold inside train",
        "        tau_m <- (1 - r) quantile of oof scores of true positives",
        "        keep_m(test) <- model.score(test) >= tau_m",
        "    record per-group equal-TP false positives and AUROC",
        "report precision, recall, FP/frame, change vs tuned confidence,",
        "       and bootstrap 95% CIs",
    ])
    H2("7.3 Application")
    P("The service in uaev/api.py sends one JSON message for every processed frame. For each frame it decodes the "
      "video, applies a synthetic degradation if the user asked for one, runs the shared detector and that viewer's own "
      "wrapper, and encodes the frame as a 960-pixel JPEG with box coordinates scaled to the image. When the gate is set "
      "to Auto, the service uses the gate trained on synthetic data whenever a synthetic degradation is applied, and the "
      "gate trained on real weather otherwise. In the browser, the React dashboard draws the two video panels on canvases "
      "and updates its charts as each message arrives, as shown in Figures 7.1 and 7.2.")
    figure(FIG / "fig7_1_ui_live.jpg", "Live demo: stock YOLO11n (left) and the wrapper (right) under synthetic rain, "
                                        "with running alert counts and latency", 6.0)
    figure(FIG / "fig7_2_ui_panels.jpg", "Live demo panels: alerts per frame, frame quality, suppression reasons and "
                                          "per-detection decisions", 6.0)
    H2("7.4 Testing")
    H3("7.4.1 Test Strategy")
    table([
        ["Level", "What is tested", "Tool", "Result"],
        ["Unit", "Corruptions (shape, determinism), quality metrics (blur monotonic, noise estimate within 15%), IoU and matching, tracker, camera baseline, gates, loaders", "pytest", "pass"],
        ["Integration", "API endpoints, live streaming, uploads, gate selection; end-to-end wrapper with a stub detector", "FastAPI TestClient, pytest", "pass"],
        ["Security", "Path traversal, upload type and decoding", "pytest", "pass"],
        ["Evaluation", "Study pipelines on synthetic tables; JSON validity of reports", "pytest", "pass"],
        ["Performance", "Per-stage latency", "built-in timers", f"{LAT['YOLO11n inference (MPS)']:.1f} + {LAT['Wrapper: quality + temporal features']:.1f} ms"],
        ["User interface", "Live demo, results pages, phone width (no horizontal scroll)", "in-app browser", "pass"],
    ], [1.1, 3.1, 1.3, 0.8], "Test strategy", font_size=9.5)
    P("We tested the system at several levels, summarised in Table 7.1. All 41 automated tests pass, and Table 7.2 "
      "lists a selection of individual test cases with their inputs and expected results.")
    table([
        ["Test case", "Input", "Expected", "Actual"],
        ["Blur lowers sharpness", "defocus severities 1, 3, 5", "Laplacian variance strictly decreasing", "as expected"],
        ["Noise estimate", "flat image + σ = 5, 15, 30", "estimate within 15% of σ", "as expected"],
        ["Greedy class-aware matching", "duplicate, wrong class, ignore region", "TP, FP, FP, IGNORE", "as expected"],
        ["Tracker separates flicker", "stable car vs one-frame box", "higher age and confidence for the car", "as expected"],
        ["Camera baseline", "20 stable frames, then σ ×10", "relative noise ≈ 0, then > 0.3", "as expected"],
        ["Physics gate vs confidence", "synthetic table", "fewer FPs at 90% retention", "as expected"],
        ["ROI masking", "detection outside labelled region", "label IGNORE", "as expected"],
        ["Placeholder boxes", "bbox [1000, 1000, −1000, −1000]", "dropped", "as expected"],
        ["Merged labels", "car labelled as truck", "FP strict, TP merged", "as expected"],
        ["Path traversal", "video = ../README.md", "HTTP 404", "as expected"],
        ["Bad upload", "text file", "HTTP 400", "as expected"],
        ["Gate auto-selection", "rain vs clean", "synthetic vs real gate", "as expected"],
    ], [1.6, 1.7, 1.8, 1.0], "Representative test cases", font_size=9.5)
    H2("7.5 Reproducibility")
    P("Every stage of the work can be rerun with a single command, listed in Appendix B. Because the corruptions are "
      "seeded, rerunning the synthetic study from scratch gave exactly the same numbers as the first run.")


def ch8():
    chapter(8, "Results and Discussion")
    info = M["info"]
    H2("8.1 Experimental Setup")
    P(f"The synthetic study uses {info['videos']} VIRAT videos, {info['frames_per_cond']} frames per condition and "
      f"{1 + info['n_corr'] * len(info['severities'])} conditions (clean plus {info['n_corr']} corruptions at severities "
      f"{', '.join(str(s) for s in info['severities'])}), giving {info['n_dets']:,} candidate detections. The real-footage "
      "study uses AAU RainSnow (22 clips, 7 intersections, 2,198 labelled frames, 11,794 road users) and MOT17 "
      "(7 sequences, 2,018 frames at about 10 fps, 30,921 labelled people). We ran both datasets with YOLO11n and "
      "with YOLOv8n.")
    H2("8.2 Synthetic Degradation Study")
    H3("8.2.1 Main Result")
    rows = [["Method", "Recall", "Precision", "False alarms / frame", "vs stock YOLO", "AUROC"]]
    names = {"yolo_conf": "Stock YOLO11n (conf ≥ 0.25)", "rule_quality": "Quality rule (“suppress if degraded”)",
             "learned_conf_geom": "Learned: confidence + geometry", "learned_quality": "Learned: + image quality",
             "learned_temporal": "Learned: + persistence", "learned_full": "Learned: all cues, unconstrained",
             "learned_full_no_class": "Learned: all cues, no class prior", "physics_full": "Physics-constrained gate"}
    base = MAIN_OP["yolo_conf"]
    for k, lab in names.items():
        s = MAIN_OP[k]
        rows.append([lab, pct(s["recall"]), pct(s["precision"]), f"{s['fp_per_frame']:.2f}",
                     "—" if k == "yolo_conf" else pct(s["fp"] / base["fp"] - 1, sign=True), f"{M['ranking'][k]['auroc']:.3f}"])
    table(rows, [2.2, 0.65, 0.75, 0.95, 0.85, 0.75], "Synthetic study, leave-one-video-out, thresholds at stock-YOLO recall",
          font_size=9.5, align_right_cols=(1, 2, 3, 4, 5))
    ph = MAIN_OP["physics_full"]
    P(f"At the same recall as stock YOLO, the physics-constrained gate reduces false alarms from {base['fp_per_frame']:.2f} "
      f"to {ph['fp_per_frame']:.2f} per frame ({pct(ph['fp'] / base['fp'] - 1, sign=True)}) on videos it never saw. "
      "The rule that simply holds back detections in poor-quality images did not help at all: when we fitted its "
      "strength, the best value was zero. This surprised us at first, but it makes sense. Bad conditions hurt real "
      "detections just as much as they produce false ones, so image quality only becomes useful when it is combined "
      f"with other evidence. The gate's trust scores are also well calibrated (ECE = {M['ece_physics_full']:.3f}).")
    figure(FIG / "fig8_1_fp_recall_by_severity.png", "False alarms per frame (top) and recall (bottom) against severity "
                                                     "for each corruption, held-out videos", 6.5)
    figure(FIG / "fig8_2_precision_recall.png", "Precision–recall over all conditions, held-out videos", 3.8)
    H3("8.2.2 Behaviour by Corruption")
    rain = {int(r["severity"]): r for r in PERCOND if r["corruption"] == "rain"}
    P(f"Rain produced the most visible failure. At strength 3, YOLO11n called most of the parked cars “boats”, "
      f"giving {float(rain[3]['yolo_conf_fp_per_frame']):.2f} false alarms per frame, and the gate brought this down "
      f"to {float(rain[3]['physics_full_fp_per_frame']):.2f}. In very dark or very blurred frames the opposite happens: "
      "the detector finds almost nothing, and no filter applied afterwards can bring those objects back.")
    H3("8.2.3 Generalisation to an Unseen Corruption")
    rows = [["Held-out corruption", "Unconstrained: FP change / TP kept", "Physics-constrained: FP change / TP kept"]]
    for r in UNSEEN:
        rows.append([r["corruption"].replace("_", " "),
                     f"{pct(-float(r['fp_reduction_gate']), sign=True)} / {pct(float(r['tp_kept_gate']), 0)}",
                     f"{pct(-float(r['fp_reduction_phys']), sign=True)} / {pct(float(r['tp_kept_phys']), 0)}"])
    table(rows, [1.8, 2.25, 2.25], "Gate trained without one corruption and without the test video, tested on that "
                                   "corruption only", align_right_cols=(1, 2))
    P("Table 8.2 shows why we added the sign constraints. Trained without seeing sensor noise, the unconstrained gate "
      "had picked up a pattern from the other corruptions in which noisy frames went with trustworthy detections. On "
      "real sensor noise this pattern was wrong, and false alarms roughly doubled. With the signs fixed, that shortcut "
      "is no longer available, and the gate keeps close to all real detections on every unseen corruption except severe "
      "low light. The price is about four percentage points of improvement on the corruptions it was trained on, which "
      "we think is worth paying. Figure 8.3 shows the weights of the final synthetic gate.")
    figure(FIG / "fig8_3_gate_coefficients.png", "Weights of the physics-constrained synthetic gate", 4.6)
    H2("8.3 Latency")
    table([
        ["Stage", "Mean per frame"],
        ["YOLO11n inference (Apple M3, MPS)", f"{LAT['YOLO11n inference (MPS)']:.1f} ms"],
        ["Wrapper: quality, tracker and baseline evidence (CPU)", f"{LAT['Wrapper: quality + temporal features']:.1f} ms"],
        ["Wrapper: gate scoring (30 boxes)", f"{1000 * LAT['Wrapper: gate scoring (30 boxes)']:.0f} µs"],
        ["Mean candidate boxes per frame", f"{LAT['Mean candidate boxes per frame']:.1f}"],
    ], [4.3, 2.0], "Latency on the development machine", align_right_cols=(1,))
    H2("8.4 From Synthetic to Real Bad Weather")
    y, g = AAU["stock_yolo_conf_0.25"], AAU["gate_deployed_threshold"]
    mm = AAU["yolo_conf_matched_to_gate_recall"]
    table([
        ["Method on AAU RainSnow", "Recall", "Precision", "False alarms / frame"],
        ["Stock YOLO11n (conf ≥ 0.25)", pct(y["recall"]), pct(y["precision"]), f"{y['fp_per_frame']:.2f}"],
        ["Synthetic-trained gate (as deployed)", pct(g["recall"]), pct(g["precision"]), f"{g['fp_per_frame']:.2f}"],
        ["YOLO threshold raised to the gate's recall", pct(mm["recall"]), pct(mm["precision"]), f"{mm['fp_per_frame']:.2f}"],
    ], [3.3, 0.9, 0.9, 1.2], "The synthetic-trained gate on real rain and snow (human labels)", align_right_cols=(1, 2, 3))
    e2 = STUDY["E2"]
    e3 = STUDY["E3"]["gates"]
    P(f"This was the most important negative result of the project. The gate that worked well on synthetic data did "
      f"worse than doing nothing on real footage: {pct(g['fp'] / y['fp'] - 1, sign=True)} false alarms at lower recall, "
      f"and simply raising YOLO's own threshold beat it. We first suspected the different resolution of the AAU cameras, "
      f"but that was not the cause: the gate's AUROC is {e2['native 640 px']['auroc_gate']:.3f} at the native 640 pixels "
      f"and {e2['upscaled 1280 px']['auroc_gate']:.3f} when the frames are enlarged to the training resolution. Every "
      f"gate we trained only on synthetic data ranked real detections worse than YOLO's confidence alone (AUROC "
      f"{STUDY['E3']['auroc_conf']:.3f}); the best of them, using camera-invariant cues, reached "
      f"{e3['physics_lr:invariant_class']['auroc']:.3f}. Put simply, synthetic corruptions did not teach the gate what "
      f"real weather looks like. One small consolation is that all {AAU['implausible_classes']['stock_yolo_alerts']} "
      f"alerts for impossible classes such as “train” and “boat” were removed.")
    H3("8.4.1 What Real False Alarms Are")
    e1 = STUDY["E1"]["by_type"]
    tot = sum(v["count"] for v in e1.values())
    P(f"To understand the result better we looked at what the stock detector's false alarms actually were "
      f"(Figure 8.4). On AAU, {pct(e1['wrong_class']['count'] / tot, 0)} were a real object given the wrong class, "
      f"usually a car called a truck, and {pct(e1['poor_box']['count'] / tot, 0)} were real objects with a badly placed "
      f"box. Only {pct(e1['background']['count'] / tot, 0)} were boxes around nothing at all. On MOT17, badly placed "
      "boxes in crowds made up most of the errors. A trust filter can really only deal with the last group, and the gate "
      f"trained on real footage removed {pct(e1['background'].get([k for k in e1['background'] if 'LOIO' in k][0]), 0)} "
      "of those boxes on intersections it had not seen.")
    figure(FIG / "fig8_7_error_anatomy.png", "Types of stock-YOLO false alarms on real footage", 5.6)
    H2("8.5 Real-Footage Study: Baselines, Ablations, Two Detectors")
    r = PAPER["runs"]["aau_yolo11n"]["logo"]["strict"]
    order = [("tuned_conf", "Tuned confidence threshold"), ("class_calibrated", "Per-class calibrated confidence"),
             ("track_confirm", "Track confirmation (k hits)"), ("metadetect", "MetaDetect-style meta-classifier"),
             ("combo_lr", "UAEV (proposed)"), ("combo_gbm", "UAEV cues, boosted trees"),
             ("ours", "Invariant cues only"), ("ours_track_only", "Tracker evidence only"),
             ("ours_quality_only", "Image evidence only"), ("ours_unconstrained", "Invariant, no sign constraints")]
    rows = [["Method", "Recall", "FP / frame", "AUROC", "FP vs tuned [95% CI]", "FP at equal TP", "Recall vs tuned"]]
    for k, lab in order:
        m = r[k]
        if k == "tuned_conf":
            rows.append([lab, pct(m["recall"]), f"{m['fp_per_frame']:.3f}", f"{m['auroc']:.3f}", "baseline", "—", "—"])
        else:
            rows.append([lab, pct(m["recall"]), f"{m['fp_per_frame']:.3f}", f"{m['auroc']:.3f}",
                         f"{pct(m['fp_change'], sign=True)} {ci(m['fp_change_ci95'])}",
                         pct(m["fp_change_equal_tp"], sign=True), pct(m["recall_change"], sign=True)])
    table(rows, [1.7, 0.6, 0.6, 0.68, 1.42, 0.65, 0.65], "AAU RainSnow, YOLO11n, leave-one-intersection-out (strict "
          "labels)", font_size=9, align_right_cols=(1, 2, 3, 4, 5, 6))
    P("When we train on six AAU intersections and test on the seventh, rotating through all seven, the proposed UAEV "
      f"gate removes {pct(-r['combo_lr']['fp_change'])} of false alarms (95% CI {ci(r['combo_lr']['fp_change_ci95'])}) "
      f"at the same recall, and the camera-invariant cues on their own remove {pct(-r['ours']['fp_change'])}. Inside "
      "this one dataset the MetaDetect-style baseline is actually the best at ranking detections, although its chosen "
      "threshold lets too many through. Track confirmation brings nothing here, because the false detections caused by "
      "rain tend to stay in the same place for many frames. The ablation rows show that both the tracking evidence and "
      "the image evidence contribute to the result.")
    runs = PAPER["runs"]
    cols = [("class_calibrated", "Per-class conf."), ("metadetect", "MetaDetect"), ("ours", "Invariant only"),
            ("combo_lr", "UAEV")]
    rows = [["Run (dataset · detector · labels)"] + [c[1] for c in cols]]
    for run, rr in runs.items():
        for lab, res in rr["logo"].items():
            rows.append([f"{run.split('_')[0].upper()} · {run.split('_')[1]} · {lab}"] +
                        [pct(res[k]["fp_change_equal_tp"], sign=True) for k, _ in cols])
    table(rows, [2.4, 1.0, 1.0, 1.0, 0.9], "False alarms at equal true positives vs tuned confidence, unseen sites",
          align_right_cols=(1, 2, 3, 4))
    rows = [["Train → test", "MetaDetect", "Invariant only", "UAEV [95% CI]"]]
    for k, res in PAPER["transfer"].items():
        rows.append([k.replace("_", " ").replace("aau", "AAU").replace("mot17", "MOT17"),
                     pct(res["metadetect"]["fp_change_equal_tp"], sign=True),
                     pct(res["ours"]["fp_change_equal_tp"], sign=True),
                     f"{pct(res['combo_lr']['fp_change_equal_tp'], sign=True)} {ci(res['combo_lr']['fp_change_equal_tp_ci95'])}"])
    table(rows, [2.3, 1.0, 1.0, 2.0], "Cross-dataset transfer: false alarms at equal true positives", align_right_cols=(1, 2, 3))
    figure(FIG / "fig8_8_robustness.png", "Within-dataset and cross-dataset false-alarm change at equal true positives", 6.5)
    P("Two patterns come out of Tables 8.6 and 8.7 and Figure 8.5. Within a single dataset the MetaDetect-style "
      "classifier is the strongest method, because it learns where objects usually appear in that scene and how big they "
      "are. On a different dataset that knowledge is simply wrong, and it falls apart. Our gate is the only method that "
      "improved in all four cross-dataset directions. We want to be careful here: the improvement is statistically "
      "significant in only one direction, and in the other three the confidence interval reaches zero. What we can "
      "claim is that the gate is robust, not that it gives a large gain.")
    P("Within MOT17 on its own, most learned filters did worse than the tuned threshold; only MetaDetect and the boosted "
      "variant of our gate did better. Our explanation is that six training sequences are too few when they are as "
      "different from each other as these are. Interestingly, a gate trained on AAU did better on MOT17 than a gate "
      "trained on MOT17 itself. Lastly, none of the learned methods kept their recall when the threshold was moved to a "
      "different dataset, with recall falling by as much as 94%. In practice this means the threshold has to be set "
      "again for every new site.")
    H2("8.6 Site Calibration and Mixing Synthetic Data")
    e5, e6 = STUDY["E5"]["methods"], STUDY["E6"]["methods"]
    P(f"If a small amount of labelled footage from the new site is available, it helps a little. Adding the first 20% "
      f"of a new site's labelled frames to training gives "
      f"{pct(e6['physics_lr:invariant_class']['fp_change_vs_tuned_conf'], sign=True)} false alarms "
      f"{ci(e6['physics_lr:invariant_class']['fp_change_ci95'])} at "
      f"{pct(e6['physics_lr:invariant_class']['recall_change_vs_tuned_conf'], sign=True)} recall on the remaining 80%. "
      f"We also tried adding the synthetic VIRAT data to the real training data. This lowered false alarms, but it "
      f"cost {pct(-e5['physics_lr:invariant_class']['recall_change_vs_tuned_conf'], 0)} of recall, so once recall is "
      "held equal it does not help.")
    H2("8.7 Qualitative Result")
    figure(FIG / "fig8_9_demo_aau.jpg", "Real rain at an AAU intersection: stock YOLO11n (left) and the real-weather gate "
                                        "(right), which keeps real road users and explains its suppression", 6.5)
    H2("8.8 Comparison with Expectations")
    table([
        ["Expectation at the start of Phase 3", "Outcome", "Reason for deviation"],
        ["Image-quality rules can veto bad detections", "No gain (best rule strength 0)", "Degradation affects true and false detections alike"],
        ["Gains on synthetic data carry over to real weather", "Did not transfer (+11.7%)", "Synthetic streaks and noise differ from real rain, glare and compression"],
        ["A learned gate helps on new cameras", "Yes with real training data and camera-invariant cues", "Absolute cues and class priors are camera- and scene-specific"],
        ["The strongest in-dataset method also transfers", "No: MetaDetect +85% to +199%", "It learns scene geometry"],
        ["Most false alarms are hallucinations", "No: about a third", "Wrong class and poor localisation dominate"],
    ], [2.2, 1.9, 2.2], "Planned versus observed outcomes", font_size=9.5)
    H2("8.9 Threats to Validity")
    P("Some limits on these results should be kept in mind. The synthetic study relies on labels produced by a larger "
      "model, YOLO11x, rather than by people. The real-footage results come from two datasets and two detectors that "
      "both belong to the YOLO family. Our MetaDetect implementation only sees the boxes left after non-maximum "
      "suppression, whereas the original method also uses the candidates removed by it. Finally, all timings come from "
      "a laptop, not from an embedded board.")


def ch9():
    chapter(9, "Conclusion and Future Work")
    H2("9.1 Conclusion")
    P("In this project we built and evaluated VIGIL, a filter that sits after an unmodified edge detector and decides "
      "which of its detections should become CCTV alerts. Its trust gate combines image evidence measured relative to "
      "the camera, tracking statistics and box cues, under sign constraints that reflect basic physics. It adds a few "
      "milliseconds of CPU time per frame and explains every detection it holds back.")
    P("On synthetic degradations the gate removed 37.5% of false alarms without losing recall, and the sign constraints "
      "stopped it from learning a shortcut that had doubled false alarms on an unseen corruption. Those gains did not, "
      "however, carry over to real rain and snow, which is a useful warning against judging such filters on synthetic "
      "benchmarks alone. Once trained on real footage from other sites, the gate removed roughly a quarter to a third of "
      "false alarms on intersections it had never seen, at the same recall, and it was the only method we tested that "
      "never got worse on a new dataset. We also found that most real false alarms are real objects that were boxed or "
      "labelled wrongly, which puts a ceiling on what any filter of this kind can achieve.")
    H2("9.2 Utility")
    P("The wrapper can be added to an existing camera system without retraining or replacing its detector. It reduces "
      "the number of alerts an operator has to look at, and because every suppression comes with a reason, its "
      "decisions can be audited. The evaluation code and dataset loaders are also reusable: anyone building a "
      "false-alarm filter could use them to check it on real footage before deploying it.")
    H2("9.3 Limitations")
    P("The threshold has to be set again for each new site, and the best results need a few labelled frames from that "
      "site. Our real-world evidence comes from two datasets and two YOLO detectors, and we have not yet measured the "
      "system on an embedded board. The wrapper also cannot recover objects the detector missed, and it cannot correct a "
      "box that has the wrong class or the wrong position.")
    H2("9.4 Future Work")
    P("The most useful next step would be a third real dataset, and TSBOW, which contains CCTV footage in rain, snow, "
      "haze and at night, is the obvious candidate. Testing a detector from a different family, such as RT-DETR, would "
      "show whether the approach really is independent of the detector. We would also like to measure latency and power "
      "on a Jetson or Raspberry Pi.")
    P("On the method side, setting the threshold for a new site from only a handful of labelled frames would make "
      "deployment much easier. Combining the gate with class merging and box refinement could address the false alarms "
      "that filtering alone cannot fix. Finally, we plan to write the work up as an IEEE paper and submit it to AVSS, "
      "ICIP or a CVPR/ICCV workshop.")


def references():
    unnumbered_chapter("References", "R")
    for i, r in enumerate(REFS, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.left_indent = Cm(0.9)
        p.paragraph_format.first_line_indent = Cm(-0.9)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.space_after = Pt(6)
        p.add_run(f"[{i}]\t{r}")


def appendix_a():
    unnumbered_chapter("Appendix A: Definitions, Acronyms and Abbreviations", "A")
    table([
        ["Term", "Meaning"],
        ["AAU RainSnow", "Traffic-surveillance dataset recorded in rain and snow at seven Danish intersections"],
        ["Alert fatigue", "Operators ignoring alerts because too many are false"],
        ["AUROC", "Area under the receiver-operating-characteristic curve; 0.5 is chance, 1.0 is perfect ranking"],
        ["Bootstrap CI", "Confidence interval from resampling evaluation units with replacement"],
        ["CCTV", "Closed-circuit television"],
        ["ECE", "Expected calibration error"],
        ["Equal-TP comparison", "False positives counted when a method keeps the same number of true positives as the baseline"],
        ["False alarm / FP", "A kept detection that does not correspond to a labelled object of that class"],
        ["IoU", "Intersection over union of two boxes"],
        ["L-BFGS-B", "Limited-memory quasi-Newton optimiser with bound constraints"],
        ["MetaDetect", "Meta-classifier predicting whether a detection is correct from box-level metrics"],
        ["MOT17", "Multiple Object Tracking benchmark 2017 (pedestrian sequences)"],
        ["MPS", "Apple Metal Performance Shaders (GPU backend for PyTorch)"],
        ["Post-hoc", "Applied after the detector, without modifying it"],
        ["Recall", "Share of labelled objects that are detected and kept"],
        ["ROI", "Region of interest"],
        ["SSE", "Server-sent events (one-way streaming over HTTP)"],
        ["UAEV", "Uncertainty-Aware Edge Vision, the proposed wrapper"],
        ["VIRAT", "Video and Image Retrieval and Analysis Tool dataset (surveillance video)"],
        ["YOLO", "You Only Look Once, a family of single-stage object detectors"],
    ], [1.6, 4.7], "Definitions and acronyms")


def appendix_b():
    unnumbered_chapter("Appendix B: User Manual", "B")
    H2("B.1 Installation")
    code_lines([
        "git clone <repository> && cd vigil-ai",
        "python -m venv .venv && source .venv/bin/activate",
        "pip install -r requirements.txt",
        "mkdir -p weights && cd weights",
        "python -c \"from ultralytics import YOLO; YOLO('yolo11n.pt')\"",
        "cd ..",
        "cd ui && npm install && npm run build && cd ..",
    ])
    H2("B.2 Running the Application")
    code_lines(["python -m uaev.api            # open http://localhost:8000"])
    bullets([
        "**Live demo:** choose a clip (VIRAT, AAU RainSnow or an uploaded file), a degradation and severity, and a trust "
        "gate (Auto, synthetic-trained or real-weather), then press Start. The left panel shows stock-YOLO alerts and the "
        "right panel the wrapper's kept (green) and suppressed (red) detections.",
        "**Upload:** use “Upload your own clip” (mp4, avi, mov, mkv).",
        "**Results:** all tables and charts, including the real-footage and publication studies.",
        "**How it works:** pipeline, evaluation protocol, findings and reproduction commands.",
    ])
    H2("B.3 Reproducing the Experiments")
    code_lines([
        "# synthetic study (VIRAT)",
        "python -m uaev.extract --videos data/VIRAT_*.mp4 --out results/uaev",
        "python -m uaev.evaluate --data results/uaev",
        "# real footage (AAU RainSnow, MOT17), per detector",
        "python -m uaev.real_eval coco --images data/aau_rainsnow \\",
        "    --ann data/aau_rainsnow/aauRainSnow-rgb.json --video-context \\",
        "    --width 0 --weights weights/yolo11n.pt --tag dataset=aau \\",
        "    --out results/paper --name aau_yolo11n",
        "python -m uaev.real_eval mot --root data/MOT17Det/train --stride 0 \\",
        "    --width 0 --max-frames 400 --weights weights/yolo11n.pt \\",
        "    --tag dataset=mot17 --out results/paper --name mot17_yolo11n",
        "python -m uaev.paper_study --runs results/paper",
        "# tests",
        "python -m pytest -q tests/test_uaev.py tests/test_uaev_datasets.py",
    ])
    H2("B.4 Using the Wrapper in Code")
    code_lines([
        "from uaev.gate import LearnedGate",
        "from uaev.wrapper import UncertaintyAwareDetector",
        "gate = LearnedGate.load('uaev/assets/gate_real.json')",
        "det = UncertaintyAwareDetector(gate)",
        "result = det.process(frame_bgr)   # once per frame, in order, ~10 fps",
        "for g in result.detections:",
        "    print(g.det.name, g.trust, 'ALERT' if g.kept else g.reasons)",
    ])
    H2("B.5 Troubleshooting")
    bullets([
        "**“gate weights not found”:** run the evaluation or keep the files in uaev/assets.",
        "**Backend not reachable in the UI:** start python -m uaev.api first.",
        "**First frame is slow:** the detector compiles GPU kernels on first use; the server warms it up at start.",
    ])


def code_lines(lines):
    t = doc.add_table(rows=1, cols=1)
    t.style = doc.styles["Table Grid"]
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = t.cell(0, 0)
    cell.width = Inches(6.5)
    set_cell_shading(cell, "F4F5F7")
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
    for i, ln in enumerate(lines):
        p = cell.paragraphs[0] if i == 0 else cell.add_paragraph()
        p.style = doc.styles["Code Block"]
        p.add_run(ln)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


# ----------------------------------------------------------------------------- build

def build(out):
    setup_styles()
    title_page()
    certificate()
    declaration()
    acknowledgement()
    abstract()
    m_toc = toc_page("TABLE OF CONTENTS")
    m_fig = toc_page("LIST OF FIGURES")
    m_tab = toc_page("LIST OF TABLES", brk=False)
    for f in (ch1, ch2, ch3, ch4, ch5, ch6, ch7, ch8, ch9, references, appendix_a, appendix_b):
        f()
    fill_contents(m_toc, m_fig, m_tab)
    doc.core_properties.title = TITLE
    doc.core_properties.author = ", ".join(n for n, _ in TEAM)
    doc.save(out)
    print("saved", out)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "docs" / "report" / "VIGIL_Capstone_Report.docx"))
