"""Builds the Capstone Phase-3 project report (.docx) for VIGIL, the real-time edge-device hallucination detector.

Pages 1-2 (title page and certificate) come from the department template in docs/report/template and are
filled in place; everything after them is generated here following the PES report guidelines.

  python docs/report/build_report.py docs/report/VIGIL_Capstone_Report.docx

Layout per the guidelines: A4, 2 cm margins, Times New Roman 12 pt body at 1.5 line spacing, justified;
chapter number + title centred (18 pt), sections 16 pt, subsections 14 pt (Bookman Old Style);
figures and tables numbered chapter-wise; header (project title left, PES logo right) and footer
(department | semester | page number) from the Introduction onwards; no header on a chapter's first page.
All result tables are read from docs/uaev_results/lvlm (the benchmark outputs).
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

TITLE = "VIGIL: Real-Time Edge Device Hallucination Detector"
HEADER_TITLE = "VIGIL – Real-Time Edge Device Hallucination Detector"
PROJECT_ID = "PW25_MAR_02"
TEMPLATE = ROOT / "docs" / "report" / "template" / "Page_1-2.docx"
FIGL = FIG / "lvlm"
TEAM = [("Keshav JK", "PES1UG23CS298"), ("D Karthikeyan", "PES1UG23AM139"),
        ("Hariraam K", "PES1UG23AM129"), ("Kanishk Raghavendra", "PES1UG23AM135")]
GUIDE = "Dr. Mohammad Asif Raibag"
GUIDE_DESIG = "Designation"  # TODO(team): fill in the guide's designation
PERIOD = "August – December, 2026"
BODY = "Times New Roman"
HEAD = "Bookman Old Style"

# ----------------------------------------------------------------------------- data

R_ = json.loads((RES / "lvlm" / "lvlm_results.json").read_text())
EDGE = json.loads((RES / "lvlm" / "edge_profiles.json").read_text())
S, L = R_["smolvlm-256m"], R_["smolvlm-500m"]
COND_LABELS = [("clean", "clean"), ("rain-1", "rain 1"), ("rain-3", "rain 3"), ("rain-5", "rain 5"), ("fog-3", "fog 3"),
               ("low_light-3", "low light 3"), ("gaussian_noise-3", "noise 3")]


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


HF_SIZE = Pt(10.5)
TEXT_W = Cm(17.0)  # A4 width minus the 2 cm left and right margins


def _clear_style_tabs(p):
    """The built-in Header/Footer styles carry tab stops at 8.25 cm and 16.5 cm; clear them so our own stops
    (centre 8.5 cm, right 17 cm = the text width) decide the alignment."""
    for pos in (Twips(4680), Twips(9360)):
        p.paragraph_format.tab_stops.add_tab_stop(pos, WD_TAB_ALIGNMENT.CLEAR)


def _footer_into(footer):
    """Footer per the guidelines: Dept. of CSE (left) | semester (centre) | page number (right), under a rule."""
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _clear_style_tabs(p)
    p.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(TEXT_W, WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    para_border(p, "top", 8)
    r = p.add_run(f"Dept. of CSE(AI&ML)\t{PERIOD}\tPage ")
    r.font.size = HF_SIZE
    r2 = p.add_run()
    r2.font.size = HF_SIZE
    add_field(r2, "PAGE", "1")


def _header_into(header):
    """Header per the guidelines: project title (left) and institution logo (right), over a rule, with a gap
    before the page content."""
    header.is_linked_to_previous = False
    p = header.paragraphs[0]
    p.text = ""
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    _clear_style_tabs(p)
    p.paragraph_format.tab_stops.add_tab_stop(TEXT_W, WD_TAB_ALIGNMENT.RIGHT)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(18)  # space between the header rule and the content
    r = p.add_run(HEADER_TITLE)
    r.font.size = HF_SIZE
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

def _set_par(par, text, highlight=False):
    """Replace a paragraph's text, keeping the formatting of its first run."""
    runs = par.runs
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)
    if highlight:
        runs[0].font.highlight_color = 7  # yellow: to be filled by the team


def _template_pars():
    out = list(doc.paragraphs)
    for t in doc.tables:
        for row in t.rows:
            for c in row.cells:
                out.extend(c.paragraphs)
    return out


def insert_front_pages():
    """Copy the department's Page 1-2 template (title page and certificate) to the start of the report, with its
    table styles and logos, as a section of its own."""
    import copy
    import io

    tdoc = Document(str(TEMPLATE))
    body = doc.element.body
    end = body.find(qn("w:sectPr"))
    # table styles used by the template (and their parents)
    tst, nst = tdoc.styles.element, doc.styles.element
    have = {e.get(qn("w:styleId")) for e in nst.findall(qn("w:style"))}
    byid = {e.get(qn("w:styleId")): e for e in tst.findall(qn("w:style"))}
    want = {e.get(qn("w:val")) for e in tdoc.element.body.iter(qn("w:tblStyle"))}
    while want:
        sid = want.pop()
        if sid in have or sid not in byid:
            continue
        el = copy.deepcopy(byid[sid])
        nst.append(el)
        have.add(sid)
        b = el.find(qn("w:basedOn"))
        if b is not None:
            want.add(b.get(qn("w:val")))
    for el in tdoc.element.body:
        if el.tag == qn("w:sectPr"):
            continue
        e = copy.deepcopy(el)
        for blip in e.iter(qn("a:blip")):
            rid = blip.get(qn("r:embed"))
            blob = tdoc.part.related_parts[rid].blob
            new_rid, _ = doc.part.get_or_add_image(io.BytesIO(blob))
            blip.set(qn("r:embed"), new_rid)
        end.addprevious(e)
    # section break that closes the template pages (A4, the template's own margins)
    sp = copy.deepcopy(tdoc.element.body.find(qn("w:sectPr")))
    sz = sp.find(qn("w:pgSz"))
    sz.set(qn("w:w"), "11906")
    sz.set(qn("w:h"), "16838")
    brk = OxmlElement("w:p")
    ppr = OxmlElement("w:pPr")
    ppr.append(sp)
    brk.append(ppr)
    end.addprevious(brk)
    set_page(doc.sections[-1])


def protect_template():
    """Pin the template's spacing and fonts on its own paragraphs, so the report styles set later
    (Times New Roman 12 pt, 1.5 lines) do not reflow pages 1-2."""
    for par in _template_pars():
        pf = par.paragraph_format
        if pf.line_spacing is None:
            pf.line_spacing = 1.0
        if pf.space_after is None:
            pf.space_after = Pt(0)
        if pf.space_before is None:
            pf.space_before = Pt(0)
        for r in par.runs:
            if r.font.size is None:
                r.font.size = Pt(11)
        # empty lines: keep the template's 11 pt paragraph mark instead of the report's 12 pt Normal
        ppr = par._p.get_or_add_pPr()
        if ppr.find(qn("w:rPr")) is None:
            rpr = OxmlElement("w:rPr")
            sz = OxmlElement("w:sz")
            sz.set(qn("w:val"), "22")
            rpr.append(sz)
            ppr.append(rpr)


def fill_front_pages():
    """Fill the department's Page 1-2 template (title page and certificate)."""
    for par in doc.paragraphs:
        t = par.text.strip()
        if t in ("“Title of the project”",):
            _set_par(par, f"“{TITLE}”")
        elif t == "‘Title of the project’":
            _set_par(par, f"‘{TITLE}’")
        elif t.startswith("Project ID"):
            _set_par(par, f"Project ID – {PROJECT_ID}")
    # the certificate starts on page 2, at the paragraph holding its logo (a picture-only paragraph after "CERTIFICATE"'s
    # address lines); the "100ft Ring Road" line of page 1 also carries drawings, so match on text
    pars = doc.paragraphs
    cert = next(i for i, par in enumerate(pars) if par.text.strip() == "CERTIFICATE")
    logo = max(i for i, par in enumerate(pars[:cert]) if par._p.findall(".//" + qn("w:drawing"))
               and not par.text.strip())
    pars[logo].paragraph_format.page_break_before = True
    names = "\n".join(n for n, _ in TEAM)
    for ti in (0, 2):
        t = doc.tables[ti]
        for col, vals in ((0, [n for n, _ in TEAM]), (1, [s for _, s in TEAM])):
            for par, v in zip(t.cell(0, col).paragraphs, vals):
                _set_par(par, v)
            for c in t.columns[col].cells:
                c.width = Inches(3.2 if col == 0 else 2.4)  # long names on one line
    g = doc.tables[1].cell(0, 0).paragraphs
    _set_par(g[0], GUIDE)
    if g[1].text.strip() == "Designation":
        _set_par(g[1], GUIDE_DESIG, highlight=True)
    sig = doc.tables[3].cell(0, 0).paragraphs
    _set_par(sig[1], GUIDE)
    _set_par(sig[2], GUIDE_DESIG, highlight=True)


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
    # heading 14 pt bold; paragraphs in the order the guidelines give: guide, chairperson, registrar, chancellor,
    # vice-chancellor, project coordinator, family and friends
    P("ACKNOWLEDGEMENT", align=WD_ALIGN_PARAGRAPH.CENTER, bold=True, size=14, space_after=18)
    paras = [
        f"We would like to express our gratitude to {GUIDE}, Department of Computer Science and Engineering (AI&ML), "
        "PES University, for the continuous guidance, assistance, and encouragement throughout the development of this "
        "UE23AM441A - Capstone Project Phase – 3.",
        "We take this opportunity to thank Dr. Jayashree R, Chairperson, Department of Computer Science and "
        "Engineering (AI&ML), PES University, for all the knowledge and support we have received from the department.",
        "We would like to thank Dr. Sridhar K S, Registrar, PES University, for his help.",
        "We are deeply grateful to Prof. Jawahar Doreswamy, Chancellor – PES University, for providing us various "
        "opportunities and enlightenment every step of the way.",
        "We are deeply grateful to Dr. Suryaprasad J, Vice-Chancellor, PES University, for providing us various "
        "opportunities and enlightenment every step of the way.",
        "We are grateful to the project coordinator, Dr. Chetana Srinivas, for organizing, managing, and helping with "
        "the entire process.",
        "Finally, this project could not have been completed without the continual support and encouragement we have "
        "received from our families and friends.",
    ]
    for t in paras:
        P(t)
    page_break()


ABSTRACT = [  # the guidelines allow at most 150 words
    "Vision-language models (VLMs) small enough to run beside a traffic camera can describe a scene in words, but "
    "they hallucinate objects that are not there. VIGIL is a real-time detector of these hallucinations. Every "
    "object the VLM claims is checked against an independent YOLO11n detector over the last five frames, and a "
    "sign-constrained logistic model returns a verdict with a reason in about 3 ms, while the VLM runs "
    "asynchronously so the camera path keeps 10 fps. On human-labelled AAU RainSnow footage under clean, rain, fog, "
    f"low-light and noise conditions, {pct(S['checker']['all']['hallucination_share_before'], 0)} (SmolVLM-256M) and "
    f"{pct(L['checker']['all']['hallucination_share_before'], 0)} (SmolVLM-500M) of claimed objects were absent, and "
    "the models' own confidence ranked them worse than chance. On unseen intersections VIGIL reached AUROC "
    f"{S['checker']['auroc_checker']:.2f} and {L['checker']['auroc_checker']:.2f} and cut the 500M model's false "
    f"“yes” rate from {pct(L['pope_after_check']['hallucination_rate_road_before'])} to "
    f"{pct(L['pope_after_check']['hallucination_rate_road_after'])}, keeping 94% of true claims. Emulated "
    "Raspberry Pi 5 and Jetson Orin Nano profiles fit the edge budget.",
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
    P("Traffic and city cameras increasingly carry a small computer next to the lens. Until recently that computer ran "
      "an object detector, which can only draw boxes around a fixed list of classes. A newer kind of model, the "
      "vision-language model (VLM), can instead look at a frame and answer in words: it writes a caption such as “a "
      "bus waits at the crossing while two people cross”, or answers a question such as “is there a truck in the "
      "left lane?”. Models small enough for edge hardware now exist. SmolVLM-256M and SmolVLM-500M, the two models used "
      "in this project, have a quarter and a half of a billion parameters respectively and run on a single-board "
      "computer without a data-centre GPU [1].")
    P("Words are a far richer interface than boxes, but they come with a well-known failure. VLMs **hallucinate**: they "
      "mention objects that are not in the image. A caption that invents a pedestrian or a truck is not a harmless "
      "slip on a traffic camera, because the text may trigger an alert, enter an incident log or answer an operator's "
      "search. Figure 1.1 shows three captions written by the edge models in this project on real footage from the "
      "AAU RainSnow dataset, each of which describes an object that the human annotators did not see.")
    figure(FIGL / "examples.jpg", "Real hallucinations by the edge VLMs on AAU RainSnow frames: each caption names an "
                                  "object that is not in the labelled region", 6.5)
    H2("1.2 Motivation")
    P("Hallucination in large VLMs has been studied mostly with big models, on clean photographs, offline. The setting "
      "of a roadside camera differs in three ways that make the problem worse and the usual remedies harder to apply.")
    bullets([
        "**The models are small.** An edge VLM sees the frame at a low resolution through a few hundred visual tokens, "
        "so distant people and vehicles shrink to a handful of pixels, and its language model has fewer parameters "
        "to keep its answers tied to the image.",
        "**The weather is bad.** Rain, fog, darkness and sensor noise remove visual evidence. When the image says "
        "little, the language prior (what a street usually contains) fills the gap.",
        "**The answers are needed now.** A camera produces ten or more frames a second. Remedies that rerun the model "
        "several times, retrain it, or call a large external model do not fit the time or memory budget.",
    ])
    P("A further difficulty is that the VLM cannot be asked to police itself. As Chapter 8 shows, the probability the "
      f"model assigns to its own “yes” answers separates real objects from invented ones worse than chance "
      f"(AUROC {S['checker']['auroc_vlm_p_yes']:.2f} and {L['checker']['auroc_vlm_p_yes']:.2f} for the two models). "
      "A trustworthy edge system therefore needs an independent check that is fast enough to run beside the camera.")
    H2("1.3 Evolution of the Project")
    P("The earlier phases of VIGIL worked at the level of the object detector: they studied when a detector's boxes "
      "can be trusted under poor image quality and built the streaming, evaluation and demonstration infrastructure "
      "that this phase reuses. Those phases used a simulated captioner in place of a real language model, which meant "
      "that the central claim of the project (that an edge VLM hallucinates and that the hallucinations can be "
      "caught in real time) had not been measured. Phase 3 closes that gap: it runs real edge VLMs on real labelled "
      "traffic footage, measures how often they hallucinate, and builds and evaluates the real-time detector of "
      "those hallucinations described in this report.")
    H2("1.4 Objectives")
    bullets([
        "Run a real edge-sized VLM on live traffic video and turn its output into checkable object claims.",
        "Measure how often the VLM hallucinates, against human labels, on clean footage and under rain, fog, low light "
        "and sensor noise.",
        "Design a detector of hallucinations that verifies every claimed object against independent visual evidence, "
        "gives a reason for each verdict, and adds negligible cost.",
        "Show that the complete pipeline fits the memory and time budget of representative edge boards.",
        "Deliver a live demonstration and a reproducible benchmark.",
    ], numbered=True)
    H2("1.5 Scope")
    P("The work concerns **object hallucination**: claims that an object of a given class is present. It covers the "
      "six road-user classes labelled in AAU RainSnow (person, bicycle, car, motorcycle, bus, truck) and four objects "
      "that never occur at these intersections (boat, train, airplane, horse), which serve as a sanity check. "
      "Hallucinated attributes (colours, counts) and relations (“next to”, “behind”) are outside the scope. The edge "
      "boards are profiled by emulation on the development machine; running on the physical boards is future work.")
    H2("1.6 Contributions")
    bullets([
        "**A measured account of edge-VLM hallucination on traffic cameras.** Using 770 labelled frame-and-condition "
        f"cases per model, we find that {pct(S['checker']['all']['hallucination_share_before'], 0)} (256M) and "
        f"{pct(L['checker']['all']['hallucination_share_before'], 0)} (500M) of the objects the models claim are not "
        "there, and that captions invent objects most often in low light and fog.",
        "**Evidence that the VLM cannot judge its own claims**, since its confidence ranks real objects below invented "
        "ones.",
        "**A real-time grounded hallucination detector** that checks each claim against YOLO11n detections pooled over "
        "a five-frame window, using a small sign-constrained model that explains every verdict and costs about 3 ms.",
        "**An honest evaluation**: leave-one-intersection-out testing, bootstrap confidence intervals, a feature set "
        "fixed before the full run, and a clear statement of where the approach stops working.",
        "**An edge feasibility study and a live demonstration** of the full asynchronous pipeline.",
    ])
    H2("1.7 Organisation of the Report")
    P("Chapter 2 states the problem formally and explains why hallucination happens. Chapter 3 reviews related work. "
      "Chapter 4 lists the requirements and Chapter 5 the system design. Chapter 6 describes the method and the "
      "evaluation protocol, and Chapter 7 the implementation and testing. Chapter 8 presents and discusses the results, "
      "and Chapter 9 concludes with limitations and future work.")


def ch2():
    chapter(2, "Problem Statement")
    H2("2.1 Problem Statement")
    P("Given a live video stream from a traffic camera and a vision-language model running on an edge device next to "
      "it, decide in real time, for every object the model claims to see, whether that object is actually present in "
      "the scene, and flag the claims that are not supported. The decision must be explainable to an operator, must "
      "not depend on the model judging itself, and must fit within the compute and memory of an edge board alongside "
      "the model.")
    H2("2.2 Formal Definition")
    P("Let I_t be the frame at time t and let the VLM produce a caption c_t and probe answers p_t(o) = P(“yes” | “Is "
      "there a o in the image?”) for each object class o in a vocabulary V. A **claim** is a pair (t, o) such that o "
      "is mentioned without negation in c_t, or p_t(o) ≥ 0.5. Let y(t, o) ∈ {0, 1} be the ground truth: 1 if an object "
      "of class o is labelled inside the evaluated region of I_t. A claim is a **hallucination** when y(t, o) = 0.")
    P("The detector of hallucinations computes a feature vector x(t, o) from evidence that does not come from the VLM's "
      "language output, and a score")
    equation("s(t, o) = σ( wᵀ z(x(t, o)) + b ),   z(x) = clip((x − μ) / σₓ, −3, 3)")
    P("which estimates P(y = 1 | x). A claim is flagged when s < τ. The threshold τ is chosen on training data so that "
      "a fraction r of true claims is kept; we use r = 0.95, so that the detector removes at most about one real "
      "object in twenty. The quality of the score is measured by the area under the ROC curve (AUROC) for "
      "separating true claims from hallucinations, and its effect by the share of claims that are false before and "
      "after flagged claims are removed.")
    H2("2.3 Why Hallucination Occurs")
    P("A VLM joins a vision encoder, which turns the image into a sequence of feature vectors, to a language model, "
      "which writes text conditioned on those vectors. Hallucinations arise where the two disagree and the language "
      "model wins. Several mechanisms are visible in our data.")
    bullets([
        "**Language priors.** The language model was trained on very many captions in which streets come with cars, "
        "people and trucks. When the visual evidence is weak, the most probable continuation of “a street with cars "
        "and …” is a typical object, not the one in the frame.",
        "**Limited resolution.** SmolVLM sees the frame at 512 pixels on its longest side. A pedestrian that is 40 "
        "pixels tall in the camera image covers only a few visual tokens, so the model cannot verify small objects.",
        "**Degraded images.** Rain streaks, fog, darkness and noise remove the cues that would contradict the prior, "
        "so the share of invented objects rises.",
        "**Agreement bias.** A question that names an object suggests that the object is there; small models in "
        "particular tend to answer “yes”.",
        "**Confusable classes.** A van becomes a truck and a scooter a bicycle: the model sees something vehicle-like "
        "and picks the wrong word.",
        "**No self-knowledge.** The model's confidence is produced by the same process that produces the error, so a "
        "confident prior looks exactly like a confident observation.",
    ])
    H2("2.4 Challenges")
    bullets([
        "**Ground truth.** Absence must be reliable: an object outside the annotated region, or in an ignore zone, "
        "cannot be scored. We mask every frame to its labelled region and drop unjudgeable classes.",
        "**Time budget.** The VLM needs seconds per frame on edge hardware, while the camera delivers a frame every "
        "100 ms; the check must not slow the camera path.",
        "**Weather.** The independent evidence (a detector) is also weaker in bad weather, which limits how much it "
        "can contradict the VLM.",
        "**Generalisation.** A detector of hallucinations tuned on one intersection must work on another.",
    ])
    H2("2.5 Assumptions")
    bullets([
        "The camera is fixed, and a lightweight object detector can run on every frame beside the VLM.",
        "Object classes of interest are covered by the detector's vocabulary (COCO classes for YOLO11n).",
        "AAU RainSnow labels are complete inside the masked region, apart from explicitly marked ignore regions.",
        "Edge latencies can be estimated by emulation on the development machine; memory footprints carry over.",
    ])


REFS = [
    "A. Marafioti, O. Zohar, M. Farré, M. Noyan, E. Bakouch, P. Cuenca, et al., “SmolVLM: Redefining small and "
    "efficient multimodal models,” arXiv:2504.05299, 2025.",
    "Y. Li, Y. Du, K. Zhou, J. Wang, W. X. Zhao and J.-R. Wen, “Evaluating object hallucination in large "
    "vision-language models,” in Proc. EMNLP, 2023.",
    "A. Rohrbach, L. A. Hendricks, K. Burns, T. Darrell and K. Saenko, “Object hallucination in image captioning,” in "
    "Proc. EMNLP, 2018.",
    "S. Yin, C. Fu, S. Zhao, T. Xu, H. Wang, D. Sui, et al., “Woodpecker: Hallucination correction for multimodal "
    "large language models,” arXiv:2310.16045, 2023.",
    "S. Leng, H. Zhang, G. Chen, X. Li, S. Lu, C. Miao and L. Bing, “Mitigating object hallucinations in large "
    "vision-language models through visual contrastive decoding,” in Proc. CVPR, 2024.",
    "Q. Huang, X. Dong, P. Zhang, B. Wang, C. He, J. Wang, et al., “OPERA: Alleviating hallucination in multi-modal "
    "large language models via over-trust penalty and retrospection-allocation,” in Proc. CVPR, 2024.",
    "Y. Zhou, C. Cui, J. Yoon, L. Zhang, Z. Deng, C. Finn, M. Bansal and H. Yao, “Analyzing and mitigating object "
    "hallucination in large vision-language models,” in Proc. ICLR, 2024.",
    "H. Liu, C. Li, Q. Wu and Y. J. Lee, “Visual instruction tuning,” in Proc. NeurIPS, 2023.",
    "T. Yu, Y. Yao, H. Zhang, T. He, Y. Han, G. Cui, et al., “RLHF-V: Towards trustworthy MLLMs via behavior "
    "alignment from fine-grained correctional human feedback,” in Proc. CVPR, 2024.",
    "Z. Sun, S. Shen, S. Cao, H. Liu, C. Li, Y. Shen, et al., “Aligning large multimodal models with factually "
    "augmented RLHF,” arXiv:2309.14525, 2023.",
    "A. Gunjal, J. Yin and E. Bas, “Detecting and preventing hallucinations in large vision language models,” in "
    "Proc. AAAI, 2024.",
    "J. Wang, Y. Wang, G. Xu, J. Zhang, Y. Gu, H. Jia, et al., “AMBER: An LLM-free multi-dimensional benchmark for "
    "MLLMs hallucination evaluation,” arXiv:2311.07397, 2023.",
    "T. Guan, F. Liu, X. Wu, R. Xian, Z. Li, X. Liu, et al., “HallusionBench: An advanced diagnostic suite for "
    "entangled language hallucination and visual illusion in large vision-language models,” in Proc. CVPR, 2024.",
    "S. Liu, Z. Zeng, T. Ren, F. Li, H. Zhang, J. Yang, et al., “Grounding DINO: Marrying DINO with grounded "
    "pre-training for open-set object detection,” in Proc. ECCV, 2024.",
    "G. Jocher and J. Qiu, “Ultralytics YOLO11,” 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár and C. L. Zitnick, “Microsoft COCO: "
    "Common objects in context,” in Proc. ECCV, 2014.",
    "J. Lin, H. Yin, W. Ping, Y. Lu, P. Molchanov, A. Tao, et al., “VILA: On pre-training for visual language "
    "models,” in Proc. CVPR, 2024.",
    "C. H. Bahnsen and T. B. Moeslund, “Rain removal in traffic surveillance: Does it matter?” IEEE Trans. "
    "Intelligent Transportation Systems, vol. 20, no. 8, pp. 2802–2819, 2019.",
    "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and "
    "perturbations,” in Proc. ICLR, 2019.",
    "C. Michaelis, B. Mitzkus, R. Geirhos, E. Rusak, O. Bringmann, A. S. Ecker, M. Bethge and W. Brendel, "
    "“Benchmarking robustness in object detection: Autonomous driving when winter is coming,” arXiv:1907.07484, 2019.",
    "C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. ICML, 2017.",
    "R. H. Byrd, P. Lu, J. Nocedal and C. Zhu, “A limited memory algorithm for bound constrained optimization,” SIAM "
    "J. Scientific Computing, vol. 16, no. 5, pp. 1190–1208, 1995.",
    "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. Chapman & Hall, 1993.",
    "B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam and D. Kalenichenko, “Quantization and "
    "training of neural networks for efficient integer-arithmetic-only inference,” in Proc. CVPR, 2018.",
    "T. Wolf, L. Debut, V. Sanh, J. Chaumond, C. Delangue, A. Moi, et al., “Transformers: State-of-the-art natural "
    "language processing,” in Proc. EMNLP: System Demonstrations, 2020.",
    "A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, et al., “PyTorch: An imperative style, "
    "high-performance deep learning library,” in Proc. NeurIPS, 2019.",
    "Raspberry Pi Ltd., “Raspberry Pi 5 product brief,” 2023. NVIDIA, “Jetson Orin Nano series data sheet,” 2023.",
]


def ch3():
    chapter(3, "Literature Review")
    P("This chapter reviews work on small vision-language models, on measuring and reducing object hallucination, and "
      "on the detectors and datasets that the proposed system builds on. It closes by identifying the gap that VIGIL "
      "addresses.")
    H2("3.1 Vision-Language Models and Small Models for the Edge")
    P("Instruction-tuned VLMs such as LLaVA connect a pretrained image encoder to a large language model through a "
      "projection layer and are trained to follow visual instructions [8]. These models have billions of parameters. "
      "Several families target smaller devices: VILA was designed with edge deployment on NVIDIA Jetson in mind [17], "
      "and SmolVLM reduces the model to 256M–2B parameters by shrinking the language model, compressing visual tokens "
      "with pixel shuffling and limiting image resolution [1]. These choices make on-device inference possible, but "
      "they also reduce how much visual detail reaches the language model, which is one reason small models "
      "hallucinate.")
    H2("3.2 Measuring Object Hallucination")
    P("Rohrbach et al. introduced the CHAIR metrics for captioning: CHAIR_i is the fraction of mentioned objects that "
      "are not in the image, and CHAIR_s the fraction of captions with at least one such object [3]. POPE turned the "
      "question around and asks the model yes/no questions about objects that are present and about sampled absent "
      "objects, reporting accuracy, precision, recall and the share of “yes” answers [2]. Later benchmarks extend "
      "these ideas to attributes and relations (AMBER [12]) and to visual illusions and language-dominated errors "
      "(HallusionBench [13]). All of them use clean photographs and offline evaluation; none studies traffic cameras, "
      "bad weather or edge models. We adopt CHAIR and POPE-style probes and apply them to labelled surveillance "
      "footage under controlled degradations.")
    H2("3.3 Reducing Hallucination at Decoding Time")
    P("Visual contrastive decoding (VCD) compares the model's next-token distribution on the real image with that on a "
      "distorted copy and down-weights tokens that the language prior favours regardless of the image [5]. OPERA "
      "penalises attention patterns that over-trust a few summary tokens and can roll back the decoder [6]. Both "
      "reduce hallucination without retraining, but they need access to the decoder, multiply the decoding cost, and "
      "change what the model says rather than telling the operator which statements to doubt.")
    H2("3.4 Reducing Hallucination by Training")
    P("Another line retrains the model with feedback on hallucinated content: LLaVA-RLHF augments reward modelling "
      "with factual information [10], and RLHF-V collects fine-grained human corrections [9]. These methods improve "
      "the model itself but need large datasets and compute, must be repeated for every new model, and do not "
      "guarantee that the remaining errors are visible to the user.")
    H2("3.5 Post-hoc Detection and Correction")
    P("Closest to our work are methods that inspect the output after generation. LURE trains a revisor that rewrites "
      "captions using statistics linked to hallucination such as object co-occurrence, uncertainty and position in "
      "the sentence [7]. M-HalDetect provides sentence-level hallucination labels and trains reward models to detect "
      "hallucinated content [11]. Woodpecker extracts the objects in an answer, verifies them with an open-set "
      "detector (Grounding DINO [14]) and visual question answering, and then corrects the answer with a large "
      "language model [4]. Woodpecker shows that detector-grounded verification works, but it runs offline on single "
      "images and relies on large models for verification and correction, which rules it out on an edge board.")
    H2("3.6 Real-Time Object Detection")
    P("Single-stage detectors of the YOLO family run in tens of milliseconds on embedded GPUs and CPUs; YOLO11n, the "
      "nano variant used here, has about 2.6 million parameters and covers the 80 COCO classes [15], [16]. A detector "
      "is a natural source of independent evidence for a VLM: it is trained only to localise objects, so it has no "
      "language prior, and it can run on every frame. Open-vocabulary detectors such as Grounding DINO cover more "
      "classes but are much slower [14].")
    H2("3.7 Robustness and Adverse-Weather Data")
    P("Benchmarks of common corruptions show that image classifiers and detectors lose accuracy under noise, blur, "
      "weather and digital artefacts [19], [20]. The AAU RainSnow dataset provides real traffic-surveillance footage "
      "recorded in rain and snow at seven Danish intersections, with object annotations and per-camera masks of the "
      "annotated region [18]. Confidence scores of neural networks are also known to be poorly calibrated [21], which "
      "anticipates our finding that a VLM's confidence is a poor guide to its own correctness.")
    H2("3.8 Summary and Research Gap")
    P("Table 3.1 summarises the most relevant approaches. Existing methods either change the model (training, "
      "decoding) or verify its output with large models offline. None measures hallucination of edge VLMs on "
      "surveillance video in bad weather, and none provides a per-claim, explained verdict within an edge real-time "
      "budget. VIGIL targets this gap.")
    table([
        ["Approach", "Idea", "Real time", "Edge", "Uses video", "Per-claim verdict", "No retraining"],
        ["VCD [5], OPERA [6]", "Modify decoding", "No (2× decode)", "No", "No", "No", "Yes"],
        ["RLHF-V [9], LLaVA-RLHF [10]", "Retrain with feedback", "–", "No", "No", "No", "No"],
        ["LURE [7]", "Rewrite caption with a revisor", "No", "No", "No", "Partly", "Yes"],
        ["Woodpecker [4]", "Detector + LLM verification and correction", "No", "No", "No", "Yes", "Yes"],
        ["POPE [2], CHAIR [3]", "Benchmarks", "–", "–", "No", "–", "–"],
        ["VIGIL (this work)", "Detector-grounded checker over a 5-frame window", "Yes (~3 ms)", "Yes", "Yes", "Yes",
         "Yes"],
    ], [1.35, 1.65, 0.75, 0.5, 0.6, 0.75, 0.7], "Comparison of related approaches", font_size=8.5)


def ch4():
    chapter(4, "Project Requirements Specification")
    H2("4.1 Purpose and Intended Users")
    P("The system checks the object claims of an edge vision-language model watching a traffic camera and tells an "
      "operator which claims are supported by the scene. Its users are traffic-control operators who read the VLM's "
      "descriptions and alerts, system integrators who deploy VLMs on edge boards, and researchers who need a "
      "reproducible measure of edge-VLM hallucination.")
    H2("4.2 Product Perspective")
    P("VIGIL is a software layer that sits beside an existing VLM on the edge device. It does not modify or retrain the "
      "VLM; it reads the VLM's caption and probe answers, runs its own lightweight detector on the same video, and "
      "returns a verdict for every claim. A web dashboard shows the stream, the caption with each claimed object "
      "highlighted, the verdicts and the edge budget.")
    H2("4.3 Functional Requirements")
    table([
        ["ID", "Requirement", "Priority"],
        ["FR1", "Read video from a file or camera stream and process it at a configurable stride", "High"],
        ["FR2", "Run an edge VLM to produce a one-sentence caption and yes/no probe answers for a frame", "High"],
        ["FR3", "Extract object claims from the caption, handling plurals, synonyms and negation", "High"],
        ["FR4", "Run an object detector on every processed frame and keep a 5-frame evidence window", "High"],
        ["FR5", "Score every claim and label it grounded, unconfirmed or hallucination, with a reason", "High"],
        ["FR6", "Run the VLM asynchronously so that the detector path keeps the camera frame rate", "High"],
        ["FR7", "Stream frames, detections, captions and verdicts to a browser dashboard", "Medium"],
        ["FR8", "Apply optional degradations (rain, fog, low light, noise, blur, compression) for testing", "Medium"],
        ["FR9", "Benchmark hallucination on a labelled dataset and train the checker from it", "High"],
        ["FR10", "Profile memory and latency for edge-board configurations", "Medium"],
    ], [0.6, 4.9, 0.8], "Functional requirements", font_size=9.5)
    H2("4.4 Non-Functional Requirements")
    table([
        ["ID", "Category", "Requirement"],
        ["NFR1", "Performance", "Detector + checker under 100 ms per frame (10 fps) on the target boards"],
        ["NFR2", "Performance", "Checker under 10 ms per VLM answer"],
        ["NFR3", "Memory", "VLM + detector + checker within board RAM after a 1.5 GB operating-system reserve"],
        ["NFR4", "Explainability", "Every flagged claim carries a human-readable reason"],
        ["NFR5", "Generalisation", "Evaluated on intersections not used for training"],
        ["NFR6", "Reliability", "Keep about 95% of true claims at the default threshold"],
        ["NFR7", "Portability", "Model-agnostic: works with any VLM that returns text and yes/no probabilities"],
        ["NFR8", "Reproducibility", "Seeded degradations; every result regenerated by a single command"],
        ["NFR9", "Security", "Only whitelisted video paths and file types are served or accepted"],
    ], [0.6, 1.3, 4.4], "Non-functional requirements", font_size=9.5)
    H2("4.5 Hardware and Software Requirements")
    table([
        ["Item", "Development", "Target edge boards"],
        ["Processor", "Apple M3 (8-core CPU, 10-core GPU)", "Raspberry Pi 5: 4× Cortex-A76; Jetson Orin Nano: 6× "
                                                             "Cortex-A78AE + 1024-core Ampere GPU"],
        ["Memory", "8 GB unified", "4–8 GB"],
        ["Storage", "~3 GB for models and data", "~2 GB for models"],
        ["Operating system", "macOS 15", "Raspberry Pi OS / JetPack (Linux)"],
        ["Software", "Python 3.12, PyTorch 2, Transformers 5, Ultralytics, OpenCV, SciPy, scikit-learn, FastAPI, "
                     "React", "same Python stack"],
    ], [1.2, 2.4, 2.7], "Hardware and software requirements", font_size=9.5)
    H2("4.6 Data Requirements")
    table([
        ["Data", "Use", "Details"],
        ["AAU RainSnow", "Benchmark and checker training", "22 clips, 7 intersections, rain and snow, day and night; "
                                                            "COCO-style labels; region masks"],
        ["AAU source videos", "Evidence window", "Previous frames for the 5-frame detector window"],
        ["SmolVLM-256M / 500M", "Edge VLMs", "Hugging Face weights, Apache-2.0"],
        ["YOLO11n", "Evidence detector", "COCO-pretrained weights"],
    ], [1.5, 1.7, 3.1], "Data and model requirements", font_size=9.5)
    H2("4.7 Constraints, Assumptions and Risks")
    bullets([
        "**Constraint:** no physical edge board was available, so board latencies are emulated.",
        "**Constraint:** the dataset labels only road users, which bounds the classes that can be scored.",
        "**Risk:** the detector also degrades in bad weather; mitigated by the temporal window and by reporting the "
        "failure cases explicitly.",
        "**Risk:** overfitting the checker to one site; mitigated by leave-one-intersection-out evaluation.",
    ])


def ch5():
    chapter(5, "System Design")
    H2("5.1 High-Level Design")
    P("Figure 5.1 shows the architecture. A camera stream feeds two paths. The fast path runs YOLO11n on every "
      "processed frame and keeps the detections of the last five frames. The slow path sends the newest frame to an "
      "edge VLM running in a background worker, which returns a caption and probe answers. When the VLM answers, its "
      "claims are extracted and passed to the checker together with the current evidence window, and each claim "
      "receives one of three verdicts.")
    figure(FIGL / "architecture.png", "High-level architecture of VIGIL", 4.6)
    H3("5.1.1 Design Principles")
    bullets([
        "**Independent evidence.** The verdict relies on a model with no language prior; the VLM's own confidence is "
        "only one input and may only raise trust.",
        "**Never block the camera.** The VLM is slow, so it runs asynchronously; the per-frame path contains only the "
        "detector and bookkeeping.",
        "**Explain every verdict.** The checker reports the evidence that pulled its score down.",
        "**Plug-in.** Any VLM that returns text and yes/no probabilities can be checked without retraining.",
    ])
    H2("5.2 Real-Time Data Flow")
    P("Figure 5.2 shows the timing. The detector processes every frame within about 20–45 ms. A VLM job (caption plus "
      "ten probes) takes seconds, so by the time it finishes the camera has moved on by several frames. The checker "
      "therefore evaluates the claims against the evidence window ending at the latest frame, and the interface "
      "states how many frames old each VLM answer is. Pooling the detector over the window lets a briefly occluded "
      "or rain-hidden object still count as evidence.")
    figure(FIGL / "timeline.png", "Asynchronous timing: detector on every frame, VLM jobs in the background, checker on "
                                  "each VLM answer", 6.4)
    H2("5.3 Low-Level Design")
    H3("5.3.1 Module Decomposition")
    table([
        ["Module", "Responsibility", "Key items"],
        ["uaev/lvlm/vlm.py", "Load and run the edge VLM", "EdgeVLM.caption(), EdgeVLM.probe(), CAPTION_PROMPT, "
                                                         "PROBE_PROMPT"],
        ["uaev/lvlm/claims.py", "Turn text into object claims", "LEXICON, extract_claims(), asserted_objects()"],
        ["uaev/lvlm/checker.py", "Evidence features, trained scorer, verdicts", "detector_evidence(), ClaimVerifier, "
                                                                            "HallucinationChecker, Verdict"],
        ["uaev/lvlm/live.py", "Real-time stream service", "window_evidence(), analyse(), /api/lvlm/stream"],
        ["uaev/lvlm/bench.py", "Benchmark, evidence window, report", "aau_frames(), run(), window_pass(), "
                                                                     "evaluate_model()"],
        ["uaev/lvlm/edge.py", "Edge-board profiles", "PROFILES, run_profile()"],
        ["uaev/detector.py, degrade.py", "YOLO wrapper, seeded degradations", "YoloDetector, apply_corruption()"],
        ["ui/src/pages/LvlmChecker.tsx", "Dashboard page", "video canvas, caption highlighting, verdict list"],
    ], [1.9, 1.9, 2.5], "Modules of the system", font_size=9)
    H3("5.3.2 Core Data Structures")
    table([
        ["Structure", "Fields", "Meaning"],
        ["Claim", "obj, word, span, negated", "One object mention in a caption"],
        ["ClaimVerifier", "features, mean, std, coef, intercept, threshold", "Trained scorer, saved as JSON per model"],
        ["Verdict", "obj, source, p_yes, p_real, hallucination, reason, evidence", "Decision for one claim"],
        ["BenchFrame", "key, clip, site, image, present, unjudgeable", "Masked AAU frame with its truth"],
    ], [1.3, 2.5, 2.5], "Core data structures", font_size=9.5)
    H3("5.3.3 Evidence Features")
    P("Table 5.3 lists the features computed for every claim. The detector features are taken as the maximum over the "
      "five-frame window.")
    table([
        ["Feature", "Definition", "Sign constraint"],
        ["vlm_logit", "log-odds of the VLM's P(yes) (1.0 for a caption mention)", "≥ 0"],
        ["det_max", "highest detector confidence for the claimed class", "≥ 0"],
        ["det_count", "log(1 + number of boxes of the class with confidence ≥ 0.25)", "≥ 0"],
        ["det_sum", "sum of confidences of boxes of the class", "≥ 0"],
        ["det_other_vehicle", "highest confidence of a different vehicle class (car/truck/bus/motorcycle)", "free"],
    ], [1.4, 3.8, 1.1], "Evidence features used by the deployed checker", font_size=9.5)
    H3("5.3.4 Service Interface")
    table([
        ["Endpoint", "Method", "Purpose"],
        ["/api/lvlm/models", "GET", "Available VLMs, whether a trained checker exists, edge profiles"],
        ["/api/lvlm/results", "GET", "Benchmark results and edge profiles as JSON"],
        ["/api/lvlm/stream", "GET (SSE)", "Live stream: frames, detections, VLM answers and verdicts. Parameters: "
                                          "video, model, corruption, severity, start, frames, stride"],
        ["/api/videos", "GET / POST", "List or upload clips"],
        ["/api/health", "GET", "Service status and detector device"],
    ], [1.6, 1.0, 3.7], "Service endpoints", font_size=9.5)
    H2("5.4 Detailed Design")
    H3("5.4.1 Deployment")
    figure(FIGL / "deployment.png", "Deployment on an edge device with a browser dashboard", 6.3)
    P("All models run on the edge device. The FastAPI service streams JSON messages to the browser with server-sent "
      "events; a single lock serialises VLM calls so that two viewers cannot overload the device.")
    H3("5.4.2 Error Handling and Security")
    bullets([
        "Video paths are resolved against a whitelist of data folders; anything else returns HTTP 404.",
        "Uploads are restricted to video types and must decode, otherwise HTTP 400.",
        "If the VLM libraries or checker weights are missing, the VLM tab is disabled and the rest of the service "
        "keeps working.",
        "A VLM failure on one frame is reported in the stream and the next frame is processed normally.",
    ])
    H3("5.4.3 User Interface")
    P("The dashboard lets the user choose a clip, a VLM size and an optional degradation. It shows the frame with the "
      "detector boxes, the VLM caption with claimed objects coloured by verdict (green grounded, amber unconfirmed, "
      "red hallucination), a verdict list with the VLM's confidence, the checker's probability and the reason, running "
      "counts, an alert log and the edge budget.")
    H2("5.5 Design Alternatives Considered")
    table([
        ["Alternative", "Why it was not chosen"],
        ["Trust the VLM's own confidence", "Measured AUROC below 0.5: confidence is highest on hallucinations"],
        ["Ask the VLM to verify itself", "Same priors produce the same errors; doubles VLM time"],
        ["Open-vocabulary detector (Grounding DINO)", "Too slow for every frame on edge hardware"],
        ["Contrastive decoding (VCD)", "Needs decoder access and doubles generation cost; gives no per-claim verdict"],
        ["Single-frame evidence", "Measured lower AUROC than the 5-frame window"],
        ["Unconstrained classifier", "Could learn that a stronger detection lowers trust; harder to explain"],
    ], [2.2, 4.1], "Design alternatives", font_size=9.5)


def ch6():
    chapter(6, "Proposed Methodology")
    H2("6.1 Overview")
    P("The method has four parts: (1) obtain object claims from an edge VLM, (2) collect independent evidence for each "
      "claimed object from a real-time detector, (3) score each claim with a small model trained on human labels, and "
      "(4) evaluate the whole pipeline on labelled traffic footage under controlled degradations and on emulated edge "
      "hardware.")
    H2("6.2 Edge VLM and Prompting")
    P("We use SmolVLM-256M-Instruct and SmolVLM-500M-Instruct [1] through the Hugging Face Transformers library [25]. "
      "To keep inference within an edge budget the image is resized so that its longest side is 512 pixels and image "
      "splitting into tiles is disabled; with tiling the model received several hundred extra tokens and sometimes "
      "described the tiles as separate pictures. Two prompts are used:")
    bullets([
        "**Caption:** “Describe this traffic camera image in one sentence. Mention the objects you can see.” "
        "(greedy decoding, at most 48 new tokens).",
        "**Probe:** “Is there a {object} in the image? Answer yes or no.” for ten objects: the six road classes and "
        "four impossible objects.",
    ])
    P("For a probe we do not parse generated text. We take the softmax of the first answer token restricted to the "
      "tokens for “Yes” and “No”, which gives a probability P(yes) in one forward pass. Probes for one frame are "
      "batched with left padding.")
    H2("6.3 Claim Extraction")
    P("Captions are converted into claims by a lexicon that maps words to canonical classes, for example “pedestrian”, "
      "“woman” and “cyclist” to person, and “lorry” and “pickup” to truck. Plurals are handled by stripping “s” or "
      "“es”. A mention is negated when a negation word (“no”, “without”, “none”, …) occurs among the three preceding "
      "words in the same clause, so “an empty street with no cars” produces no car claim. Phrases such as “traffic "
      "light” and “traffic camera” are excluded, because they are not vehicle claims. A probe produces a claim when "
      "P(yes) ≥ 0.5.")
    P("The four impossible objects act as a built-in control: any claim of a boat, train, airplane or horse at these "
      "road intersections is a hallucination by construction.")
    H2("6.4 Detector Evidence over a Temporal Window")
    P("YOLO11n [15] runs on every processed frame at 640 pixels with a confidence floor of 0.10. For a claimed class o, "
      "the evidence features of Table 5.3 are computed for each frame and the element-wise maximum over the last "
      "W = 5 processed frames (stride 3, i.e. about 1.5 s of video) is used:")
    equation("e_k(t, o) = max_{t−W < u ≤ t} f_k(D(I_u), o)")
    P("A generic “vehicle” claim uses all vehicle classes. The confusable-class feature records whether the detector "
      "sees a different vehicle class, so that “truck” claims on a car can be explained.")
    H2("6.5 Sign-Constrained Checker")
    P("The checker is a logistic regression on standardised and clipped features (Equation 2.1). Its weights are "
      "estimated by minimising the regularised log-loss")
    equation("L(w, b) = Σᵢ [ log(1 + e^{zᵢ}) − yᵢ zᵢ ] + ‖w‖² / (2C),   zᵢ = wᵀxᵢ + b")
    P("with L-BFGS-B [22] subject to w_k ≥ 0 for the VLM log-odds and the three detector-strength features. The "
      "constraint encodes the physical meaning of the evidence: a stronger detection or a more confident VLM may never "
      "lower the probability that an object is present. The free weight on the confusable-class feature may be "
      "negative. The threshold τ is the 5th percentile of scores of true claims in the training data, so that 95% of "
      "true claims are kept.")
    P("A claim with s ≥ τ and detector support (det_max ≥ 0.10) is **grounded**; one with s ≥ τ but no detector "
      "support is **unconfirmed** (not contradicted, but not confirmed either); one with s < τ is a "
      "**hallucination**. The reason given for a hallucination is “no {object} found by the detector” when the "
      "detector is silent, “the detector sees a different vehicle class” when the confusable feature fires, and "
      "otherwise the feature whose weighted contribution is lowest.")
    H2("6.6 Dataset and Ground Truth")
    P("We use AAU RainSnow [18], which provides traffic-surveillance clips from seven intersections in Aalborg, "
      "recorded in rain and snow by day and night, with COCO-style labels. Five frames are sampled evenly from each of "
      "the 22 clips, giving 110 frames. Each frame is masked to the clip's annotated region, so that an object outside "
      "the region cannot be mistaken for a hallucination, and a class with an ignore region inside the mask is treated "
      "as unjudgeable for that frame. A claim is true if the class is labelled inside the mask, and false otherwise.")
    P("Each frame is evaluated under seven conditions (Figure 6.1): clean, synthetic rain at severities 1, 3 and 5, fog "
      "3, low light 3 and Gaussian noise 3, added on top of the real weather with a fixed seed per frame and condition. "
      "The region outside the mask is kept black after degradation. This gives 770 cases per model.")
    figure(FIGL / "conditions.jpg", "One masked AAU RainSnow frame under the seven benchmark conditions", 6.4)
    H2("6.7 Evaluation Protocol and Metrics")
    bullets([
        "**POPE-style probes [2]:** hallucination rate (share of “yes” answers to absent road objects), “yes” rate on "
        "impossible objects, recall on present objects, and yes-ratio.",
        "**CHAIR [3]:** CHAIR_i (share of caption object mentions that are false) and CHAIR_s (share of captions that "
        "mention at least one object and contain at least one false one).",
        "**Checker quality:** AUROC for separating true claims from hallucinations, share of hallucinations caught, "
        "share of true claims wrongly flagged, and share of claims that are false before and after the check.",
        "**Leave-one-intersection-out:** the checker is trained on six intersections and tested on the seventh, in "
        "turn, so every reported score comes from an intersection unseen in training.",
        "**Uncertainty:** 95% confidence intervals from 1,000 bootstrap resamples of clips [23].",
        "**Pre-registration of the feature set:** the deployed evidence-only feature set was chosen on a 30-frame "
        "pilot run before the full benchmark, and is reported even where another variant scored higher.",
    ])
    H2("6.8 Edge Profiling")
    P("Four board configurations are described from their published specifications [27]: Raspberry Pi 5 (8 GB) in "
      "fp32 and with int8 dynamic quantisation of the VLM's linear layers [24], NVIDIA Jetson Orin Nano (8 GB, fp16) "
      "and Jetson Nano (4 GB, fp16). CPU boards are emulated with the board's thread count on the development CPU and "
      "GPU boards with the development GPU in fp16. For each configuration and model we measure, on 12 AAU frames, the "
      "median caption, probe, detector and checker times and the memory footprint, and check two budgets: the "
      "footprint must fit in RAM minus a 1.5 GB system reserve, and the detector plus checker must fit in 100 ms (10 "
      "fps). All latencies are labelled as emulated.")
    H2("6.9 Baselines")
    bullets([
        "**VLM confidence only:** a checker trained on the VLM's log-odds alone, i.e. trusting the model's own score.",
        "**Detector only:** a checker on the detector-strength features alone.",
        "**Checker with single-frame evidence:** the deployed checker without the temporal window.",
        "**Checker with quality cues:** the deployed features plus brightness, sharpness and noise of the frame.",
    ])


def ch7():
    chapter(7, "Implementation and Pseudocode")
    H2("7.1 Technology Stack")
    P("The system is written in Python 3.12 as the uaev.lvlm package. The VLMs run through Hugging Face Transformers on "
      "PyTorch [25], [26], using the Apple MPS GPU or the CPU on the development laptop. YOLO11n runs through "
      "Ultralytics. The checker is trained with SciPy's L-BFGS-B and evaluated with scikit-learn. The service uses "
      "FastAPI with server-sent events, and the dashboard React, Vite and Tailwind CSS.")
    H2("7.2 Core Algorithms")
    algorithm("Real-time loop (live.py stream)", [
        "Input : video V, VLM M, checker C, stride k, window W = 5",
        "window <- empty; job <- none",
        "for each k-th frame I_t of V:",
        "    dets <- YOLO11n(I_t)",
        "    window <- last W of (window + [dets])",
        "    if job is finished:",
        "        result <- job.result      # caption, probes, verdicts",
        "        send result with its age (t - job.frame) to the dashboard",
        "        job <- none",
        "    if job is none:",
        "        job <- submit analyse(M, C, copy(I_t), copy(window)) to worker",
        "    send frame, dets, latency to the dashboard",
        "    sleep to keep the camera rate (real-time mode)",
    ])
    algorithm("Analyse one frame (live.py analyse)", [
        "Input : frame I, evidence window w",
        "cap    <- M.caption(I)                 # one sentence",
        "p      <- M.probe(I, road + impossible objects)",
        "claims <- {o: p[o] if p[o] >= 0.5} + {o: 1.0 for o in asserted_objects(cap)}",
        "for each claimed object o:",
        "    x <- [logit(p[o]), max over w of detector features for o]",
        "    s <- sigmoid(coef . clip((x - mean) / std, -3, 3) + intercept)",
        "    if s < threshold: verdict <- HALLUCINATION, reason <- explain(x)",
        "    else if det_max >= 0.10: verdict <- GROUNDED",
        "    else: verdict <- UNCONFIRMED",
        "return caption, claims, verdicts, timings",
    ])
    algorithm("Claim extraction (claims.py extract_claims)", [
        "for each word (or 'traffic light' / 'traffic sign' phrase) in the caption:",
        "    o <- LEXICON[word] or LEXICON[word minus 's' / 'es']",
        "    if o is none or the phrase starts with 'traffic': continue",
        "    clause <- text since the last , . ; : ! ?",
        "    negated <- any negation word in the last 3 words of clause",
        "    emit Claim(o, word, span, negated)",
    ])
    algorithm("Benchmark and checker training (bench.py)", [
        "for each model, frame F (masked) and condition c:",
        "    I <- degrade(F, c, seed(F, c)); keep masked region black",
        "    record caption, probes, YOLO detections, quality",
        "window pass: for each F and c, run YOLO on the 4 previous video frames",
        "    (stride 3) with the same mask and degradation; keep the max evidence",
        "claims <- all probe 'yes' and caption mentions with a judgeable truth",
        "for each intersection s:",
        "    fit ClaimVerifier on claims from other intersections",
        "    tau <- 5th percentile of training scores of true claims",
        "    score and flag the claims of s",
        "report POPE, CHAIR, AUROC, caught / flagged shares, bootstrap CIs",
        "fit the deployable verifier on all claims and save it as JSON",
    ])
    H2("7.3 Application")
    P("The VLM checker page of the dashboard (Figure 7.1) streams the chosen clip at 10 fps with the YOLO11n boxes. The "
      "caption of the latest VLM answer is shown with every claimed object highlighted, and each claim is listed with "
      "its source (caption, probe or both), the VLM's confidence, the checker's probability and the reason. The panel "
      "header shows which frame the VLM analysed, how many frames ago that was, and the caption, probe and check "
      "times.")
    figure(FIGL / "ui_demo.png", "Live VLM checker: detector boxes, caption with claimed objects, and per-claim verdicts",
           4.8)
    H2("7.4 Testing")
    H3("7.4.1 Test Strategy")
    table([
        ["Level", "What is tested", "Tool", "Result"],
        ["Unit", "Claim extraction (plurals, negation, traffic light, impossible objects), detector evidence per class "
                 "and vehicle group, window maximum, verifier sign constraints and 95% keep rate, verdict reasons, "
                 "edge profiles", "pytest", "pass"],
        ["Integration", "Stream endpoint with the real VLM; service endpoints, uploads, path handling", "browser, "
                                                                                                   "pytest", "pass"],
        ["Benchmark", "Video-frame alignment for the evidence window (mean pixel difference minimal at offset −1)",
         "script", "pass"],
        ["Performance", "Caption, probe, detector and checker timings per edge profile", "edge.py", "see Ch. 8"],
        ["User interface", "Model and clip switching, verdict colours, caption highlighting", "in-app browser", "pass"],
    ], [1.0, 3.3, 1.2, 0.8], "Test strategy", font_size=9)
    table([
        ["Test case", "Input", "Expected", "Actual"],
        ["Plural claims", "“Two cars and a bus wait while pedestrians cross.”", "car, bus, person", "as expected"],
        ["Negation", "“An empty street with no people and no cars …”", "no claims", "as expected"],
        ["Traffic light", "“… only a traffic light.”", "no vehicle claim", "as expected"],
        ["Impossible object", "“A boat floats past a truck.”", "boat, truck", "as expected"],
        ["Vehicle group", "car 0.8, truck 0.6", "car det_max 0.8, other-vehicle 0.6", "as expected"],
        ["Window maximum", "car 0.2, none, car 0.7", "det_max 0.7", "as expected"],
        ["Sign constraint", "synthetic claims", "weights ≥ 0, ≥ 94% true kept", "as expected"],
        ["Flag with reason", "bus claimed, only a car detected", "bus flagged, reason mentions detector",
         "as expected"],
    ], [1.3, 2.1, 1.8, 1.0], "Representative test cases", font_size=9)
    P("The automated suite for the package (61 tests, including the 8 checker tests) passes. Three legacy test files "
      "from an earlier prototype import modules that no longer exist, and one legacy timing test of that prototype's "
      "API fails on the development machine; these are outside the delivered system.")
    H2("7.5 Reproducibility")
    P("Every degradation is seeded by the clip, frame and condition, the benchmark is resumable, and every table and "
      "figure in Chapter 8 is regenerated from the stored records by the commands in Appendix B.")


def _pope_row(m, cond, lab):
    p, c = R_[m]["pope"][cond], R_[m]["chair"][cond]
    return [lab, pct(p["hallucination_rate_road"]), pct(p["hallucination_rate_impossible"]), pct(p["recall"]),
            pct(p["yes_ratio"]), pct(c["CHAIR_i"]), pct(c["CHAIR_s"])]


def ch8():
    chapter(8, "Results and Discussion")
    H2("8.1 Experimental Setup")
    P(f"Both models were run on all 110 frames under all seven conditions ({S['records']} cases each) on the "
      "development machine's GPU. Median times there were "
      f"{S['latency_ms']['caption_median']:.0f} ms per caption and {S['latency_ms']['probe10_median']:.0f} ms for ten "
      f"probes for SmolVLM-256M, and {L['latency_ms']['caption_median']:.0f} ms and "
      f"{L['latency_ms']['probe10_median']:.0f} ms for SmolVLM-500M. The probes and captions produced "
      f"{S['checker']['all']['claims']} judgeable claims for the 256M model and {L['checker']['all']['claims']} for "
      "the 500M model, which says more “yes”.")
    H2("8.2 How Often the Edge VLMs Hallucinate")
    P("Table 8.1 reports the POPE-style and CHAIR metrics. Both models hallucinate, in different ways. SmolVLM-256M "
      f"rarely says “yes”: it answers yes to only {pct(S['pope']['all']['hallucination_rate_road'])} of absent road "
      f"objects but finds only {pct(S['pope']['all']['recall'])} of present ones. SmolVLM-500M finds far more objects "
      f"(recall {pct(L['pope']['all']['recall'])}) but also answers yes to "
      f"{pct(L['pope']['all']['hallucination_rate_road'])} of absent ones. In captions, "
      f"{pct(S['chair']['all']['CHAIR_s'])} (256M) and {pct(L['chair']['all']['CHAIR_s'])} (500M) of captions that "
      "mention objects invent at least one. Impossible objects are rarely claimed, which shows that the errors are "
      "plausible street objects suggested by the context rather than random words.")
    rows = [["Model / condition", "Halluc. rate (absent road obj.)", "“Yes” to impossible obj.", "Recall", "Yes-ratio",
             "CHAIR_i", "CHAIR_s"]]
    for m, nm in (("smolvlm-256m", "256M"), ("smolvlm-500m", "500M")):
        rows.append(_pope_row(m, "all", f"{nm}: all"))
        for c, lab in COND_LABELS:
            rows.append(_pope_row(m, c, f"{nm}: {lab}"))
    table(rows, [1.4, 1.0, 0.9, 0.75, 0.75, 0.7, 0.75], "Probe and caption hallucination by model and condition",
          font_size=8.5, align_right_cols=(1, 2, 3, 4, 5, 6))
    figure(FIGL / "pope_by_condition.png", "Probe hallucination rate (left) and recall (right) by condition", 6.4)
    figure(FIGL / "chair_by_condition.png", "Share of captions with at least one invented object, by condition", 6.0)
    P("Degradation changes the errors in an informative way (Figures 8.1 and 8.2). Heavy rain makes both models more "
      "cautious: they say less, so recall and the number of invented objects fall together. Low light and fog do the "
      f"opposite for captions: the share of captions with an invented object rises to "
      f"{pct(S['chair']['low_light-3']['CHAIR_s'])} for the 256M model in low light and "
      f"{pct(L['chair']['fog-3']['CHAIR_s'])} for the 500M model in fog. This is the pattern expected when the image "
      "carries less evidence and the language prior fills the gap.")
    H2("8.3 Can the VLM Judge Its Own Claims?")
    P("If the VLM's confidence were informative, its probability of “yes” would be higher for real objects than for "
      "invented ones. It is not. Trained on the VLM's log-odds alone and tested on unseen intersections, the score "
      f"reaches AUROC {S['checker']['auroc_vlm_p_yes']:.3f} (256M) and {L['checker']['auroc_vlm_p_yes']:.3f} (500M), "
      "below the 0.5 of a random guess (Figure 8.3). Among the claims the model makes, it is on average more confident "
      "about the invented objects than about the real ones. This is the central motivation for an independent check, "
      "and it is also visible in the trained checker: the sign constraint allows the VLM's log-odds a weight of zero "
      "or more, and the fitted weight is exactly zero for both models (Figure 8.4).")
    H2("8.4 The Grounded Checker")
    figure(FIGL / "auroc.png", "Separating real from hallucinated claims on unseen intersections (AUROC)", 6.0)
    var_rows = [["Score", "AUROC 256M", "AUROC 500M", "Caught 256M", "Caught 500M", "True flagged 256M",
                 "True flagged 500M"]]
    for k in ["VLM confidence only", "detector only", "checker, single-frame evidence", "checker (evidence only)",
              "checker (evidence + quality)"]:
        a, b = S["checker"]["variants"][k], L["checker"]["variants"][k]
        name = {"checker (evidence only)": "checker, 5-frame window (deployed)",
                "checker (evidence + quality)": "deployed + quality cues"}.get(k, k)
        var_rows.append([name, f"{a['auroc']:.3f}", f"{b['auroc']:.3f}", pct(a["false_claims_caught"]),
                         pct(b["false_claims_caught"]), pct(a["true_claims_flagged"]), pct(b["true_claims_flagged"])])
    table(var_rows, [1.9, 0.7, 0.7, 0.7, 0.7, 0.8, 0.8], "Checker variants, leave-one-intersection-out (caught and "
          "flagged at the 95% keep threshold)", font_size=8.5, align_right_cols=(1, 2, 3, 4, 5, 6))
    P("Grounding the claims in the detector restores a useful signal. The deployed checker reaches AUROC "
      f"{S['checker']['auroc_checker']:.3f} (256M) and {L['checker']['auroc_checker']:.3f} (500M), against "
      f"{S['checker']['auroc_vlm_p_yes']:.3f} and {L['checker']['auroc_vlm_p_yes']:.3f} for the VLM's own confidence "
      "(Table 8.2). The temporal window matters: with single-frame evidence the same checker scores "
      f"{S['checker']['variants']['checker, single-frame evidence']['auroc']:.3f} and "
      f"{L['checker']['variants']['checker, single-frame evidence']['auroc']:.3f}, so pooling five frames adds about "
      "0.05 for both models. For the 256M model the detector-strength features alone are slightly better "
      f"({S['checker']['auroc_detector']:.3f}); for the 500M model the deployed checker is better than the detector "
      f"alone ({L['checker']['auroc_detector']:.3f}), mainly because of the confusable-vehicle cue.")
    P("Adding image-quality cues (brightness, sharpness and noise) would have scored slightly higher on the full data "
      f"({S['checker']['variants']['checker (evidence + quality)']['auroc']:.3f} and "
      f"{L['checker']['variants']['checker (evidence + quality)']['auroc']:.3f}). We report but do not deploy that "
      "variant, because it was rejected on the pilot run before the full benchmark; choosing it now would tune the "
      "method on the test data.")
    figure(FIGL / "checker_weights.png", "Weights of the deployed checkers (standardised features)", 5.6)
    P("Figure 8.4 shows what the checkers learned. The total and best detector confidence for the claimed class carry "
      "most of the weight, the count adds a little, and a confident detection of a different vehicle class lowers "
      "trust, most strongly for the 500M model, which often names the wrong vehicle type. The VLM's own confidence "
      "receives no weight.")
    H2("8.5 Effect on Hallucinations")
    sa, la = S["checker"], L["checker"]
    rows = [["Claims", "Model", "n", "False before", "False after", "Caught", "True flagged"]]
    for m, nm, ck in (("smolvlm-256m", "256M", sa), ("smolvlm-500m", "500M", la)):
        for key, lab in (("all", "all claims"), ("probe_claims", "probe “yes”"), ("caption_claims", "caption mentions")):
            s_ = ck[key]
            rows.append([lab, nm, str(s_["claims"]), pct(s_["hallucination_share_before"]),
                         pct(s_["hallucination_share_after"]), pct(s_["false_claims_caught"]),
                         pct(s_["true_claims_flagged"])])
    table(rows, [1.3, 0.6, 0.6, 0.9, 0.9, 0.8, 0.9], "Effect of the deployed checker at the 95% keep threshold",
          font_size=9, align_right_cols=(2, 3, 4, 5, 6))
    P(f"At the deployed threshold the checker catches {pct(la['all']['false_claims_caught'])} of the 500M model's "
      f"false claims (95% CI {pct(la['caught_ci95'][0])}–{pct(la['caught_ci95'][1])}) while flagging "
      f"{pct(la['all']['true_claims_flagged'])} of its true claims, and the share of false claims falls from "
      f"{pct(la['all']['hallucination_share_before'])} to {pct(la['all']['hallucination_share_after'])}. On the POPE "
      "probes, the 500M model's hallucination rate on absent road objects falls from "
      f"{pct(L['pope_after_check']['hallucination_rate_road_before'])} to "
      f"{pct(L['pope_after_check']['hallucination_rate_road_after'])}, at a cost in recall from "
      f"{pct(L['pope_after_check']['recall_before'])} to {pct(L['pope_after_check']['recall_after'])}. For the 256M "
      f"model the effect at this threshold is negligible ({pct(sa['all']['false_claims_caught'])} caught): it makes "
      "few probe claims, and many of its true claims have no detector support either, so keeping 95% of true claims "
      "forces the threshold below most false ones.")
    figure(FIGL / "before_after_500m.png", "Share of false claims before and after the checker by condition, "
                                           "SmolVLM-500M", 6.0)
    trade = [["Model", "Target kept", "True kept", "False caught", "False share before → after"]]
    for m, nm in (("smolvlm-256m", "256M"), ("smolvlm-500m", "500M")):
        for t in R_[m]["checker"]["tradeoff"]:
            trade.append([nm, pct(t["keep_true_target"], 0), pct(t["true_claims_kept"]), pct(t["false_claims_caught"]),
                          f"{pct(t['hallucination_share_before'])} → {pct(t['hallucination_share_after'])}"])
    table(trade, [0.8, 1.0, 1.0, 1.1, 2.0], "Operating points (threshold set on the training intersections)",
          font_size=9, align_right_cols=(1, 2, 3, 4))
    P("Table 8.4 shows other operating points. Because many claims have no detector evidence at all, scores tie and "
      "the operating points move in steps. For the 256M model, a threshold that keeps 74% of true claims catches "
      f"{pct(S['checker']['tradeoff'][3]['false_claims_caught'])} of false claims and lowers the false share from "
      f"{pct(S['checker']['tradeoff'][3]['hallucination_share_before'])} to "
      f"{pct(S['checker']['tradeoff'][3]['hallucination_share_after'])}. The right point depends on whether a missed "
      "real object or a false alert is more costly for the application.")
    P("The checker catches nothing at rain severity 5 for either model. In heavy rain YOLO11n also loses most objects, "
      "so a real object and an invented one look the same to the checker. This is the main limitation of "
      "detector-grounded verification, discussed in Section 8.9.")
    H2("8.6 Edge Feasibility")
    erows = [["Board (emulated)", "Model", "Caption", "10 probes", "YOLO / frame", "Check", "Claim latency",
              "Memory", "Fits RAM"]]
    names = {"rpi5-8gb": "Pi 5, fp32", "rpi5-8gb-int8": "Pi 5, int8", "jetson-orin-nano-8gb": "Orin Nano, fp16",
             "jetson-nano-4gb": "Jetson Nano 4 GB"}
    for r in EDGE:
        if "median_ms" not in r:
            continue
        md = r["median_ms"]
        erows.append([names.get(r["profile"], r["profile"]), r["model"].replace("smolvlm-", "").upper(),
                      f"{md['caption'] / 1000:.2f} s", f"{md['probe'] / 1000:.2f} s", f"{md['yolo']:.0f} ms",
                      f"{md['check']:.1f} ms", f"{r['claim_latency_s']:.1f} s", f"{r['footprint_mb'] / 1024:.1f} GB",
                      "yes" if r["fits_memory"] else "no"])
    table(erows, [1.25, 0.5, 0.65, 0.7, 0.7, 0.55, 0.7, 0.65, 0.55], "Emulated edge profiles (medians over 12 "
          "AAU frames)", font_size=8.5, align_right_cols=(2, 3, 4, 5, 6, 7, 8))
    figure(FIGL / "edge_latency.png", "VLM claim latency (left) and per-frame detector + checker time (right) by "
                                      "emulated board", 6.4)
    P("Every configuration keeps the per-frame path well inside the 100 ms budget of a 10 fps camera (20–45 ms), and "
      "the checker itself costs 2–3 ms. A full set of VLM claims takes 2–3 s on the GPU profiles and 3–10 s on the "
      "CPU profiles, which confirms that the VLM must run asynchronously. Int8 quantisation reduced the VLM's memory "
      "about threefold but made it slower in our emulation, because PyTorch's Arm int8 kernels are not optimised for "
      "these layers. The Jetson Nano 4 GB profile fails the memory budget, but the footprint there includes the "
      "development GPU driver's allocation and needs confirming on the board. All latencies are emulated: a "
      "development CPU core is faster than a Raspberry Pi 5 core, so real Pi times will be higher.")
    H2("8.7 Qualitative Result")
    P("In the live demonstration (Figure 7.1) on a daytime AAU clip, the 500M model's caption “there are several "
      "vehicles on the road … a red car, a white car, a black car” is grounded by the detector, while its “yes” to "
      "“bicycle” is shown as unconfirmed because no bicycle is detected in the window. On night and low-light clips "
      "the same page shows red hallucination verdicts with reasons such as “no bus found by the detector in this "
      "frame”.")
    H2("8.8 Comparison with Expectations")
    table([
        ["Expectation", "Outcome"],
        ["Edge VLMs hallucinate on traffic cameras", f"Confirmed: {pct(sa['all']['hallucination_share_before'], 0)} "
                                                     f"and {pct(la['all']['hallucination_share_before'], 0)} of "
                                                     "claims are false"],
        ["Degradation increases hallucination", "Confirmed for captions in low light and fog; heavy rain makes models "
                                                "say less"],
        ["The VLM's confidence can flag its errors", "Rejected: AUROC below 0.5"],
        ["Detector grounding separates real from false claims", "Confirmed: AUROC 0.66–0.69"],
        ["Temporal evidence helps", "Confirmed: about +0.05 AUROC over a single frame"],
        ["Large reduction of hallucinations at a 95% keep rate", "Partly: 19% caught for 500M, negligible for 256M"],
        ["Pipeline fits edge budgets", "Confirmed in emulation for 8 GB boards; Jetson Nano 4 GB does not fit"],
    ], [2.9, 3.4], "Expected and observed outcomes", font_size=9.5)
    H2("8.9 Threats to Validity")
    bullets([
        "**Detector ceiling.** The checker can only contradict claims about objects the detector can see; its benefit "
        "shrinks exactly when the weather is worst.",
        "**Label coverage.** Only six road classes are labelled; claims about other objects (signs, buildings) are not "
        "scored.",
        "**Sample size.** 110 frames from 22 clips; confidence intervals are wide, especially for the 256M model.",
        "**Synthetic degradations** are added on top of real weather; they approximate but do not replace more real "
        "footage.",
        "**Emulated edge latencies**; memory footprints carry over but times do not.",
        "**Two models of one family**; other edge VLMs may hallucinate differently.",
    ])


def ch9():
    chapter(9, "Conclusion and Future Work")
    H2("9.1 Conclusion")
    P("This project built and measured a real-time detector of hallucinations for vision-language models running on "
      "edge devices beside traffic cameras. Running two real edge VLMs on human-labelled footage from seven "
      "intersections showed that the problem is large: "
      f"{pct(S['checker']['all']['hallucination_share_before'], 0)} and "
      f"{pct(L['checker']['all']['hallucination_share_before'], 0)} of the objects the models claim are not there, and "
      "about half of their captions that mention objects invent at least one, more in low light and fog. It also "
      "showed that the models cannot be trusted to judge themselves, because their confidence ranks invented objects "
      "above real ones.")
    P("VIGIL addresses this with an independent, grounded check. Every claimed object is compared with what a "
      "real-time detector saw over the last five frames, and a small sign-constrained model turns that evidence into a "
      "verdict with a reason. The check costs a few milliseconds, runs asynchronously beside the VLM, and separates "
      f"real from invented claims far better than the VLM's own confidence (AUROC {S['checker']['auroc_checker']:.2f} "
      f"and {L['checker']['auroc_checker']:.2f} against {S['checker']['auroc_vlm_p_yes']:.2f} and "
      f"{L['checker']['auroc_vlm_p_yes']:.2f}). For the 500M model it lowers the probe hallucination rate from "
      f"{pct(L['pope_after_check']['hallucination_rate_road_before'])} to "
      f"{pct(L['pope_after_check']['hallucination_rate_road_after'])} while keeping 94% of true claims.")
    H2("9.2 Utility")
    bullets([
        "**Traffic monitoring:** VLM descriptions and alerts can be shown with a verdict, so that operators act on "
        "grounded statements and treat unconfirmed ones with care.",
        "**Incident reports and video search:** claims that are not supported can be excluded from logs and search "
        "indexes.",
        "**Model selection:** the benchmark shows which edge VLM hallucinates less on a given site before deployment.",
        "**Assistive description:** the same check applies to scene descriptions for visually impaired users.",
    ])
    H2("9.3 Limitations")
    bullets([
        "The checker cannot catch hallucinations of objects the detector also misses; in heavy rain it catches none.",
        "At a 95% keep rate it removes only a fifth of the 500M model's false claims.",
        "Only object presence is checked, not attributes, counts or relations.",
        "Edge latencies were emulated rather than measured on the boards.",
    ])
    H2("9.4 Future Work")
    bullets([
        "Add evidence that survives bad weather: thermal cameras, radar, or a stronger detector.",
        "Add image-quality cues as an explicit “too dark to judge” verdict instead of a guess.",
        "Run the pipeline on physical Raspberry Pi 5 and Jetson Orin Nano boards, and try int8 ONNX or llama.cpp "
        "builds of the VLM.",
        "Extend the claims to counts, colours and relations, and to more classes with an open-vocabulary detector.",
        "Compare directly with Woodpecker and VCD on the same benchmark.",
        "Label more real footage, especially fog and night scenes.",
    ])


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
        ["AUROC", "Area under the ROC curve; 0.5 is chance, 1.0 is perfect ranking"],
        ["Bootstrap CI", "Confidence interval from resampling clips with replacement"],
        ["CHAIR_i / CHAIR_s", "Share of caption object mentions / captions that are hallucinated"],
        ["Claim", "An object the VLM says is present (caption mention or probe “yes”)"],
        ["Edge device", "A small computer next to the camera (e.g. Raspberry Pi, Jetson)"],
        ["Grounded", "A claim confirmed by the detector evidence"],
        ["Hallucination", "A claim of an object that is not in the image"],
        ["int8 / fp16 / fp32", "8-bit integer, 16-bit and 32-bit floating-point number formats"],
        ["L-BFGS-B", "Limited-memory quasi-Newton optimiser with bound constraints"],
        ["LOIO", "Leave-one-intersection-out evaluation"],
        ["MPS", "Apple Metal Performance Shaders (GPU backend for PyTorch)"],
        ["POPE", "Polling-based object probing evaluation (yes/no questions about objects)"],
        ["Probe", "A yes/no question to the VLM about one object"],
        ["SSE", "Server-sent events (one-way streaming over HTTP)"],
        ["Unconfirmed", "A claim kept by the checker but without detector support"],
        ["VLM / LVLM", "(Large) vision-language model"],
        ["YOLO11n", "Nano variant of the YOLO11 real-time object detector"],
    ], [1.6, 4.7], "Definitions and acronyms")


def appendix_b():
    unnumbered_chapter("Appendix B: User Manual", "B")
    H2("B.1 Installation")
    code_lines([
        "git clone <repository> && cd vigil-ai",
        "python -m venv .venv && source .venv/bin/activate",
        "pip install -r requirements.txt transformers scipy",
        "cd ui && npm install && npm run build && cd ..",
        "# place AAU RainSnow in data/aau_rainsnow/",
        "# SmolVLM weights download from Hugging Face on first use",
    ])
    H2("B.2 Running the Application")
    code_lines(["python -m uaev.api --port 8000      # open http://localhost:8000"])
    bullets([
        "Open the **VLM checker** tab, choose a clip, SmolVLM 256M or 500M and an optional degradation, and press "
        "Start. The first answer takes a few seconds while the model loads.",
        "Green claims are grounded by the detector, amber claims are unconfirmed, red claims are hallucinations with "
        "a reason.",
    ])
    H2("B.3 Reproducing the Experiments")
    code_lines([
        "# VLM captions and probes on AAU frames under 7 conditions (resumable)",
        "python -m uaev.lvlm.bench run --models smolvlm-256m smolvlm-500m --per-clip 5",
        "# detector evidence over the 5-frame window",
        "python -m uaev.lvlm.bench window",
        "# metrics, leave-one-intersection-out checker, deployable weights",
        "python -m uaev.lvlm.bench report",
        "# edge-board profiles",
        "python -m uaev.lvlm.edge --out docs/uaev_results/lvlm",
        "# tests",
        "python -m pytest -q tests/test_lvlm.py",
    ])
    H2("B.4 Using the Checker in Code")
    code_lines([
        "from uaev.lvlm.checker import ClaimVerifier, HallucinationChecker",
        "from uaev.lvlm.claims import asserted_objects",
        "v = ClaimVerifier.load('uaev/assets/claim_verifier_smolvlm-500m.json')",
        "checker = HallucinationChecker(v)",
        "claims = {**probe_probs, **{o: 1.0 for o in asserted_objects(caption)}}",
        "for verdict in checker.check(frame, detections, claims):",
        "    print(verdict.obj, verdict.p_real, verdict.hallucination, verdict.reason)",
    ])
    H2("B.5 Troubleshooting")
    bullets([
        "**“LVLM checker disabled” at start-up:** install transformers and scipy.",
        "**Slow first answer:** the VLM is loaded on first use.",
        "**Out of memory:** use SmolVLM-256M or close other applications.",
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
    insert_front_pages()
    protect_template()
    fill_front_pages()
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
