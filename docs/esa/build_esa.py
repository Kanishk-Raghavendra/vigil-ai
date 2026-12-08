"""Builds the Phase-3 End Semester Assessment (ESA) deck from the PES template.

Usage: python docs/esa/build_esa.py [docs/esa/template_structured.pptx] [out.pptx]
template_structured.pptx is the PES ESA template with the extra slides already added (pptx skill's add_slide.py):
one more "Modules" slide and three more "Results and Discussion" slides, 16 slides in all.
Numbers come from docs/uaev_results/lvlm (see docs/LVLM_CHECKER.md); figures from docs/report/figures/lvlm.
"""
import sys
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
FIGL = ROOT / "docs" / "report" / "figures" / "lvlm"
ASSETS = HERE / "assets"

TITLE = "VIGIL: Real-Time Edge Device Hallucination Detector"
FOOTER = "Keshav JK_D Karthikeyan_Hariraam K_Kanishk Raghavendra"
FONT = "Calibri"
ORANGE = RGBColor(0xE4, 0x6C, 0x0A)
INK = RGBColor(0x1F, 0x24, 0x2B)
MUTED = RGBColor(0x5B, 0x63, 0x6E)
BLUE = RGBColor(0x1F, 0x4E, 0x9C)
TINT = RGBColor(0xFD, 0xF1, 0xE4)
BLUE_TINT = RGBColor(0xE8, 0xEF, 0xFA)
GREEN = RGBColor(0x1E, 0x7B, 0x4F)
RED = RGBColor(0xC0, 0x39, 0x2B)
LINE = RGBColor(0xD8, 0xDC, 0xE1)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
TITLES = {"Outline", "Abstract", "Modules and Implementation Details", "Project Demonstration",
          "Results and Discussion", "Depth of Understanding", "Research Frontiers", "Documentation", "References"}


# ----------------------------------------------------------------------------- helpers

def find_title(slide):
    for sh in slide.shapes:
        if sh.has_text_frame:
            t = sh.text_frame.text.strip()
            if t in TITLES or t.startswith("Applicability of Proposed"):
                return sh
    return None


def set_runs(shape, text, size=None, color=None, bold=None):
    """Replace the text but keep the first run's formatting."""
    tf = shape.text_frame
    p0 = tf.paragraphs[0]
    for br in p0._p.findall(qn("a:br")):  # template titles pad with line breaks
        p0._p.remove(br)
    keep = [r for r in p0.runs if r.text.strip()] or list(p0.runs)
    for r in p0.runs:
        if r not in keep[:1]:
            r._r.getparent().remove(r._r)
    if p0.runs:
        p0.runs[0].text = text
        for r in p0.runs[1:]:
            r._r.getparent().remove(r._r)
    else:
        p0.text = text
    for p in tf.paragraphs[1:]:
        p._p.getparent().remove(p._p)
    for r in p0.runs:
        if size:
            r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
        if bold is not None:
            r.font.bold = bold


def clean_slide(slide, title_text=None, keep_body=False):
    """Keep logo, header, footer and title; drop the template's instruction text; set header, footer and title."""
    title = find_title(slide)
    for sh in list(slide.shapes):
        if sh.shape_type == 13 or (title is not None and sh._element is title._element):
            continue
        t = sh.text_frame.text.strip() if sh.has_text_frame else ""
        if t == "Title of the Project":
            set_runs(sh, TITLE)
            sh.width = Inches(7.5)
            continue
        if t == "name1_name2_name3_name4":
            set_runs(sh, FOOTER)
            sh.left, sh.top, sh.width, sh.height = Inches(3.17), Inches(7.0), Inches(7.0), Inches(0.4)
            for p in sh.text_frame.paragraphs:
                p.alignment = PP_ALIGN.CENTER
            continue
        if keep_body and sh.is_placeholder and t:
            continue
        sh._element.getparent().remove(sh._element)
    if title is not None:
        set_runs(title, title_text or title.text_frame.text.strip())
        title.text_frame.auto_size = MSO_AUTO_SIZE.NONE
        title.left, title.top, title.width, title.height = Inches(0.92), Inches(0.42), Inches(10.9), Inches(0.75)
        tf = title.text_frame
        tf.word_wrap = True
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        for p in tf.paragraphs:
            p.alignment = PP_ALIGN.LEFT
            for r in p.runs:
                r.font.size = Pt(30)
                r.font.bold = True
                r.font.color.rgb = ORANGE
    return title


def _bullet(p, char="•", indent=0.28, level_indent=0.0):
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", str(int(Inches(indent + level_indent))))
    pPr.set("indent", str(int(-Inches(indent))))
    for tag in ("a:buNone", "a:buChar", "a:buAutoNum"):
        for e in pPr.findall(qn(tag)):
            pPr.remove(e)
    bu = etree.SubElement(pPr, qn("a:buChar"))
    bu.set("char", char)


def text(slide, x, y, w, h, paras, size=16, color=INK, bullets=False, align=PP_ALIGN.LEFT, after=6,
         anchor=MSO_ANCHOR.TOP, font=FONT, spacing=1.0, name=None):
    """paras: list of str | list of (text, bold[, color]) runs. A str starting with '  ' is a sub-bullet."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    for i, para in enumerate(paras):
        runs = [(para, False)] if isinstance(para, str) else para
        sub = bullets and isinstance(runs[0][0], str) and runs[0][0].startswith("  ")
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(after)
        p.line_spacing = spacing
        if bullets:
            _bullet(p, "–" if sub else "•", level_indent=0.3 if sub else 0.0)
        for k, run in enumerate(runs):
            t, b = run[0], run[1]
            c = run[2] if len(run) > 2 else color
            r = p.add_run()
            r.text = t.lstrip() if (k == 0 and sub) else t
            r.font.size = Pt(size - (1 if sub else 0))
            r.font.bold = b
            r.font.name = font
            r.font.color.rgb = c
    return tb


def kicker(slide, msg):
    """The slide's one-line message, under the title."""
    text(slide, 0.92, 1.2, 11.4, 0.5, [[(msg, True, BLUE)]], size=18, name="Message")


def box(slide, x, y, w, h, fill=TINT, line=None, radius=True, name=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                                Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        sh.adjustments[0] = 0.08
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    sh.shadow.inherit = False
    if name:
        sh.name = name
    return sh


def picture(slide, path, x, y, w=None, h=None, border=False, name=None):
    pic = slide.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None,
                                   Inches(h) if h else None)
    if border:
        pic.line.color.rgb = LINE
        pic.line.width = Pt(1)
    if name:
        pic.name = name
    return pic


def caption(slide, x, y, w, t):
    text(slide, x, y, w, 0.35, [t], size=12, color=MUTED, align=PP_ALIGN.CENTER, after=0)


def table(slide, x, y, w, rows, widths, size=13, bold_rows=(), header_fill=ORANGE, row_h=0.4, name=None):
    shp = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                 Inches(row_h * len(rows)))
    if name:
        shp.name = name
    t = shp.table
    tblPr = t._tbl.tblPr
    for e in tblPr.findall(qn("a:tableStyleId")):
        tblPr.remove(e)
    tblPr.set("firstRow", "1")
    tblPr.set("bandRow", "0")
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        t.rows[i].height = Inches(row_h)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.04)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if i == 0 else (WHITE if i % 2 else RGBColor(0xF6, 0xF7, 0xF9))
            tf = cell.text_frame
            tf.word_wrap = True
            runs = [(val, False)] if isinstance(val, str) else val
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.LEFT if j == 0 or len(str(runs[0][0])) > 14 else PP_ALIGN.CENTER
            for run in runs:
                r = p.add_run()
                r.text = run[0]
                r.font.size = Pt(size)
                r.font.name = FONT
                r.font.bold = i == 0 or i in bold_rows or run[1]
                r.font.color.rgb = WHITE if i == 0 else (run[2] if len(run) > 2 else INK)
    return t


def stat(slide, x, y, w, h, big, label, color=BLUE, fill=BLUE_TINT, big_size=30):
    box(slide, x, y, w, h, fill=fill)
    text(slide, x + 0.2, y + 0.08, w - 0.4, 0.62, [[(big, True, color)]], size=big_size, after=0,
         anchor=MSO_ANCHOR.MIDDLE)
    text(slide, x + 0.2, y + 0.66, w - 0.4, h - 0.7, [label], size=13, color=INK, after=0)


# ----------------------------------------------------------------------------- slides

def s_title(slide):
    for sh in slide.shapes:
        if not (sh.has_text_frame and sh.text_frame.text.strip().startswith("Project Title")):
            continue
        tf = sh.text_frame
        for p in list(tf.paragraphs)[4:]:  # the template's empty trailing lines
            p._p.getparent().remove(p._p)
        vals = [TITLE, "PW25_MAR_02", "Dr. Mohammad Asif Raibag",
                "Keshav JK (PES1UG23CS298), D Karthikeyan (PES1UG23AM139),",
                "Hariraam K (PES1UG23AM129), Kanishk Raghavendra (PES1UG23AM135)"]
        for i, v in enumerate(vals):
            if i < 4:
                p = tf.paragraphs[i]
                p.runs[0].text = p.runs[0].text.rstrip() + " "
            else:  # second line of the team, indented under the first name
                p = tf.add_paragraph()
                p.space_before = Pt(0)
                p._p.get_or_add_pPr().set("marL", str(int(Inches(1.72))))
            r = p.add_run()
            r.text = v
            r.font.size = Pt(18 if i >= 3 else 20)
            r.font.name = FONT
            r.font.bold = True
            r.font.color.rgb = INK
        sh.top, sh.width, sh.height = Inches(4.15), Inches(10.6), Inches(2.3)
        tf.word_wrap = True


def s_abstract(slide):
    clean_slide(slide)
    kicker(slide, "Small VLMs on traffic cameras invent objects, and cannot tell when. VIGIL catches them in real time.")
    text(slide, 0.92, 1.95, 7.1, 4.9, [
        [("Problem: ", True), ("vision-language models (VLMs) small enough to run beside a traffic camera describe the "
                               "scene in words, but they hallucinate objects that are not there.", False)],
        [("Scope: ", True), ("check every object the VLM claims (caption words and yes/no answers) in real time, on "
                             "the edge device, and give a reason for each verdict.", False)],
        [("Approach: ", True), ("each claim is checked against an independent YOLO11n detector over the last 5 "
                                "frames; a sign-constrained logistic model returns a verdict in ~3 ms, while the VLM "
                                "runs asynchronously so the camera keeps 10 fps.", False)],
        [("Context: ", True), ("tested with SmolVLM-256M and -500M on human-labelled AAU RainSnow traffic footage "
                               "under clean, rain, fog, low-light and noise conditions; Raspberry Pi 5 and Jetson "
                               "Orin Nano profiles.", False)],
    ], size=16, bullets=True, after=10)
    x, w, h, g, y = 8.35, 4.05, 1.12, 0.12, 1.95
    stat(slide, x, y, w, h, "53%", "of SmolVLM-500M's object claims are false (37% for 256M)", RED,
         RGBColor(0xFB, 0xEC, 0xEA))
    stat(slide, x, y + (h + g), w, h, "0.45", "AUROC of the VLM's own confidence: worse than chance (0.5)", RED,
         RGBColor(0xFB, 0xEC, 0xEA))
    stat(slide, x, y + 2 * (h + g), w, h, "0.66 – 0.69", "AUROC of VIGIL's checker on unseen intersections")
    stat(slide, x, y + 3 * (h + g), w, h, "26.9% → 21.1%", "500M false “yes” rate after the check; 94% of "
                                                           "true claims kept", GREEN, RGBColor(0xE6, 0xF4, 0xEC))


def s_modules(slide):
    clean_slide(slide)
    kicker(slide, "Six modules: two models on the device, a tiny checker between them, and the tools to measure it.")
    rows = [["Module", "Technology", "What it does", "Code"],
            [[("1. Edge VLM", True)], "SmolVLM-256M / 500M, HF Transformers, PyTorch",
             "One-sentence caption + 10 yes/no probes per frame; P(yes) read from the first answer token",
             "uaev/lvlm/vlm.py"],
            [[("2. Claim extraction", True)], "Python, object lexicon",
             "Caption → object claims; plurals and negation (“no cars”) handled", "claims.py"],
            [[("3. Detector evidence", True)], "YOLO11n (Ultralytics)",
             "Every frame; 5-frame window: best confidence, count, confidence sum, other-vehicle cue",
             "checker.py, live.py"],
            [[("4. Grounded checker", True)], "NumPy, SciPy (L-BFGS-B)",
             "Sign-constrained logistic model → P(object present); flags claims below the threshold, with a reason",
             "checker.py"],
            [[("5. Live system + UI", True)], "FastAPI, server-sent events, React",
             "Async VLM worker, 10 fps detector loop, verdict panel per claim",
             "live.py, LvlmChecker.tsx"],
            [[("6. Benchmark + edge profiler", True)], "AAU RainSnow, bootstrap, board specs",
             "POPE/CHAIR metrics, leave-one-intersection-out training, Pi 5 / Jetson emulation",
             "bench.py, edge.py"]]
    table(slide, 0.92, 1.95, 11.5, rows, [2.35, 2.75, 4.5, 1.9], size=13, row_h=0.66)


def s_algorithm(slide):
    clean_slide(slide)
    kicker(slide, "The check is a 5-weight model on detector evidence: cheap, monotone and explainable.")
    box(slide, 0.92, 1.95, 6.9, 4.85, fill=RGBColor(0xF4, 0xF5, 0xF7), line=LINE)
    code = [
        "every frame t  (10 fps):",
        "    D_t ← YOLO11n(frame_t)",
        "    window ← last 5 processed frames (stride 3)",
        "",
        "when the async VLM worker returns (newest frame):",
        "    claims ← caption objects ∪ {o : P(yes|o) ≥ 0.5}",
        "    for each claimed object o:",
        "        e ← per-feature max over window of",
        "            [best conf, log(1+count), conf sum,",
        "             best other-vehicle conf]   for class o",
        "        p ← σ(w₀·logit P(yes|o) + wᵀ·z(e) + b)",
        "        if p < τ:          HALLUCINATION + reason",
        "        elif best conf ≥ 0.1: GROUNDED",
        "        else:              UNCONFIRMED (no support yet)",
    ]
    text(slide, 1.1, 2.15, 6.6, 4.6, code, size=14, font="Courier New", after=0, spacing=1.05)
    text(slide, 8.15, 1.95, 4.3, 4.9, [
        [("Sign constraints: ", True), ("w₀ … w₃ ≥ 0. More detector support or VLM confidence may only raise "
                                        "trust; only the other-vehicle cue is free.", False)],
        [("Fitting: ", True), ("L-BFGS-B with L2 regularisation, on the training intersections only.", False)],
        [("Threshold τ: ", True), ("set so 95% of true claims are kept on the training data.", False)],
        [("Reasons: ", True), ("“no bus found by the detector”, “detector sees a different vehicle class here, "
                               "not a truck”.", False)],
        [("Cost: ", True), ("~2–3 ms per frame for all claims.", False)],
    ], size=15, bullets=True, after=8)


def s_demo(slide):
    clean_slide(slide)
    kicker(slide, "Live demo: the VLM's caption is checked claim by claim while the video keeps running.")
    picture(slide, FIGL / "ui_demo.png", 0.92, 1.9, h=4.55, border=True)
    caption(slide, 0.92, 6.47, 5.8, "VLM checker tab: caption with claims highlighted, verdict and reason per claim")
    text(slide, 6.95, 1.9, 5.45, 2.6, [
        [("Integration: ", True), ("video → YOLO11n every frame → evidence window; SmolVLM in a worker → claims → "
                                   "checker → verdict stream to the browser.", False)],
        [("Demo conditions: ", True), ("AAU RainSnow clips, with rain, fog, low light or noise added live.", False)],
        [("Verdicts: ", True), ("grounded", True, GREEN), (" · ", False), ("unconfirmed", True, ORANGE),
         (" · ", False), ("hallucination", True, RED), (", with frame age and timings.", False)],
    ], size=15, bullets=True, after=6)
    picture(slide, FIGL / "conditions.jpg", 6.95 + (5.45 - 4.5) / 2, 4.45, w=4.5, border=True)
    caption(slide, 6.95, 6.42, 5.45, "Dataset: 110 labelled frames × 7 conditions = 770 cases per model")


def s_results1(slide):
    clean_slide(slide, "Results and Discussion")
    kicker(slide, "Both edge VLMs hallucinate often; the bigger model sees more but invents far more.")
    rows = [["Metric (110 frames × 7 conditions)", "256M", "500M"],
            ["Object claims that are false", "36.6%", "52.6%"],
            ["Captions with ≥1 invented object (CHAIR_s)", "42.0%", "47.6%"],
            ["Invented object mentions (CHAIR_i)", "31.0%", "35.3%"],
            ["“Yes” to an absent road object (POPE)", "5.1%", "26.9%"],
            ["“Yes” to an impossible object (boat, train…)", "0.5%", "2.2%"],
            ["Recall of objects really present", "19.2%", "57.1%"]]
    table(slide, 0.92, 1.95, 6.0, rows, [4.1, 0.95, 0.95], size=13, row_h=0.46)
    text(slide, 0.92, 5.3, 6.0, 1.5, [
        "256M mostly under-claims: it says “yes” rarely and misses 4 in 5 objects.",
        "Errors follow street statistics: a person next to a lone car, trucks beside a bus.",
    ], size=14, bullets=True, after=4)
    picture(slide, FIGL / "chair_by_condition.png", 7.15, 2.0, w=5.25)
    caption(slide, 7.15, 4.0, 5.25, "Captions with ≥1 invented object, per condition")
    picture(slide, FIGL / "pope_by_condition.png", 7.15, 4.45, w=5.25)
    caption(slide, 7.15, 6.25, 5.25, "POPE probes: hallucination rate and recall, per condition")


def s_results2(slide):
    clean_slide(slide, "Results and Discussion")
    kicker(slide, "The VLM's own confidence is worse than chance; grounding in the detector restores the signal.")
    picture(slide, FIGL / "auroc.png", 0.92, 1.9, w=6.0)
    caption(slide, 0.92, 4.45, 6.0, "AUROC for “the claimed object is really there” (unseen intersections)")
    picture(slide, FIGL / "before_after_500m.png", 1.37, 4.85, w=5.1)
    text(slide, 7.55, 1.95, 4.85, 4.9, [
        [("Self-check fails: ", True), ("VLM confidence AUROC 0.33 (256M) and 0.45 (500M), below 0.5: it is most "
                                        "confident when it is wrong.", False)],
        [("VIGIL: ", True), ("AUROC 0.69 and 0.66 on intersections it never saw.", False)],
        [("At the deployed threshold (500M): ", True), ("catches 19% of false claims (95% CI 14–24%), flags 6% "
                                                        "of true ones.", False)],
        [("  POPE false “yes” 26.9% → 21.1%; recall 57.1% → 52.5%.", False)],
        [("  False share of claims 52.6% → 48.8%.", False)],
        [("256M: ", True), ("few claims to remove at 95%; at a 70% target it catches 61% (false share 36.6% → "
                            "23.1%).", False)],
    ], size=15, bullets=True, after=6)


def s_results3(slide):
    clean_slide(slide, "Results and Discussion")
    kicker(slide, "Compared with other remedies, VIGIL is the only one that fits the edge budget without retraining.")
    G, R = GREEN, RED
    rows = [["Approach", "Needs", "Fits on the edge?", "Result here"],
            ["VLM self-confidence", "nothing extra", [("yes", True, G)], [("AUROC 0.33 / 0.45", False, R)]],
            ["Detector alone", "YOLO11n", [("yes", True, G)], "AUROC 0.71 / 0.63"],
            [[("VIGIL (ours)", True)], "YOLO11n + 5-weight model", [("yes, ~3 ms", True, G)],
             [("AUROC 0.69 / 0.66", True, BLUE)]],
            ["Woodpecker [8]", "open-set detector + large LLM", [("no, too large", True, R)], "not run"],
            ["VCD / OPERA [6,7]", "several VLM passes per answer", [("no, too slow", True, R)], "not run"],
            ["RLHF-V [4]", "retraining the VLM", [("costly per model", True, R)], "not run"]]
    table(slide, 0.92, 1.95, 7.4, rows, [2.1, 2.5, 1.5, 1.3], size=13, row_h=0.5)
    text(slide, 0.92, 5.6, 7.4, 1.2, ["AUROC pairs are 256M / 500M, leave-one-intersection-out. “Not run”: "
                                      "these methods need hardware or training we could not fit on the device."],
         size=12, color=MUTED, after=0)
    box(slide, 8.6, 1.95, 3.8, 3.65, fill=RGBColor(0xFB, 0xEC, 0xEA))
    text(slide, 8.8, 2.05, 3.45, 4.7, [
        [("Limitations", True, RED)],
        "Only catches objects the detector could have seen.",
        "Night and heavy rain: the detector misses too; at rain 5 nothing is caught.",
        "Many claims have no detector evidence, so thresholds move in steps.",
        "One dataset, one VLM family, 110 frames.",
        "Edge latencies emulated on an Apple M3.",
    ], size=14, bullets=False, after=6)


def s_results4(slide):
    clean_slide(slide, "Results and Discussion")
    kicker(slide, "Every board keeps 10 fps on the camera path; the VLM is the bottleneck, so it runs asynchronously.")
    picture(slide, FIGL / "edge_latency.png", 0.92, 1.95, w=7.4)
    caption(slide, 0.92, 4.5, 7.4, "Emulated on an Apple M3 (CPU threads for the Pi, M3 GPU fp16 for the Jetsons)")
    rows = [["Board", "Memory (256M / 500M)", "Fits"],
            ["Pi 5 8 GB, fp32", "~1.5 / ~1.9 GB", [("yes", True, GREEN)]],
            ["Pi 5 8 GB, int8", "~0.5 / ~0.7 GB", [("yes", True, GREEN)]],
            ["Jetson Orin Nano 8 GB", "~2.7 / ~3.7 GB", [("yes", True, GREEN)]],
            ["Jetson Nano 4 GB", "~3.0 / ~3.7 GB", [("no", True, RED)]]]
    table(slide, 8.6, 1.95, 3.8, rows, [1.75, 1.45, 0.6], size=12, row_h=0.48)
    text(slide, 0.92, 4.95, 11.5, 1.9, [
        [("Camera path: ", True), ("YOLO11n + checker 20–45 ms per frame on every profile, inside the 100 ms "
                                   "budget for 10 fps.", False)],
        [("VLM: ", True), ("a full set of verdicts (caption + 10 probes) takes 2–10 s, so results arrive a few "
                           "seconds late; the UI shows their age.", False)],
        [("int8: ", True), ("3× less memory but slower here, because PyTorch's Arm int8 kernels are weak for these "
                            "layers; an int8 ONNX / llama.cpp build is the next step.", False)],
    ], size=15, bullets=True, after=6)


def s_depth(slide):
    clean_slide(slide)
    kicker(slide, "Ablation: the time window and the detector evidence carry the signal; the VLM's confidence adds nothing.")
    rows = [["Variant (leave-one-intersection-out)", "256M", "500M"],
            ["VLM's own P(yes) only", "0.326", "0.450"],
            ["Detector evidence only", "0.705", "0.625"],
            ["Checker, single-frame evidence", "0.635", "0.610"],
            [[("Checker, 5-frame window (deployed)", True)], [("0.688", True)], [("0.664", True)]],
            ["Checker + image-quality cues", "0.720", "0.689"]]
    table(slide, 0.92, 1.95, 6.1, rows, [4.1, 1.0, 1.0], size=13, row_h=0.45)
    caption(slide, 0.92, 4.7, 6.1, "AUROC for “the claimed object is really there”")
    text(slide, 0.92, 5.1, 6.1, 1.8, [
        [("Window: ", True), ("+0.05 AUROC over one frame for both models: an object counts if seen recently.",
                              False)],
        [("Quality cues: ", True), ("slightly higher, but chosen after the run, so we kept the model fixed on the "
                                    "pilot (no tuning on test data).", False)],
    ], size=14, bullets=True, after=4)
    picture(slide, FIGL / "checker_weights.png", 7.25, 1.95, w=5.15)
    caption(slide, 7.25, 3.95, 5.15, "Fitted weights of the deployed checkers (standardised features)")
    text(slide, 7.25, 4.4, 5.15, 2.5, [
        [("VLM log-odds weight is 0 ", True), ("in both models: once detector evidence exists, the VLM's own "
                                               "confidence adds nothing.", False)],
        [("Confidence sum dominates: ", True), ("several confident boxes over time are the strongest proof.",
                                                False)],
        [("Other-vehicle cue is negative: ", True), ("a car where the VLM said truck lowers trust.", False)],
    ], size=14, bullets=True, after=4)


def s_domains(slide):
    clean_slide(slide)
    kicker(slide, "Any system where a language model describes sensor data and a cheap, independent sensor can check it.")
    rows = [["Domain", "Claims to check", "Independent evidence", "Change needed"],
            ["Driver assistance / AV narration", "“pedestrian crossing ahead”", "LiDAR / radar object lists",
             "map classes to sensor tracks"],
            ["Assistive apps for the visually impaired", "spoken scene descriptions", "on-phone detector",
             "phone-size models, latency"],
            ["Medical report drafting", "findings in an X-ray report", "finding detector / segmenter",
             "clinical vocabulary, labelled scans"],
            ["Retail and warehouse monitoring", "“shelf empty”, item counts", "product detector, RFID counts",
             "product classes, count cues"],
            ["Drones / agriculture", "“pest damage in row 4”", "crop or pest detector", "aerial data, new classes"]]
    table(slide, 0.92, 1.95, 11.5, rows, [3.0, 2.85, 2.85, 2.8], size=13, row_h=0.5)
    text(slide, 0.92, 5.15, 11.5, 1.7, [
        [("Common problem: ", True), ("fluent text that is not grounded in the input. ", False),
         ("Mapping: ", True), ("claims → evidence features → sign-constrained checker → verdict + reason.", False)],
        [("Benefits: ", True), ("cheap, explainable, no retraining of the language model. ", False),
         ("Limits: ", True), ("only as good as the independent sensor; needs labelled data per domain.", False)],
        [("Future scope: ", True), ("multi-sensor evidence (thermal, radar) and attribute claims (colour, count, "
                                    "position).", False)],
    ], size=14, bullets=True, after=5)


def s_frontiers(slide):
    clean_slide(slide)
    kicker(slide, "VIGIL shows the check works within an edge budget; the next step is running it on real boards.")
    cols = [("Conclusion", BLUE, BLUE_TINT, [
        "Edge VLMs invent 37–53% of their object claims on traffic footage.",
        "Their own confidence is worse than chance at spotting this.",
        "A 5-frame detector check restores the signal (AUROC 0.66–0.69) in ~3 ms.",
        "500M false “yes” 26.9% → 21.1%, keeping 94% of true claims."]),
        ("Future work", ORANGE, TINT, [
            "Thermal / radar evidence for night and heavy rain.",
            "“Too dark to judge” verdict from image-quality cues.",
            "Attribute claims: colour, count, position.",
            "Compare with Woodpecker and VCD on a server."]),
        ("Next steps", GREEN, RGBColor(0xE6, 0xF4, 0xEC), [
            "Run edge.py on a real Pi 5 and Jetson Orin Nano.",
            "int8 ONNX / llama.cpp build of SmolVLM.",
            "More sites and VLM families; a second labelled dataset.",
            "Submit the IEEE paper."])]
    x, w, g = 0.92, 3.7, 0.2
    for i, (head, col, fill, items) in enumerate(cols):
        xi = x + i * (w + g)
        box(slide, xi, 1.95, w, 4.85, fill=fill)
        text(slide, xi + 0.2, 2.05, w - 0.4, 0.5, [[(head, True, col)]], size=20, after=0)
        text(slide, xi + 0.2, 2.65, w - 0.4, 4.0, items, size=15, bullets=True, after=8)


def s_documentation(slide):
    clean_slide(slide)
    kicker(slide, "Report, paper draft and A3 poster are ready; venue and video are still to do.")
    items = [(ASSETS / "report_cover.png", "Project report", "Complete (47 pages, PES format); with the guide for "
                                                              "final sign-off", GREEN),
             (ASSETS / "paper_p1.png", "IEEE-format paper", "Draft ready (5 pages, two-column); references being "
                                                             "checked", GREEN),
             (ASSETS / "poster.png", "A3 poster", "Ready (420 × 297 mm), PES template", GREEN)]
    x, w, g = 0.92, 3.7, 0.2
    for i, (img, head, status, col) in enumerate(items):
        xi = x + i * (w + g)
        box(slide, xi, 1.95, w, 3.55, fill=RGBColor(0xF6, 0xF7, 0xF9))
        pic_h = 2.3
        pic = picture(slide, img, xi, 2.1, h=pic_h, border=True)
        pic.left = int(Inches(xi) + (Inches(w) - pic.width) / 2)
        text(slide, xi + 0.15, 4.5, w - 0.3, 0.95, [[(head, True)], [(status, False, col)]], size=14, after=0)
    text(slide, 0.92, 5.7, 11.5, 1.1, [
        [("Conference / journal: ", True), ("not submitted yet; target venue to be confirmed with the guide.",
                                            False, RED)],
        [("Video (2–3 min): ", True), ("to be recorded from the live demo.", False, RED)],
    ], size=15, bullets=True, after=4)


REFS = [
    "A. Marafioti et al., “SmolVLM: Redefining small and efficient multimodal models,” arXiv:2504.05299, 2025.",
    "Y. Li et al., “Evaluating object hallucination in large vision-language models,” in Proc. EMNLP, 2023.",
    "A. Rohrbach et al., “Object hallucination in image captioning,” in Proc. EMNLP, 2018.",
    "T. Yu et al., “RLHF-V: Towards trustworthy MLLMs via behavior alignment from fine-grained correctional human "
    "feedback,” in Proc. CVPR, 2024.",
    "G. Jocher and J. Qiu, “Ultralytics YOLO11,” 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "S. Leng et al., “Mitigating object hallucinations in large vision-language models through visual contrastive "
    "decoding,” in Proc. CVPR, 2024.",
    "Q. Huang et al., “OPERA: Alleviating hallucination in multi-modal large language models via over-trust penalty "
    "and retrospection-allocation,” in Proc. CVPR, 2024.",
    "S. Yin et al., “Woodpecker: Hallucination correction for multimodal large language models,” arXiv:2310.16045, 2023.",
    "C. H. Bahnsen and T. B. Moeslund, “Rain removal in traffic surveillance: Does it matter?,” IEEE Trans. Intell. "
    "Transp. Syst., vol. 20, no. 8, pp. 2802–2819, 2019.",
    "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and "
    "perturbations,” in Proc. ICLR, 2019.",
    "R. H. Byrd, P. Lu, J. Nocedal, and C. Zhu, “A limited memory algorithm for bound constrained optimization,” "
    "SIAM J. Sci. Comput., vol. 16, no. 5, pp. 1190–1208, 1995.",
]


def s_references(slide):
    clean_slide(slide)
    paras = [[(f"[{i}]  ", True), (r, False)] for i, r in enumerate(REFS, 1)]
    text(slide, 0.92, 1.4, 11.5, 5.5, paras, size=13, after=5)


def s_thanks(slide):
    pass  # the template's "Thank You" slide stays as it is


def build(src, out):
    prs = Presentation(src)
    sl = list(prs.slides)
    assert len(sl) == 16, len(sl)
    s_title(sl[0])
    clean_slide(sl[1], keep_body=True)  # the outline list itself is kept from the template
    plan = [s_abstract, s_modules, s_algorithm, s_demo, s_results1, s_results2, s_results3, s_results4, s_depth,
            s_domains, s_frontiers, s_documentation, s_references]
    for fn, slide in zip(plan, sl[2:15]):
        fn(slide)
    prs.save(out)
    print("wrote", out)


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else str(HERE / "template_structured.pptx")
    out = sys.argv[2] if len(sys.argv) > 2 else str(HERE / "ESA Phase-3 - VIGIL.pptx")
    build(src, out)
