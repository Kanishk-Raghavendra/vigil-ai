"""Build the VIGIL capstone poster (PES template layout) as a one-slide PPTX.

    python docs/poster/make_figures.py && python docs/poster/build_poster.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches as _Inches, Mm, Pt as _Pt

HERE = Path(__file__).parent
FIG = HERE / "figures"
LOGO = HERE / "pes_logo.png"
OUT = HERE / "VIGIL_Poster.pptx"
PHOTOS = HERE / "photos"

TITLE = "VIGIL: Real-Time Edge Device Hallucination Detector"
NAVY = RGBColor(0x1F, 0x29, 0x66)
BLUE = RGBColor(0x5F, 0xC1, 0xDC)
GREEN = RGBColor(0x7F, 0xBA, 0x00)
PURPLE = RGBColor(0xB1, 0x9C, 0xD9)
GREY = RGBColor(0x80, 0x80, 0x80)
INK = RGBColor(0x1F, 0x29, 0x37)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

# A3 landscape (420 x 297 mm). The layout is drawn on a 20-unit-wide grid with the A3 aspect ratio and every
# length and font size is scaled by S, so the poster prints at A3 without distortion.
W = 20.0
H = W * 297 / 420  # 14.14 grid units
S = (420 / 25.4) / W  # inches per grid unit


def Inches(v):
    return _Inches(v * S)


def Pt(v):
    return _Pt(v * S)


prs = Presentation()
prs.slide_width, prs.slide_height = Mm(420), Mm(297)
s = prs.slides.add_slide(prs.slide_layouts[6])


def text(x, y, w, h, paras, size=14, color=INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
         spacing=1.05, after=4):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for m in ("margin_left", "margin_right", "margin_top", "margin_bottom"):
        setattr(tf, m, Inches(0.04))
    for i, p in enumerate(paras):
        if isinstance(p, str):
            p = [(p, bold)]
        para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        para.space_after = Pt(after)
        for run_text, b in p:
            r = para.add_run()
            r.text = run_text
            r.font.size, r.font.bold, r.font.name = Pt(size), b, FONT
            r.font.color.rgb = color
    return tb


def bullets(x, y, w, h, items, size=14, after=5):
    """items: str or list of (text, bold) runs; a leading '  ' marks a sub-bullet."""
    paras = []
    for it in items:
        runs = [(it, False)] if isinstance(it, str) else it
        first = runs[0][0]
        sub = first.startswith("  ")
        mark = "    – " if sub else "• "
        paras.append([(mark + first.lstrip(), runs[0][1])] + list(runs[1:]))
    return text(x, y, w, h, paras, size=size, after=after)


def pill(x, y, w, label, color, h=0.62):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = 0.5
    sh.fill.solid()
    sh.fill.fore_color.rgb = color
    sh.line.fill.background()
    sh.shadow.inherit = False
    tf = sh.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = label
    r.font.size, r.font.bold, r.font.name = Pt(19), True, FONT
    r.font.color.rgb = WHITE


def picture(path, x, y, w=None, h=None):
    return s.shapes.add_picture(str(path), Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def caption(x, y, w, t):
    text(x, y, w, 0.3, [t], size=11, color=GREY, align=PP_ALIGN.CENTER)


# ---------------------------------------------------------------- header
box = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.5), Inches(0.4), Inches(2.0), Inches(1.75))
box.fill.solid()
box.fill.fore_color.rgb = WHITE
box.line.color.rgb = INK
box.line.width = Pt(1.2)
picture(LOGO, 0.62, 0.42, h=1.71)
band = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(2.5), Inches(0.4), Inches(W - 3.0), Inches(1.75))
band.fill.solid()
band.fill.fore_color.rgb = NAVY
band.line.fill.background()
text(2.7, 0.48, W - 3.4, 0.85, [TITLE], size=34, color=WHITE, bold=True, align=PP_ALIGN.CENTER,
     anchor=MSO_ANCHOR.MIDDLE)
text(2.7, 1.33, W - 3.4, 0.8, ["Department of Computer Science and Engineering (AI&ML)",
                                "PES University, RR Campus, Bengaluru - 560085."],
     size=17, color=WHITE, bold=True, align=PP_ALIGN.CENTER, after=0)

# column geometry (absolute inches)
C1, C2, C3 = 0.4, 6.85, 13.35
CW = 6.2
for x in (6.62, 13.12):
    ln = s.shapes.add_connector(1, Inches(x), Inches(2.3), Inches(x), Inches(12.2))
    ln.line.color.rgb = GREY
    ln.line.width = Pt(3)
ROW2 = 5.05  # second row of pills (key features / methodology)

# ---------------------------------------------------------------- column 1
pill(C1, 2.3, CW, "PROBLEM STATEMENT", BLUE)
bullets(C1 + 0.1, 3.0, CW - 0.2, 2.4, [
    "Small vision-language models (VLMs) on edge CCTV describe scenes in words, but they hallucinate: "
    "they report cars, people or trucks that are not there.",
    "Rain, fog and darkness hide visual evidence, so the model fills the gap with what a street "
    "\"usually\" contains.",
    [("The VLM's own confidence cannot flag these errors", True), (", so its output becomes false alerts "
                                                                    "and wrong reports.", False)],
    "Scope: check every object the VLM claims, in real time, on the edge device.",
], size=12.5, after=3)

pill(C1, ROW2, CW, "KEY FEATURES", BLUE)
bullets(C1 + 0.1, ROW2 + 0.7, CW - 0.2, 2.2, [
    [("Real LVLM on the edge", True), (" (SmolVLM 256M / 500M), tested against human labels", False)],
    [("Per-claim verdict", True), (": grounded / unconfirmed / hallucination, with a reason", False)],
    [("Temporal evidence", True), (": 5-frame detector window, not a single frame", False)],
    [("Plug-in & model-agnostic", True), (": no VLM retraining; the check costs ~3 ms", False)],
    [("Async real-time design", True), (": detector keeps up at 10 fps, VLM runs in the background",
                                         False)],
], size=12.5, after=3)

pill(C1, 7.85, CW, "RESULTS AND DISCUSSION", BLUE)


def fig_with_caption(col, y, fig, cap, fw):
    pic = picture(FIG / fig, col + (CW - fw) / 2, y, w=fw)
    y += pic.height / 914400 / S  # EMU -> grid units
    caption(col, y, CW, cap)


fig_with_caption(C1, 8.55, "chair_by_condition.png", "Captions with ≥1 invented object, AAU RainSnow (human labels)", 5.4)

# ---------------------------------------------------------------- column 2
pill(C2, 2.3, CW, "OBJECTIVES", GREEN)
bullets(C2 + 0.1, 3.0, CW - 0.2, 2.3, [
    "Run a real edge-sized VLM on live traffic camera video.",
    "Measure how often it hallucinates, against human labels, in clean and bad weather.",
    "Build a real-time checker that verifies each claimed object against independent detector "
    "evidence and explains every verdict.",
    "Show the pipeline fits edge boards (Raspberry Pi 5, Jetson Orin Nano) at 10 fps.",
], size=13, after=3)

pill(C2, ROW2, CW, "PROPOSED METHODOLOGY", GREEN)
bullets(C2 + 0.1, ROW2 + 0.7, CW - 0.2, 4.3, [
    [("Claims: ", True), ("object words parsed from the caption (negation-aware) + POPE-style yes/no "
                          "probes, P(yes) from the first answer token; impossible objects (boat, train…) "
                          "as sanity probes.", False)],
    [("Evidence: ", True), ("YOLO11n on every frame; per-class max confidence, count and a confusable-"
                            "vehicle cue over the last 5 frames.", False)],
    [("Checker: ", True), ("sign-constrained logistic regression → P(object really present); threshold "
                           "keeps 95% of true claims.", False)],
    [("Evaluation: ", True), ("AAU RainSnow, 110 frames × 7 conditions; leave-one-intersection-out; "
                              "POPE, CHAIR, AUROC, bootstrap CIs.", False)],
    [("Edge profiling: ", True), ("Pi 5 (fp32 / int8), Jetson Orin Nano, Jetson Nano.", False)],
    [("Stack: ", True), ("PyTorch, HF Transformers, Ultralytics YOLO11, SciPy, FastAPI, React.", False)],
], size=12.5, after=3)
fig_with_caption(C2, 8.6, "auroc.png", "Telling real from hallucinated claims (unseen intersections)", 5.1)

# ---------------------------------------------------------------- column 3
pill(C3, 2.3, CW, "SYSTEM ARCHITECTURE", PURPLE)
picture(FIG / "architecture.png", C3 + (CW - 4.9) / 2, 3.0, w=4.9)

pill(C3, 7.25, CW, "CONCLUSION AND FUTURE WORK", PURPLE)
bullets(C3 + 0.1, 7.95, CW - 0.2, 5.7, [
    [("Key findings", True)],
    [("  37% (256M) and 53% (500M) of object claims are false", True), ("; up to 61–62% of captions invent "
                                                                        "an object in fog or low light.", False)],
    [("  The VLM cannot judge itself: ", False), ("its confidence is worse than chance", True),
     (" (AUROC 0.33 / 0.45).", False)],
    [("  VIGIL's grounded checker restores a usable signal (AUROC 0.69 / 0.66); the 5-frame window adds "
      "+0.05.", False)],
    [("  500M: false \"yes\" to absent road objects 26.9% → 21.1%, keeping 94% of true claims.", False)],
    [("  Edge: detector + checker 20–45 ms/frame on every board profile; checker ~3 ms.", False)],
    [("Limitation: ", True), ("when the detector also fails (night, heavy rain), real and invented objects "
                              "look alike. Edge timings are emulated on an Apple M3.", False)],
    [("Future work: ", True), ("thermal / radar evidence, \"too dark to judge\" quality cues, on-board "
                               "Pi/Jetson runs, int8 ONNX builds, comparison with Woodpecker / VCD.", False)],
    [("Applications: ", True), ("smart-city traffic monitoring, incident reports, CCTV video search, "
                                "assistive scene description.", False)],
], size=12, after=3)

# ---------------------------------------------------------------- authors: full-width strip under the columns
rule = s.shapes.add_connector(1, Inches(0.5), Inches(12.35), Inches(W - 0.5), Inches(12.35))
rule.line.color.rgb = GREY
rule.line.width = Pt(3)
AY = 12.55
ph_w, ph_h = 0.85, 1.06
text(0.5, AY, 1.6, ph_h, ["Authors:"], size=16, bold=True, anchor=MSO_ANCHOR.MIDDLE)
people = [("keshav_jk", "Keshav JK", "PES1UG23CS298"),
          ("d_karthikeyan", "D Karthikeyan", "PES1UG23AM139"),
          ("hariraam_k", "Hariraam K", "PES1UG23AM129"),
          ("kanishk_raghavendra", "Kanishk Raghavendra", "PES1UG23AM135"),
          ("mohammad_asif_raibag", "Dr. Mohammad Asif Raibag", "Guide")]
x0, slot = 2.2, (W - 0.4 - 2.2) / len(people)
for i, (key, name, role) in enumerate(people):
    x = x0 + i * slot
    pic = picture(PHOTOS / f"{key}_crop.jpg", x, AY, w=ph_w, h=ph_h)
    pic.line.color.rgb = GREY
    pic.line.width = Pt(0.75)
    text(x + ph_w + 0.1, AY, slot - ph_w - 0.15, ph_h, [[(name, True)], [(role, False)]], size=12.5, after=0,
         spacing=1.0, anchor=MSO_ANCHOR.MIDDLE)

prs.save(OUT)
print("wrote", OUT)
