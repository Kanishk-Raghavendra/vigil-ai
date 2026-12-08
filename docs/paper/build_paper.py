"""Builds the IEEE-style conference draft (two-column, A4) on the VIGIL edge-VLM hallucination checker.

  python docs/paper/build_paper.py            -> docs/paper/VIGIL_IEEE_draft.docx
Numbers come from docs/uaev_results/lvlm/ (LVLM_RESULTS.md, edge_profiles.json); see docs/LVLM_CHECKER.md.
Citations are written as [[key]] or [[key1,key2]] and numbered in order of first use.
The earlier UAEV draft is kept in docs/paper/archive_uaev/.
"""
import re
import sys
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt

ROOT = Path(__file__).resolve().parents[2]
FIGL = ROOT / "docs" / "report" / "figures" / "lvlm"
FONT = "Times New Roman"
COL_W = 3.45  # inches, one column on A4 with IEEE margins

TITLE = "VIGIL: Real-Time Detection of Object Hallucination in Edge Vision-Language Models for Traffic Cameras"
AUTHORS = ["Keshav JK", "D Karthikeyan", "Hariraam K", "Kanishk Raghavendra", "Mohammad Asif Raibag"]
AFFIL = ["Dept. of Computer Science and Engineering (AI&ML)", "PES University", "Bengaluru, India"]

# TODO(team): check every reference against the original source before submission.
REFS = {
    "smolvlm": "A. Marafioti et al., “SmolVLM: Redefining small and efficient multimodal models,” arXiv:2504.05299, 2025.",
    "chair": "A. Rohrbach, L. A. Hendricks, K. Burns, T. Darrell, and K. Saenko, “Object hallucination in image captioning,” in Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP), 2018.",
    "pope": "Y. Li, Y. Du, K. Zhou, J. Wang, W. X. Zhao, and J.-R. Wen, “Evaluating object hallucination in large vision-language models,” in Proc. Conf. Empirical Methods Natural Lang. Process. (EMNLP), 2023.",
    "rlhfv": "T. Yu et al., “RLHF-V: Towards trustworthy MLLMs via behavior alignment from fine-grained correctional human feedback,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.",
    "llavarlhf": "Z. Sun et al., “Aligning large multimodal models with factually augmented RLHF,” arXiv:2309.14525, 2023.",
    "vcd": "S. Leng et al., “Mitigating object hallucinations in large vision-language models through visual contrastive decoding,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.",
    "opera": "Q. Huang et al., “OPERA: Alleviating hallucination in multi-modal large language models via over-trust penalty and retrospection-allocation,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.",
    "woodpecker": "S. Yin et al., “Woodpecker: Hallucination correction for multimodal large language models,” arXiv:2310.16045, 2023.",
    "yolo11": "G. Jocher and J. Qiu, “Ultralytics YOLO11,” 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "amber": "J. Wang et al., “AMBER: An LLM-free multi-dimensional benchmark for MLLMs hallucination evaluation,” arXiv:2311.07397, 2023.",
    "hallusionbench": "T. Guan et al., “HallusionBench: An advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.",
    "lure": "Y. Zhou et al., “Analyzing and mitigating object hallucination in large vision-language models,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2024.",
    "coco": "T.-Y. Lin et al., “Microsoft COCO: Common objects in context,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2014.",
    "gunjal": "A. Gunjal, J. Yin, and E. Bas, “Detecting and preventing hallucinations in large vision language models,” in Proc. AAAI Conf. Artif. Intell., 2024.",
    "groundingdino": "S. Liu et al., “Grounding DINO: Marrying DINO with grounded pre-training for open-set object detection,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2024.",
    "imagenetc": "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.",
    "cococ": "C. Michaelis et al., “Benchmarking robustness in object detection: Autonomous driving when winter is coming,” arXiv:1907.07484, 2019.",
    "aau": "C. H. Bahnsen and T. B. Moeslund, “Rain removal in traffic surveillance: Does it matter?,” IEEE Trans. Intell. Transp. Syst., vol. 20, no. 8, pp. 2802–2819, 2019.",
    "lbfgsb": "R. H. Byrd, P. Lu, J. Nocedal, and C. Zhu, “A limited memory algorithm for bound constrained optimization,” SIAM J. Sci. Comput., vol. 16, no. 5, pp. 1190–1208, 1995.",
    "transformers": "T. Wolf et al., “Transformers: State-of-the-art natural language processing,” in Proc. Conf. Empirical Methods Natural Lang. Process.: Syst. Demonstrations, 2020.",
    "pytorch": "A. Paszke et al., “PyTorch: An imperative style, high-performance deep learning library,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2019.",
    "bootstrap": "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.",
    "boards": "Raspberry Pi Ltd., “Raspberry Pi 5 product brief,” 2023; NVIDIA, “Jetson Orin Nano series data sheet,” 2023.",
    "quant": "B. Jacob et al., “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2018.",
}
ORDER = []  # citation keys in order of first use

doc = Document()
_fig = [0]
_tab = [0]
_eq = [0]
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]


# ----------------------------------------------------------------------------- helpers

def cite(text):
    def rep(m):
        nums = []
        for k in m.group(1).split(","):
            k = k.strip()
            assert k in REFS, k
            if k not in ORDER:
                ORDER.append(k)
            nums.append(ORDER.index(k) + 1)
        return ", ".join(f"[{n}]" for n in nums)
    return re.sub(r"\[\[([a-z0-9_, ]+)\]\]", rep, text)


def _runs(p, text, size=10, bold=False, italic=False):
    """Text with *italic* and **bold** spans."""
    for part in re.split(r"(\*\*[^*]+\*\*|\*[^*]+\*)", cite(text)):
        if not part:
            continue
        b, i = bold, italic
        if part.startswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("*"):
            part, i = part[1:-1], True
        r = p.add_run(part)
        r.bold, r.italic = b, i
        r.font.size = Pt(size)
        r.font.name = FONT
    return p


def para(text, indent=True, align=WD_ALIGN_PARAGRAPH.JUSTIFY, size=10, after=0, before=0):
    p = doc.add_paragraph()
    p.alignment = align
    f = p.paragraph_format
    f.first_line_indent = Inches(0.14) if indent else None
    f.space_after, f.space_before = Pt(after), Pt(before)
    f.line_spacing = 1.0
    return _runs(p, text, size)


def section(title):
    num = ROMAN[section.n]
    section.n += 1
    sub.n = 0
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{num}. {title.upper()}")
    r.font.size, r.font.name = Pt(10), FONT
    r.font.small_caps = True


section.n = 0


def sub(title):
    letter = "ABCDEFGHIJ"[sub.n]
    sub.n += 1
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(f"{letter}. {title}")
    r.italic, r.font.size, r.font.name = True, Pt(10), FONT


sub.n = 0


def equation(expr):
    _eq[0] += 1
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(3)
    p.paragraph_format.space_after = Pt(3)
    ts = p.paragraph_format.tab_stops
    ts.add_tab_stop(Inches(COL_W / 2), WD_TAB_ALIGNMENT.CENTER)
    ts.add_tab_stop(Inches(COL_W), WD_TAB_ALIGNMENT.RIGHT)
    r = p.add_run("\t" + expr)
    r.italic, r.font.size, r.font.name = True, Pt(10), "Cambria Math"
    r2 = p.add_run(f"\t({_eq[0]})")
    r2.font.size, r2.font.name = Pt(10), FONT
    return _eq[0]


def figure(path, caption, width=COL_W):
    _fig[0] += 1
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Inches(width))
    c = doc.add_paragraph()
    c.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    c.paragraph_format.space_after = Pt(6)
    _runs(c, f"Fig. {_fig[0]}. ", size=8)
    _runs(c, caption, size=8)
    return _fig[0]


def _border(cell, edge, sz=6):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn("w:tcBorders"))
    if b is None:
        b = OxmlElement("w:tcBorders")
        tcPr.append(b)
    e = OxmlElement(f"w:{edge}")
    e.set(qn("w:val"), "single")
    e.set(qn("w:sz"), str(sz))
    e.set(qn("w:color"), "000000")
    b.append(e)


def table(caption, rows, widths, size=7.5, bold_rows=(), right_from=1):
    _tab[0] += 1
    for line, sc in ((f"TABLE {ROMAN[_tab[0] - 1]}", False), (caption, True)):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.keep_with_next = True
        p.paragraph_format.space_before = Pt(6 if not sc else 0)
        p.paragraph_format.space_after = Pt(0 if not sc else 3)
        r = p.add_run(line)
        r.font.size, r.font.name, r.font.small_caps = Pt(8), FONT, sc
    t = doc.add_table(rows=len(rows), cols=len(rows[0]))
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, w in enumerate(widths):
        t.columns[j].width = Inches(w)
    for i, row in enumerate(rows):
        trPr = t.rows[i]._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.width = Inches(widths[j])
            p = cell.paragraphs[0]
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.keep_with_next = i < len(rows) - 1
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if j < right_from else WD_ALIGN_PARAGRAPH.CENTER
            r = p.add_run(str(val))
            r.font.size, r.font.name = Pt(size), FONT
            r.bold = i in bold_rows
            if i == 0:
                _border(cell, "top", 8)
                _border(cell, "bottom", 4)
            if i == len(rows) - 1:
                _border(cell, "bottom", 8)
    sp = doc.add_paragraph()
    sp.paragraph_format.space_after = Pt(4)
    sp.paragraph_format.line_spacing = 0.6
    return _tab[0]


def _cols(sec, n):
    sp = sec._sectPr
    for c in sp.findall(qn("w:cols")):
        sp.remove(c)
    c = OxmlElement("w:cols")
    c.set(qn("w:num"), str(n))
    c.set(qn("w:space"), str(int(0.17 * 1440)))
    sp.append(c)


def new_section(ncols):
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    _cols(sec, ncols)
    return sec


def bullets(items):
    for k, it in enumerate(items, 1):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        f = p.paragraph_format
        f.left_indent, f.first_line_indent = Inches(0.25), Inches(-0.17)
        f.space_after = Pt(1)
        _runs(p, f"{k})  " + it)


# ----------------------------------------------------------------------------- content

def front():
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin, sec.bottom_margin = Mm(19), Mm(43)
    sec.left_margin = sec.right_margin = Mm(14.32)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(10)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    st.paragraph_format.space_after = Pt(0)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(12)
    r = p.add_run(TITLE)
    r.font.size, r.font.name = Pt(22), FONT

    t = doc.add_table(rows=1, cols=3)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    lines = [[AUTHORS[0], AUTHORS[1]], [AUTHORS[2], AUTHORS[3]], [AUTHORS[4] + " (Guide)"]]
    for j, names in enumerate(lines):
        cell = t.cell(0, j)
        cell.width = Inches(2.5)
        first = True
        for nm in names:
            for k, txt in enumerate([nm] + AFFIL):
                q = cell.paragraphs[0] if first else cell.add_paragraph()
                first = False
                q.alignment = WD_ALIGN_PARAGRAPH.CENTER
                q.paragraph_format.space_after = Pt(0 if k < len(AFFIL) else 6)
                r = q.add_run(txt)
                r.font.size, r.font.name = Pt(11 if k == 0 else 9), FONT
                r.italic = k == 1
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    new_section(2)


def abstract():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run("Abstract")
    r.bold, r.italic, r.font.size = True, True, Pt(9)
    _runs(p, "—Vision-language models (VLMs) small enough to run beside a traffic camera can describe a scene in "
             "words, but they hallucinate objects that are not there, and nothing in their output says when. We "
             "present VIGIL, a real-time detector of object hallucination for edge VLMs. Every object the VLM claims, "
             "in a caption or in a yes/no answer, is checked against an independent YOLO11n detector over the last "
             "five frames, and a sign-constrained logistic model returns a verdict with a reason in about 3 ms. The "
             "VLM runs asynchronously, so the camera path keeps 10 fps. On human-labelled AAU RainSnow footage under "
             "clean, rain, fog, low-light and noise conditions, 36.6% (SmolVLM-256M) and 52.6% (SmolVLM-500M) of "
             "claimed objects were absent, and the models' own confidence ranked their claims worse than chance "
             "(AUROC 0.33 and 0.45). Tested on unseen intersections, VIGIL reaches AUROC 0.69 and 0.66 and cuts the "
             "500M model's false “yes” rate on absent road objects from 26.9% to 21.1% while keeping 94% of true "
             "claims. Emulated Raspberry Pi 5 and Jetson Orin Nano profiles fit the memory and frame-rate budget.",
          size=9, bold=True)
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    q.paragraph_format.space_before = Pt(6)
    r = q.add_run("Index Terms")
    r.bold, r.italic, r.font.size = True, True, Pt(9)
    _runs(q, "—vision-language models, object hallucination, edge computing, traffic surveillance, adverse weather, "
             "grounded verification", size=9, bold=True)


def introduction():
    section("Introduction")
    para("Vision-language models (VLMs) turn an image into free text: a caption, or the answer to a question such as "
         "“is there a bus at the stop?”. Recent small models such as SmolVLM [[smolvlm]] have only a few hundred "
         "million parameters and fit on boards like the Raspberry Pi 5 or the Jetson Orin Nano, which makes it "
         "possible to put a VLM next to a traffic camera instead of sending video to a data centre.", indent=False)
    para("The difficulty is that VLMs hallucinate: they mention objects that are not in the image [[chair,pope]]. "
         "Small models are worse, because they see the frame through few visual tokens and lean more on the language "
         "prior, and an outdoor camera makes the image worse still through rain, fog, darkness and sensor noise. When "
         "the evidence is weak, the model writes what a street usually contains (Fig. 1). For a monitoring system, an "
         "invented pedestrian or truck is a false alert, and operators who see many false alerts stop trusting the "
         "system.")
    figure(FIGL / "examples.jpg", "Hallucinations of SmolVLM on AAU RainSnow frames. Red: objects the VLM claimed that "
                                  "the human labels say are absent; green: claims that are correct.")
    para("Most remedies proposed for large VLMs do not fit this setting. Retraining with preference data "
         "[[rlhfv,llavarlhf]] needs labelled data and compute for every model, decoding-time methods [[vcd,opera]] "
         "run the model several times per answer, and post-hoc correction with a large external model [[woodpecker]] "
         "does not fit on the device. The model's own confidence would be the cheapest check, but we show that on "
         "traffic footage it is *worse than chance*.")
    para("We therefore check each claim against an independent, cheap source of visual evidence: a real-time object "
         "detector that is already running on the camera. Our contributions are:")
    bullets([
        "A measurement of object hallucination in two edge VLMs on real, human-labelled traffic footage in bad "
        "weather, with captions (CHAIR [[chair]]) and yes/no probes (POPE [[pope]]) under seven image conditions.",
        "VIGIL, a real-time checker that verifies every claimed object against a five-frame YOLO11n [[yolo11]] "
        "evidence window with a sign-constrained logistic model, and explains each verdict.",
        "A leave-one-intersection-out evaluation with bootstrap confidence intervals, and memory and latency profiles "
        "for three edge boards.",
    ])


def related():
    section("Related Work")
    sub("Object Hallucination in VLMs")
    para("CHAIR [[chair]] measures the share of mentioned objects, and of captions, that are not in the image. POPE "
         "[[pope]] asks balanced yes/no questions about present and absent objects, and AMBER [[amber]] and "
         "HallusionBench [[hallusionbench]] extend these ideas. Causes studied include co-occurrence statistics and "
         "uncertainty late in the caption [[lure]]. These benchmarks use clean photographs such as COCO [[coco]] and "
         "large models; we measure small models on degraded traffic video.", indent=False)
    sub("Reducing Hallucination")
    para("Training-time methods align the model with human feedback [[rlhfv,llavarlhf]] or train a separate "
         "hallucination classifier [[gunjal]]. Inference-time methods change decoding [[vcd,opera]], and Woodpecker "
         "[[woodpecker]] corrects captions with a detector and a large language model. VIGIL also uses a detector "
         "for grounding, as Woodpecker does, but without any second language model, so that the whole check fits the "
         "time and memory budget of an edge board.", indent=False)
    sub("Detectors and Bad Weather")
    para("YOLO detectors [[yolo11]] run in real time on small hardware, and open-set detectors such as Grounding DINO "
         "[[groundingdino]] are more general but much slower. Detector accuracy drops under corruptions "
         "[[imagenetc,cococ]], which matters here because the detector is our source of evidence. AAU RainSnow "
         "[[aau]] provides real rain and snow footage from traffic intersections with human labels.", indent=False)


def method():
    section("Method")
    figure(FIGL / "architecture.png", "VIGIL pipeline. YOLO11n runs on every frame and fills a five-frame evidence "
                                      "window; the VLM runs asynchronously on the newest frame; each claim is "
                                      "scored by the checker and returned with a reason.", width=COL_W * 0.95)
    sub("Claims")
    para("The VLM produces claims in two ways. A *caption mention* is an object word parsed from a one-sentence "
         "caption, with plural forms and negations (“no cars”) handled. A *probe answer* comes from a POPE-style "
         "question “Is there a ⟨object⟩ in the image? Answer yes or no.”; we read P(yes) from the softmax over the "
         "“Yes” and “No” tokens at the first answer position, and a probability above 0.5 counts as a claim. We "
         "probe six road classes (person, bicycle, car, motorcycle, bus, truck) and four objects that never occur at "
         "these intersections (boat, train, airplane, horse).", indent=False)
    sub("Detector Evidence Window")
    para("YOLO11n runs on every frame. For each claim about class *c* the checker uses the detections in the current "
         "frame and the four previous processed frames (stride 3), combining them by taking, for each feature, the "
         "element-wise maximum over the window:", indent=False)
    equation("e_c(t) = max_{k=0..4} f_c(D_{t-3k})")
    para("where *f_c* returns the highest confidence for class *c*, the log of one plus the number of detections of "
         "*c* above 0.25, the sum of their confidences, and the highest confidence among other vehicle classes, "
         "which captures “the detector sees a car, not a truck”. The window makes the evidence robust to a single "
         "missed frame.", indent=False)
    sub("Sign-Constrained Checker")
    para("With the VLM's own log-odds *ℓ* and the standardised evidence *z*, the checker estimates the probability "
         "that the claimed object is really present:", indent=False)
    equation("p = σ(w_0 ℓ + wᵀz + b),   w_0, w_1..w_3 ≥ 0")
    para("The weights are fitted by L-BFGS-B [[lbfgsb]] with L2 regularisation. The sign constraints encode domain "
         "knowledge: more detector support, or more VLM confidence, may only *raise* trust; only the "
         "other-vehicle cue is free. This keeps the model monotone and its verdicts explainable, and it prevents it "
         "from learning scene-specific shortcuts. A claim with *p* below a threshold *τ* is flagged, where *τ* is set "
         "on the training data so that 95% of true claims are kept. Each verdict carries a reason drawn from the "
         "evidence, such as “no bus found by the detector in this frame”, “the detector sees a different vehicle "
         "class here, not a truck”, or, when the detector has no evidence either way, “no detector support yet (not "
         "contradicted)”.", indent=False)
    sub("Real-Time Operation")
    para("The detector and checker run in the camera loop. The VLM runs in a worker thread on the newest frame; when "
         "its result arrives, its claims are checked against the current evidence window and the interface shows "
         "how many frames old the VLM result is. The camera path therefore keeps its frame rate however slow the VLM "
         "is on a given board.", indent=False)


def setup():
    section("Experimental Setup")
    sub("Data and Conditions")
    para("We use 110 frames from AAU RainSnow [[aau]] (5 per clip, 22 clips, 7 intersections), which contains real "
         "rain and snow by day and night. Each frame is masked to the clip's annotated region, so that an object "
         "the labels do not list is truly absent, and classes with ignore regions in the frame are not scored. Each "
         "frame is tested in seven conditions: as recorded (clean), and with synthetic rain at levels 1, 3 and 5, "
         "fog 3, low light 3 and Gaussian noise 3 [[imagenetc]] added on top, giving 770 cases per model (Fig. 3).",
         indent=False)
    figure(FIGL / "conditions.jpg", "One AAU RainSnow frame under the seven test conditions.")
    sub("Models")
    para("We evaluate SmolVLM-256M and SmolVLM-500M [[smolvlm]] through Hugging Face Transformers [[transformers]] "
         "and PyTorch [[pytorch]], with image splitting disabled and the longest image side at 512 pixels. The "
         "detector is YOLO11n [[yolo11]] with COCO [[coco]] classes.", indent=False)
    sub("Metrics and Protocol")
    para("For probes we report the hallucination rate (share of “yes” answers on absent road objects), the “yes” "
         "rate on impossible objects, and recall. For captions we report CHAIR_i and CHAIR_s [[chair]]. The "
         "checker is trained and tested *leave-one-intersection-out*, so it is never tested on an intersection it "
         "saw in training, and is compared with the VLM's own P(yes) and with the detector alone. We report AUROC "
         "for “the claimed object is present”, and, at the deployed threshold, the share of false claims caught and "
         "of true claims flagged, with 95% confidence intervals from a bootstrap over clips [[bootstrap]]. The "
         "deployed feature set (evidence only, no image-quality cues) was fixed on a 30-frame pilot before the full "
         "run.", indent=False)
    sub("Edge Profiles")
    para("We profile three boards from their published specifications [[boards]]: a Raspberry Pi 5 8 GB (CPU, fp32 and "
         "dynamic int8 [[quant]]), a Jetson Orin Nano 8 GB and a Jetson Nano 4 GB (GPU, fp16). Our development "
         "machine is an Apple M3, so latencies are *emulated*: CPU boards with the board's thread count, GPU boards "
         "with the M3 GPU in fp16. Memory footprints carry over; latencies are indicative only.", indent=False)


def results():
    section("Results")
    sub("Edge VLMs Hallucinate Often")
    table("Hallucination of the two VLMs (110 frames × 7 conditions)", [
        ["Metric", "256M", "500M"],
        ["Claimed objects that are false", "36.6%", "52.6%"],
        ["Captions with ≥1 invented object (CHAIR_s)", "42.0%", "47.6%"],
        ["Invented object mentions (CHAIR_i)", "31.0%", "35.3%"],
        ["“Yes” to an absent road object (POPE)", "5.1%", "26.9%"],
        ["“Yes” to an impossible object", "0.5%", "2.2%"],
        ["Recall of present road objects", "19.2%", "57.1%"],
        ["Median caption / 10 probes (M3 GPU)", "0.62 / 2.5 s", "1.2 / 2.6 s"],
    ], [1.95, 0.7, 0.7])
    para("Table I shows that both models hallucinate often. The 256M model mostly *under*-claims: it rarely answers "
         "“yes” and misses four in five present objects. The 500M model sees more, but invents far more: over half "
         "of its claims are false. Caption hallucination peaks in low light for the 256M model (CHAIR_s 61.5%) and "
         "in fog for the 500M model (61.4%) (Fig. 4). Typical errors follow scene statistics: a person added next "
         "to a lone car, trucks added to a scene with a bus, or a bicycle where there is only a car.", indent=False)
    figure(FIGL / "chair_by_condition.png", "Captions with at least one hallucinated object (CHAIR_s) per condition.")
    sub("The VLM Cannot Tell When It Is Wrong")
    table("AUROC for “the claimed object is present”, leave-one-intersection-out", [
        ["Score", "256M", "500M"],
        ["VLM's own P(yes)", "0.326", "0.450"],
        ["Detector alone", "0.705", "0.625"],
        ["VIGIL, single-frame evidence", "0.635", "0.610"],
        ["VIGIL, 5-frame window (deployed)", "0.688", "0.664"],
        ["VIGIL + image-quality cues", "0.720", "0.689"],
    ], [1.95, 0.7, 0.7], bold_rows=(4,))
    para("The VLM's own confidence separates true from false claims worse than chance (Table II): it is most "
         "confident when it is wrong, so it cannot serve as the safety check. Grounding in the detector restores a "
         "usable signal. The five-frame window adds about 0.05 AUROC over a single frame for both models. For the "
         "500M model VIGIL beats the detector alone; for the 256M model the detector alone is marginally higher, "
         "because that model's few claims are mostly on clearly visible objects. In both deployed checkers the "
         "fitted weight on the VLM's log-odds is zero: once detector evidence is available, the VLM's confidence "
         "adds nothing. Image-quality cues raise AUROC slightly, but we keep the pre-registered evidence-only model "
         "so that the reported numbers are not tuned on the test data.", indent=False)
    sub("Effect at the Deployed Threshold")
    para("At the deployed threshold (keep 95% of true claims) VIGIL catches 19.2% of the 500M model's false claims "
         "(95% CI 13.8–23.7%) and flags 6.0% of true ones. The false share falls from 52.6% to 48.8%, and the POPE "
         "hallucination rate on absent road objects falls from 26.9% to 21.1% while recall falls from 57.1% to "
         "52.5% (Fig. 5). The 256M model makes few probe claims and the checker removes almost nothing at 95%; at a "
         "70% target it catches 61.4% of false claims and cuts the false share from 36.6% to 23.1%, at the cost of "
         "26% of true claims. Under the heaviest rain (rain 5) the checker catches nothing for either model, because "
         "the detector also loses the objects.", indent=False)
    figure(FIGL / "before_after_500m.png", "SmolVLM-500M before and after the checker, per condition: share of "
                                           "claims that are hallucinated.")


def edge():
    sub("Edge Profiles")
    table("Emulated edge profiles (medians; claim latency = caption + 10 probes)", [
        ["Board", "Model", "YOLO+check", "Claim lat.", "Memory", "Fits"],
        ["Pi 5, fp32", "256M", "35 ms", "3.2 s", "~1.5 GB", "yes"],
        ["", "500M", "43 ms", "4.7 s", "~1.9 GB", "yes"],
        ["Pi 5, int8", "256M", "45 ms", "9.3 s", "~0.5 GB", "yes"],
        ["", "500M", "43 ms", "10.0 s", "~0.7 GB", "yes"],
        ["Orin Nano", "256M", "45 ms", "2.1 s", "~2.7 GB", "yes"],
        ["", "500M", "33 ms", "3.0 s", "~3.7 GB", "yes"],
        ["Nano 4 GB", "256M", "22 ms", "2.1 s", "~3.0 GB", "no"],
        ["", "500M", "31 ms", "3.0 s", "~3.7 GB", "no"],
    ], [0.72, 0.45, 0.75, 0.6, 0.55, 0.33], size=7)
    para("Every board keeps up with a 10 fps camera: YOLO11n plus the checker takes 20–45 ms per frame, and the "
         "check itself about 2–3 ms (Table III). The VLM is the bottleneck: a full set of verdicts takes 2–10 s, "
         "which is why it must run asynchronously. Dynamic int8 cut memory about three-fold but was slower in our "
         "emulation, because PyTorch's Arm int8 kernels are poorly optimised for these layers. Neither model fits "
         "the Jetson Nano 4 GB once a 1.5 GB operating-system reserve is counted, although the GPU memory figure is "
         "an over-estimate and needs confirming on the board.", indent=False)


def discussion():
    section("Discussion and Limitations")
    para("VIGIL is a *detector-grounded* filter: it can only catch hallucinations of objects the detector could have "
         "seen. At night and in heavy rain the detector also misses real objects, so true and false claims look "
         "alike, which caps how much can be removed without discarding real detections; at rain 5 nothing is "
         "caught. Many claims have no detector evidence at all, so the score is coarse and thresholds move in "
         "steps. Our study covers one dataset, two models from one family and 110 frames; the synthetic conditions "
         "are added on top of real weather; and the edge latencies are emulated on an M3, whose cores are faster "
         "than a Pi 5's. A larger, multi-site study, other VLM families, and measurements on the boards themselves "
         "are the next steps.", indent=False)


def conclusion():
    section("Conclusion")
    para("Small VLMs on traffic cameras hallucinate often, between a third and a half of their object claims, and "
         "their own confidence cannot tell when. VIGIL checks every claim against a real-time detector over a short "
         "time window with a sign-constrained, explainable model that costs a few milliseconds. On intersections it "
         "never saw, it restores a usable signal (AUROC 0.66–0.69 versus 0.33–0.45 for the VLM) and removes about "
         "a fifth of the 500M model's false claims while keeping 94% of the true ones, within the memory and "
         "frame-rate budget of current edge boards.", indent=False)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("ACKNOWLEDGMENT")
    r.font.size, r.font.name, r.font.small_caps = Pt(10), FONT, True
    para("We thank the Department of Computer Science and Engineering (AI&ML), PES University, for its support, and the "
         "creators of AAU RainSnow and SmolVLM for making them openly available.", indent=False)


def references():
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("REFERENCES")
    r.font.size, r.font.name, r.font.small_caps = Pt(10), FONT, True
    for n, k in enumerate(ORDER, 1):
        q = doc.add_paragraph()
        q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        f = q.paragraph_format
        f.left_indent, f.first_line_indent = Inches(0.3), Inches(-0.3)
        f.space_after = Pt(1)
        q.paragraph_format.tab_stops.add_tab_stop(Inches(0.3))
        r = q.add_run(f"[{n}]\t{REFS[k]}")
        r.font.size, r.font.name = Pt(8), FONT
    unused = [k for k in REFS if k not in ORDER]
    if unused:
        print("uncited references:", unused)


def build(out):
    front()
    abstract()
    introduction()
    related()
    method()
    setup()
    results()
    edge()
    discussion()
    conclusion()
    references()
    doc.core_properties.title = TITLE
    doc.core_properties.author = ", ".join(AUTHORS)
    doc.save(out)
    print("saved", out, "|", len(ORDER), "references,", _fig[0], "figures,", _tab[0], "tables")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "docs" / "paper" / "VIGIL_IEEE_draft.docx"))
