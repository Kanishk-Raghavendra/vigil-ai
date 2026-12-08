"""Builds the IEEE-style conference draft (two-column, A4) as a Word document.

  python docs/paper/build_paper.py            -> docs/paper/VIGIL_IEEE_draft.docx
All numbers are taken from docs/uaev_results/ (synthetic study, real study, publication study).
Citations are written as [[key]] or [[key1,key2]] and numbered in order of first use.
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
FIG = ROOT / "docs" / "report" / "figures"
FONT = "Times New Roman"
COL_W = 3.45  # inches, one column on A4 with IEEE margins

TITLE = ("What Transfers? Physics-Constrained False-Alarm Filtering for Edge Object Detectors "
         "in Real Bad Weather")
AUTHORS = ["Keshav JK", "D Karthikeyan", "Hariraam K", "Kanishk Raghavendra", "Mohammad Asif Raibag"]
AFFIL = ["Dept. of Computer Science and Engineering (AI&ML)", "PES University", "Bengaluru, India"]

REFS = {
    "yolo": "J. Redmon, S. Divvala, R. Girshick, and A. Farhadi, “You only look once: Unified, real-time object detection,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2016, pp. 779–788.",
    "yolov8": "G. Jocher, A. Chaurasia, and J. Qiu, “Ultralytics YOLOv8,” 2023. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "yolo11": "G. Jocher and J. Qiu, “Ultralytics YOLO11,” 2024. [Online]. Available: https://github.com/ultralytics/ultralytics",
    "rtdetr": "Y. Zhao et al., “DETRs beat YOLOs on real-time object detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR), 2024.",
    "imagenetc": "D. Hendrycks and T. Dietterich, “Benchmarking neural network robustness to common corruptions and perturbations,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2019.",
    "cococ": "C. Michaelis et al., “Benchmarking robustness in object detection: Autonomous driving when winter is coming,” arXiv:1907.07484, 2019.",
    "mcdropout": "Y. Gal and Z. Ghahramani, “Dropout as a Bayesian approximation: Representing model uncertainty in deep learning,” in Proc. Int. Conf. Mach. Learn. (ICML), 2016.",
    "ensembles": "B. Lakshminarayanan, A. Pritzel, and C. Blundell, “Simple and scalable predictive uncertainty estimation using deep ensembles,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
    "dropoutdet": "D. Miller, L. Nicholson, F. Dayoub, and N. Sünderhauf, “Dropout sampling for robust object detection in open-set conditions,” in Proc. IEEE Int. Conf. Robot. Autom. (ICRA), 2018.",
    "kendall": "A. Kendall and Y. Gal, “What uncertainties do we need in Bayesian deep learning for computer vision?,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
    "msp": "D. Hendrycks and K. Gimpel, “A baseline for detecting misclassified and out-of-distribution examples in neural networks,” in Proc. Int. Conf. Learn. Represent. (ICLR), 2017.",
    "guo": "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural networks,” in Proc. Int. Conf. Mach. Learn. (ICML), 2017.",
    "kuppers": "F. Küppers, J. Kronenberger, A. Shantia, and A. Haselhoff, “Multivariate confidence calibration for object detection,” in Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. Workshops (CVPRW), 2020.",
    "platt": "J. Platt, “Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods,” in Advances in Large Margin Classifiers. Cambridge, MA, USA: MIT Press, 1999.",
    "metadetect": "M. Schubert, K. Kahl, and M. Rottmann, “MetaDetect: Uncertainty quantification and prediction quality estimates for object detection,” in Proc. Int. Joint Conf. Neural Netw. (IJCNN), 2021.",
    "sort": "A. Bewley, Z. Ge, L. Ott, F. Ramos, and B. Upcroft, “Simple online and realtime tracking,” in Proc. IEEE Int. Conf. Image Process. (ICIP), 2016.",
    "bytetrack": "Y. Zhang et al., “ByteTrack: Multi-object tracking by associating every detection box,” in Proc. Eur. Conf. Comput. Vis. (ECCV), 2022.",
    "laplacian": "J. L. Pech-Pacheco, G. Cristóbal, J. Chamorro-Martínez, and J. Fernández-Valdivia, “Diatom autofocusing in brightfield microscopy: A comparative study,” in Proc. Int. Conf. Pattern Recognit. (ICPR), 2000.",
    "immerkaer": "J. Immerkær, “Fast noise variance estimation,” Comput. Vis. Image Underst., vol. 64, no. 2, pp. 300–302, 1996.",
    "virat": "S. Oh et al., “A large-scale benchmark dataset for event recognition in surveillance video,” in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), 2011.",
    "aau": "C. H. Bahnsen and T. B. Moeslund, “Rain removal in traffic surveillance: Does it matter?,” IEEE Trans. Intell. Transp. Syst., 2019, doi: 10.1109/TITS.2018.2872502.",
    "mot16": "A. Milan, L. Leal-Taixé, I. Reid, S. Roth, and K. Schindler, “MOT16: A benchmark for multi-object tracking,” arXiv:1603.00831, 2016.",
    "dawn": "M. A. Kenk and M. Hassaballah, “DAWN: Vehicle detection in adverse weather nature dataset,” arXiv:2008.05402, 2020.",
    "acdc": "C. Sakaridis, D. Dai, and L. Van Gool, “ACDC: The adverse conditions dataset with correspondences for semantic driving scene understanding,” in Proc. IEEE/CVF Int. Conf. Comput. Vis. (ICCV), 2021.",
    "sill": "J. Sill, “Monotonic networks,” in Proc. Adv. Neural Inf. Process. Syst. (NIPS), 1998.",
    "lattice": "S. You, D. Ding, K. Canini, J. Pfeifer, and M. Gupta, “Deep lattice networks and partial monotonic functions,” in Proc. Adv. Neural Inf. Process. Syst. (NeurIPS), 2017.",
    "lbfgsb": "R. H. Byrd, P. Lu, J. Nocedal, and C. Zhu, “A limited memory algorithm for bound constrained optimization,” SIAM J. Sci. Comput., vol. 16, no. 5, pp. 1190–1208, 1995.",
    "friedman": "J. H. Friedman, “Greedy function approximation: A gradient boosting machine,” Ann. Statist., vol. 29, no. 5, pp. 1189–1232, 2001.",
    "bootstrap": "B. Efron and R. J. Tibshirani, An Introduction to the Bootstrap. New York, NY, USA: Chapman & Hall, 1993.",
    "ece": "M. P. Naeini, G. F. Cooper, and M. Hauskrecht, “Obtaining well calibrated probabilities using Bayesian binning,” in Proc. AAAI Conf. Artif. Intell., 2015.",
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
    _runs(p, "—Small object detectors running on CCTV cameras raise many false alarms in rain, snow, low light and "
             "heavy compression. Post-hoc filters that score each detection without retraining the detector are a cheap "
             "remedy, but they are usually evaluated on synthetic corruptions and on the scenes they were trained on. We "
             "study how such filters transfer, using two human-labelled real datasets (AAU RainSnow and MOT17) and two "
             "detectors (YOLO11n and YOLOv8n). We propose UAEV, a logistic trust gate over camera-relative image quality, "
             "tracking statistics and box cues whose degradation cues are sign-constrained, so that poorer image quality can "
             "never raise trust. On synthetically degraded surveillance video the gate removes 37.5% of false alarms at "
             "unchanged recall, yet a gate trained this way is worse than the detector's own confidence on real rain and "
             "snow. Trained on real footage, UAEV removes 25–45% of false alarms at equal true positives on unseen "
             "intersections. A MetaDetect-style meta-classifier is stronger within a dataset but degrades by 85–199% "
             "across datasets, whereas UAEV is the only method that improves in all four cross-dataset directions "
             "(−7% to −22%). An error analysis shows that most real false alarms lie on real objects, which bounds what "
             "any trust filter can achieve. The filter adds about 7 ms of CPU time per frame.", size=9, bold=True)
    q = doc.add_paragraph()
    q.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    q.paragraph_format.space_before = Pt(6)
    r = q.add_run("Index Terms")
    r.bold, r.italic, r.font.size = True, True, Pt(9)
    _runs(q, "—object detection, false alarms, adverse weather, video surveillance, uncertainty estimation, edge computing",
          size=9, bold=True)


def introduction():
    section("Introduction")
    para("CCTV analytics increasingly runs on or next to the camera. A small detector, very often from the YOLO family "
         "[[yolo,yolov8,yolo11]], flags people and vehicles as they appear, which keeps latency and bandwidth low. The "
         "price is that these models are tiny and are trained mostly on clear daytime images, while an outdoor camera "
         "spends much of its life looking through rain, snow, night-time sensor noise and aggressive video compression. "
         "Under these conditions the detector reports objects that are not there, or the wrong object (Fig. 1). Every such "
         "error can become an alert, and operators who see many wrong alerts start to ignore them.", indent=False)
    figure(FIG / "fig1_1_demo_rain.jpg", "Stock YOLO11n (left) under synthetic rain labels parked cars as “boat”. The "
                                         "proposed gate (right) keeps the real detections (green), holds back the "
                                         "false ones (red) and records a reason for each.")
    para("Two common fixes are expensive. Retraining or fine-tuning the detector for each site needs labelled footage "
         "from every installation and a new deployment each season, and raising the confidence threshold removes real "
         "detections together with false ones. A third option is a *post-hoc filter*: a small model that looks at each "
         "detection, together with cheap evidence about the image and its history, and decides whether it should raise "
         "an alert. Such filters leave the detector untouched and can run on the CPU next to it "
         "[[metadetect,kuppers]].")
    para("How well do these filters work where they are needed, on real bad weather and on cameras they have never "
         "seen? Robustness is usually measured with synthetic corruptions [[imagenetc,cococ]], and learned filters are "
         "usually trained and tested on the same dataset. We find that both practices overstate the benefit. Our "
         "contributions are:")
    bullets([
        "**A transfer-focused protocol** for false-alarm filters on human-labelled bad-weather footage, with "
        "leave-one-site-out and cross-dataset splits, thresholds fixed on training data at the detector's own recall, "
        "per-fold threshold-free comparisons and bootstrap confidence intervals.",
        "**UAEV**, a physics-constrained logistic gate over camera-relative image quality, tracking statistics and box "
        "cues. It costs one dot product per box and explains every suppression.",
        "**Negative results that matter in practice:** synthetic-corruption training does not transfer to real weather; "
        "a strong meta-classifier learns scene layout and collapses across datasets; learned thresholds do not transfer; "
        "and a rule that suppresses detections in degraded images gives no gain at all.",
        "**An error anatomy of real false alarms,** showing that most of them sit on real objects and therefore cannot "
        "be fixed by any keep-or-drop filter.",
    ])


def related():
    section("Related Work")
    sub("Detector robustness and adverse-weather data")
    para("ImageNet-C [[imagenetc]] and its detection counterpart [[cococ]] apply synthetic corruptions at several "
         "severities and report large drops for standard detectors. Real adverse-weather datasets include DAWN "
         "[[dawn]], ACDC [[acdc]] and AAU RainSnow [[aau]], the last recorded by fixed traffic cameras. Bahnsen and "
         "Moeslund [[aau]] found that rain removal does not reliably help detection, which matches our observation that "
         "synthetic rain does not stand in for real rain.", indent=False)
    sub("Uncertainty and calibration")
    para("Monte-Carlo dropout [[mcdropout]] and deep ensembles [[ensembles]] estimate predictive uncertainty and have "
         "been applied to detection [[dropoutdet]]; Kendall and Gal [[kendall]] separate data and model uncertainty. "
         "These methods need several forward passes, which is costly on a camera. The maximum softmax score is a strong "
         "single-pass baseline [[msp]]. Temperature scaling [[guo]], Platt scaling [[platt]] and multivariate detection "
         "calibration [[kuppers]] make scores better calibrated but, being monotone per class, leave the ranking of "
         "detections largely unchanged.", indent=False)
    sub("Meta-classification of detections")
    para("MetaDetect [[metadetect]] trains a gradient-boosted classifier [[friedman]] on per-box statistics, including "
         "the candidates removed by non-maximum suppression, to predict whether a box is a true positive. It is the "
         "closest prior work and our strongest baseline. We show that it learns where and how large objects are in a "
         "particular dataset, which makes it fragile under dataset shift.", indent=False)
    sub("Temporal confirmation, quality cues and constraints")
    para("Tracking-by-detection methods such as SORT [[sort]] and ByteTrack [[bytetrack]] link boxes across frames; "
         "requiring k hits before an alert is the classic alarm-system rule. Cheap no-reference quality cues include the "
         "variance of the Laplacian for sharpness [[laplacian]] and Immerkær's noise estimator [[immerkaer]]. Monotonicity "
         "and sign constraints are an established way to inject domain knowledge into learned models [[sill,lattice]]; "
         "we use the simplest form, sign bounds on logistic weights.", indent=False)


def method():
    section("Method")
    sub("Problem setup")
    para("Frame I_t produces detections d_i = (b_i, c_i, s_i) with box b_i, class c_i and confidence s_i. For each "
         "detection we compute an evidence vector x_i, standardise it with training statistics and clip it, and score it "
         "with a logistic gate:", indent=False)
    equation("z_i = clip((x_i − μ) / σ, −3, 3),   t_i = sigmoid(wᵀz_i + b)")
    para("A detection raises an alert when t_i ≥ τ. The goal is to minimise false alarms while keeping at least the "
         "true positives of the stock detector at its default threshold, s ≥ 0.25. Clipping bounds the influence of any "
         "single cue when a new camera produces values outside the training range. Fig. 2 shows the data flow.")
    figure(FIG / "fig5_2_dataflow.png", "Per-frame data flow. The detector runs with a low confidence floor; four groups "
                                        "of evidence are computed per box and combined by the trust gate.")
    sub("Evidence")
    para("**Within-frame relative quality.** For the box crop (resized to 64×64) and for the whole frame we compute "
         "sharpness as the variance of the Laplacian [[laplacian]], noise with Immerkær's operator [[immerkaer]], "
         "brightness, contrast and an 8×8 blockiness ratio for compression artefacts. The crop is expressed relative to "
         "its frame, so a box that is much blurrier or noisier than the rest of the image is penalised regardless of the "
         "camera.", indent=False)
    para("**Camera-relative quality.** Absolute quality values differ strongly between cameras. We therefore subtract a "
         "rolling median per camera,")
    equation("q_cam(t) = q(t) − median( q(t−299), …, q(t) )")
    para("which covers about 30 s at 10 frames per second and removes camera-specific offsets in resolution, noise and "
         "compression.", indent=False)
    para("**Temporal evidence.** A greedy IoU tracker links same-class boxes (IoU ≥ 0.3, at most two missed frames). Each "
         "box receives the age of its track (capped at 8), its hit rate and the mean and standard deviation of its "
         "confidence over the last 8 frames. A persistence score counts how many of the previous four frames contain an "
         "overlapping box of the same class.")
    para("**Box cues.** The detector confidence, the relative area and aspect ratio of the box, and its overlap with "
         "neighbouring boxes. In total the gate uses 30 features.")
    sub("Physics-constrained gate")
    para("We fit an L2-regularised logistic regression with sign bounds,", indent=False)
    equation("min_{w,b}  Σ_i log(1 + e^{−ỹ_i(wᵀz_i + b)}) + ‖w‖² / (2C)")
    equation("s.t.  w_k ≥ 0 for k ∈ K⁺,   w_k ≤ 0 for k ∈ K⁻")
    para("where ỹ_i = ±1 marks true and false detections. K⁺ holds cues that physically indicate a trustworthy "
         "detection (sharpness, contrast, brightness, track age, hit rate, mean confidence, persistence, confidence), "
         "and K⁻ holds degradation cues (noise, blockiness, darkness, saturation, confidence fluctuation, camera-relative "
         "noise and blockiness). Box-geometry cues are left free. The problem is solved with L-BFGS-B [[lbfgsb]]. We "
         "introduced the constraints after an unconstrained gate learned from its training mix that noisy frames tend to "
         "contain trustworthy detections, a shortcut that doubled false alarms on an unseen noise condition "
         "(Section V-B).", indent=False)
    sub("Operating point and explanations")
    para("Since no labels exist after deployment, τ is the (1 − r)-quantile of the training trust scores of true "
         "positives, where r is the share of true positives that stock YOLO keeps at s ≥ 0.25 on the same training data. "
         "When a detection is held back, the cue with the most negative contribution w_k z_k is reported as the reason, "
         "for example “noisier than this camera's usual frame” or “track appeared this frame”. Scoring costs one dot "
         "product per box.", indent=False)


def setup():
    section("Experimental Setup")
    sub("Data")
    para("**Synthetic study.** Three VIRAT Ground videos [[virat]] (540 frames each) are degraded with seven "
         "corruptions (low light, sensor noise, motion blur, defocus, JPEG, rain and fog) at severities 1, 3 and 5. "
         "Labels are pseudo-labels from YOLO11x at 1280 px on the clean frame: confidence ≥ 0.40 counts as an object and "
         "0.15–0.40 is ignored. This yields 224,345 candidate detections.", indent=False)
    para("**AAU RainSnow** [[aau]] contains 22 clips from seven traffic intersections in rain and snow, by day and at "
         "night, with 2,198 labelled frames and 11,794 road users. Only part of each image is annotated, so we score "
         "detections only inside each clip's annotated region, and we remove 1,503 placeholder boxes with invalid "
         "coordinates. We report strict labels (six road-user classes) and merged labels in which car, truck and bus "
         "form one vehicle class.")
    para("**MOT17** [[mot16]] (MOT17Det training set) contributes seven street sequences, including night scenes and "
         "moving cameras: 2,018 frames sampled at about 10 fps with 30,921 labelled pedestrians. As in the official "
         "evaluation, static people, distractors and reflections are ignored.")
    sub("Detectors and matching")
    para("We use COCO-trained YOLO11n [[yolo11]] and YOLOv8n [[yolov8]] at 640 px without modification, keeping "
         "candidates with confidence ≥ 0.10. A detection is a true positive at IoU ≥ 0.5 with an unmatched object of "
         "the same class. False positives are typed as *wrong class* (IoU ≥ 0.5 with an object of another class), *poor "
         "box* (0.1 ≤ IoU < 0.5), *background* (IoU < 0.1) or *duplicate*.", indent=False)
    sub("Baselines")
    para("(i) A confidence threshold tuned with the same recall rule as the gate; (ii) per-class Platt calibration "
         "[[platt]]; (iii) k-hit track confirmation; (iv) a MetaDetect-style [[metadetect]] gradient-boosted classifier "
         "over position, size, confidence and neighbour statistics. Our re-implementation sees post-NMS boxes only, "
         "whereas the original also uses suppressed candidates. Ablations remove box cues, keep only tracker or only "
         "image evidence, drop the sign constraints, add a class prior, or replace the logistic gate by boosted trees.",
         indent=False)
    sub("Protocols and metrics")
    para("The synthetic study uses leave-one-video-out. On real data we use leave-one-group-out (AAU: intersection; "
         "MOT17: sequence) and cross-dataset transfer, training on all of one dataset and testing on all of the other. "
         "Every threshold is set on training groups only. We report (a) the change in false alarms against the tuned "
         "confidence threshold at the deployed threshold, with 95% bootstrap confidence intervals [[bootstrap]] over "
         "clips (AAU, 22 units) or 3-s blocks (MOT17, 70 units); (b) false alarms at equal true positives, where the "
         "baseline's true-positive count is matched inside each held-out group and scores from different folds are never "
         "pooled; and (c) the mean AUROC over held-out groups. Calibration is measured with the expected calibration "
         "error (ECE) [[ece]].", indent=False)


def results():
    section("Results")
    sub("Synthetic degradations")
    para("Table I shows the synthetic study at the recall of stock YOLO. The physics-constrained gate reduces false "
         "alarms from 1.92 to 1.20 per frame (−37.5%) on held-out videos, and its trust scores are well calibrated "
         "(ECE = 0.020). The quality-only rule, which lowers trust in proportion to image degradation, gives no "
         "improvement: its fitted strength is zero. Degradation hurts real detections as much as it creates false ones, "
         "so image quality is useful only in combination with other evidence.", indent=False)
    table("Synthetic study (VIRAT, leave-one-video-out, stock-YOLO recall)", [
        ["Method", "Recall", "Prec.", "FP/frame", "ΔFP", "AUROC"],
        ["Stock YOLO11n (s ≥ 0.25)", "45.8%", "80.7%", "1.92", "—", "0.805"],
        ["Quality-only rule", "45.8%", "80.7%", "1.92", "−0.0%", "0.805"],
        ["Unconstrained gate", "45.4%", "87.6%", "1.12", "−41.6%", "0.864"],
        ["Physics-constrained gate", "45.5%", "86.9%", "1.20", "−37.5%", "0.860"],
    ], [1.35, 0.45, 0.42, 0.5, 0.45, 0.45], bold_rows=(4,))
    sub("Unseen corruptions")
    para("To test robustness to conditions missing from training, we hold out each corruption in turn (Table II). The "
         "unconstrained gate's slightly better in-distribution result hides a shortcut: on unseen sensor noise it "
         "*increases* false alarms by 93% while keeping 120% of the true positives, i.e. it trusts noisy frames, and on "
         "fog it keeps only 46% of real detections. With sign constraints the gate keeps 91–105% of true positives on "
         "every unseen corruption except severe low light, where the detector itself finds almost nothing. The price is "
         "about four points of in-distribution gain.", indent=False)
    table("Held-out corruption: ΔFP / true positives kept", [
        ["Held-out corruption", "Unconstrained", "Physics-constrained"],
        ["Defocus blur", "−36.5% / 92%", "−31.0% / 92%"],
        ["Fog", "−92.8% / 46%", "−38.2% / 95%"],
        ["Gaussian noise", "+93.2% / 120%", "+1.3% / 105%"],
        ["JPEG", "+13.7% / 108%", "−15.9% / 98%"],
        ["Low light", "−72.7% / 49%", "−92.2% / 45%"],
        ["Motion blur", "−34.3% / 92%", "−26.1% / 91%"],
        ["Rain", "−48.1% / 94%", "−47.4% / 96%"],
    ], [1.2, 1.05, 1.15])
    sub("From synthetic to real weather")
    para("Applied to AAU RainSnow, the gate trained on synthetic VIRAT data produces 11.7% *more* false alarms than "
         "stock YOLO11n at 5.1% lower recall; at equal recall it is 45% worse than raising YOLO's threshold. Resolution "
         "is not the cause: its AUROC is 0.824 at the native 640 px and 0.825 with frames upscaled to the training "
         "resolution, both below the detector's own confidence (0.854). Table III shows that no synthetic-trained "
         "variant beats confidence; the best, with camera-invariant cues and a class prior, reaches 0.836. Synthetic "
         "corruptions did not teach the gate what real weather looks like.", indent=False)
    table("Synthetic-trained gates on real rain and snow (AAU, YOLO11n)", [
        ["Score", "AUROC", "ΔFP at YOLO recall"],
        ["YOLO confidence", "0.854", "—"],
        ["Deployed gate, 640 px", "0.824", "+38.6%"],
        ["Deployed gate, 1280 px", "0.825", "—"],
        ["Confidence + tracker cues", "0.827", "+42.1%"],
        ["Camera-invariant + class prior", "0.836", "+30.2%"],
    ], [1.85, 0.6, 0.95])
    sub("Real footage, unseen sites")
    para("Table IV lists false alarms at equal true positives for every held-out intersection or sequence. On AAU, UAEV "
         "trained on six intersections and tested on the seventh removes 25–33% of false alarms with strict labels "
         "(34–45% with merged labels). At its deployed threshold the reduction against the tuned confidence threshold "
         "is −31.5% (95% CI [−46.4%, −18.5%]) for YOLO11n and −24.4% ([−52.0%, +0.5%]) for YOLOv8n, at recall within "
         "about 1% of the baseline. Within AAU the MetaDetect-style classifier and the boosted-tree variant of our cues "
         "rank detections best (−36% to −49%). Track confirmation brings almost nothing, because false detections caused "
         "by rain tend to persist in place. The ablations show that both tracker and image evidence contribute.",
         indent=False)
    para("MOT17 is harder. Within it, only MetaDetect and the boosted variant improve on confidence; UAEV is 9–15% "
         "worse. Six training sequences with moving cameras and resolutions from 640 to 1920 px appear too "
         "heterogeneous for a linear gate.")
    table("Leave-one-group-out: ΔFP at equal true positives (strict labels)", [
        ["Method", "AAU 11n", "AAU v8n", "MOT 11n", "MOT v8n"],
        ["Per-class calibration", "−14.9%", "−4.5%", "−0.8%", "−1.1%"],
        ["Track confirmation", "−1.0%", "−1.8%", "+26.2%", "−1.1%"],
        ["MetaDetect-style", "−35.7%", "−49.3%", "+3.0%", "−14.4%"],
        ["UAEV (ours)", "−25.2%", "−33.3%", "+14.8%", "+9.2%"],
        ["  boosted trees", "−36.5%", "−40.7%", "−4.8%", "−15.0%"],
        ["  no box cues", "−20.8%", "−25.9%", "+24.8%", "+19.0%"],
        ["  tracker only", "−13.7%", "−12.1%", "+14.9%", "+6.2%"],
        ["  image only", "−7.1%", "−19.6%", "+22.5%", "+20.6%"],
        ["  no sign constraints", "−21.2%", "−35.6%", "+20.4%", "+9.8%"],
    ], [1.3, 0.53, 0.53, 0.53, 0.53], bold_rows=(4,))
    sub("Cross-dataset transfer")
    para("The picture reverses across datasets (Table V, Fig. 3). Trained on one dataset and tested on the other, the "
         "MetaDetect-style classifier and the boosted trees increase false alarms at equal true positives by 41–199%: "
         "the box positions and sizes they rely on describe the training scenes, not the task. UAEV is the only method "
         "that improves in all four directions (−6.9% to −22.1%). The improvement is significant in one direction; in "
         "the other three the confidence interval reaches zero, so we claim robustness rather than a large gain. "
         "Interestingly, UAEV trained on AAU transfers to MOT17 (−6.9% to −12.9%) better than UAEV trained on MOT17 "
         "itself.", indent=False)
    table("Cross-dataset transfer: ΔFP at equal true positives", [
        ["Train → test", "MetaDetect", "Boosted", "UAEV [95% CI]"],
        ["AAU → MOT (11n)", "+95.0%", "+40.9%", "−12.9% [−21.5, +0.3]"],
        ["AAU → MOT (v8n)", "+85.5%", "+86.5%", "−6.9% [−16.4, +6.5]"],
        ["MOT → AAU (11n)", "+198.5%", "+141.7%", "−11.5% [−26.9, +6.5]"],
        ["MOT → AAU (v8n)", "+135.3%", "+100.6%", "−22.1% [−38.3, −6.7]"],
    ], [1.05, 0.65, 0.6, 1.15])
    para("Thresholds transfer even worse than rankings. With thresholds carried across datasets, per-class calibration "
         "loses up to 94% of recall and UAEV loses 64% of recall from AAU to MOT17. A filter deployed at a new site "
         "therefore needs its operating point recalibrated. A small amount of site data is enough to help: adding the "
         "first 20% of a new intersection's labelled frames to training reduced false alarms by 27.8% "
         "([−44.2%, −16.2%]) on the remaining frames at −0.4% recall.")


def wide_figure():
    new_section(1)
    figure(ROOT / "docs" / "report" / "figures" / "fig8_8_robustness.png",
           "False alarms at equal true positives relative to the tuned confidence threshold, within datasets (left, "
           "leave-one-group-out) and across datasets (right). Lower is better. The meta-classifier wins within AAU but "
           "collapses across datasets; UAEV improves in every cross-dataset direction.", width=6.6)
    new_section(2)


def results2():
    sub("What real false alarms are")
    para("Fig. 4 types the false alarms of stock YOLO11n. On AAU, 45% are a real object given the wrong class (mostly car "
         "versus truck), 21% are poorly localised boxes on real objects, and only 34% are boxes on background. On MOT17, "
         "poorly localised boxes in crowds dominate (63%). A keep-or-drop filter can only fully fix the background group, "
         "and the real-trained gate removes 62% of those on unseen intersections. This bounds what any post-hoc trust "
         "filter can achieve and points to class merging and box refinement as complementary fixes.", indent=False)
    figure(FIG / "fig8_7_error_anatomy.png", "Types of stock-YOLO false alarms on real footage (AAU RainSnow and MOT17, "
                                             "YOLO11n).")
    sub("Latency")
    para("On an Apple M3 laptop, YOLO11n inference takes 23.1 ms per frame on the GPU. The wrapper's quality, camera and "
         "tracker features take 6.8 ms per frame on the CPU, and scoring 30 boxes with the gate takes about 5 µs. We have "
         "not yet measured an embedded board.", indent=False)


def discussion():
    section("Discussion and Limitations")
    para("Three lessons stand out. First, synthetic corruptions are a useful testbed for failure modes but a poor "
         "training signal: the synthetic gate looked strong and failed on real rain. Second, the most accurate "
         "in-dataset filter was the least robust, because it learned scene geometry; a constrained linear gate over "
         "camera-relative evidence gave up some in-dataset accuracy for the best worst-case behaviour. Third, the operating "
         "point is site specific, so deployment should include a short calibration step.", indent=False)
    para("The study has clear limits. It uses two real datasets and two detectors from one family; a transformer "
         "detector such as RT-DETR [[rtdetr]] and a third dataset are needed to confirm detector and dataset "
         "independence. Our MetaDetect baseline sees post-NMS boxes only. Three of the four cross-dataset improvements have "
         "confidence intervals touching zero. The synthetic study relies on pseudo-labels, and latency was measured on a "
         "laptop rather than an edge board.")


def conclusion():
    section("Conclusion")
    para("We studied post-hoc false-alarm filters for edge detectors under real bad weather and dataset shift. A "
         "physics-constrained logistic gate over camera-relative image evidence, tracking statistics and box cues removes "
         "a quarter to a third of false alarms on unseen intersections at equal recall, costs a few milliseconds per frame "
         "and is the only method we tested that never got worse on a new dataset. Equally important are the negative "
         "results: synthetic corruptions do not transfer to real weather, strong meta-classifiers overfit scene layout, "
         "thresholds must be recalibrated per site, and most real false alarms are mislabelled or mislocalised real "
         "objects. Future work will add a third dataset, a non-YOLO detector, few-shot per-site calibration and "
         "measurements on embedded hardware.", indent=False)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run("ACKNOWLEDGMENT")
    r.font.size, r.font.name, r.font.small_caps = Pt(10), FONT, True
    para("We thank the Department of Computer Science and Engineering (AI&ML), PES University, for its support, and the "
         "creators of the VIRAT, AAU RainSnow and MOT17 datasets for making them available.", indent=False)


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
    wide_figure()
    results2()
    discussion()
    conclusion()
    references()
    doc.core_properties.title = TITLE
    doc.core_properties.author = ", ".join(AUTHORS)
    doc.save(out)
    print("saved", out, "|", len(ORDER), "references,", _fig[0], "figures,", _tab[0], "tables")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "docs" / "paper" / "VIGIL_IEEE_draft.docx"))
