"""Generates the report's diagrams and data figures into docs/report/figures/.

All data figures read the experiment outputs in docs/uaev_results; nothing is typed in by hand
except the AAU error-type counts, which are taken from docs/uaev_results/real/study.json.
"""

import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "report" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "docs" / "uaev_results"

ORANGE, RUST, BLUE, GREEN, GREY, INK = "#E48312", "#BD582C", "#1F4E9C", "#1E7B4F", "#5B636E", "#1F242B"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})


def _box(ax, x, y, w, h, title, sub="", color=BLUE, fill="#FFFFFF", fs=10.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                linewidth=1.6, edgecolor=color, facecolor=fill))
    ax.text(x + w / 2, y + h * (0.64 if sub else 0.5), title, ha="center", va="center", fontsize=fs,
            fontweight="bold", color=color)
    if sub:
        ax.text(x + w / 2, y + h * 0.3, sub, ha="center", va="center", fontsize=8.5, color=GREY)


def _arrow(ax, x1, y1, x2, y2, color=GREY, text=None, style="-|>", rad=0.0):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=13, color=color, lw=1.4,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.08, text, ha="center", va="bottom", fontsize=8, color=GREY)


def _canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    return fig, ax


def hld():
    fig, ax = _canvas(10, 4.6)
    ax.text(0.2, 4.35, "Edge device / server", fontsize=9, color=GREY, style="italic")
    steps = [("CCTV camera", "RTSP / video file", ORANGE), ("Frame sampler", "~10 fps, resize", ORANGE),
             ("YOLO detector", "YOLO11n / YOLOv8n\n(unchanged)", RUST), ("Evidence extractor", "quality, baseline,\ntracker, box cues", BLUE),
             ("Trust gate", "physics-constrained\nlogistic model", BLUE)]
    for i, (t, s, c) in enumerate(steps):
        _box(ax, 0.2 + i * 1.95, 2.55, 1.7, 1.25, t.replace("Evidence extractor", "Evidence\nextractor"), s, c, fs=9.5)
        if i < len(steps) - 1:
            _arrow(ax, 0.2 + i * 1.95 + 1.72, 3.18, 0.2 + (i + 1) * 1.95 - 0.02, 3.18)
    _box(ax, 7.95, 0.45, 1.85, 1.2, "Alert manager", "alert + reason /\nsuppressed log", GREEN)
    _arrow(ax, 8.85, 2.53, 8.85, 1.67)
    _box(ax, 4.05, 0.45, 2.6, 1.2, "FastAPI service", "SSE stream · uploads ·\nresults API", BLUE, "#E8EFFA")
    _box(ax, 0.2, 0.45, 2.6, 1.2, "React dashboard", "live side-by-side ·\nresults · method", ORANGE, "#FDF1E4")
    _arrow(ax, 7.93, 1.05, 6.67, 1.05)
    _arrow(ax, 4.03, 1.05, 2.82, 1.05, text="HTTP / SSE")
    _box(ax, 3.7, 3.95, 3.3, 0.5, "Gate weights (JSON, ~2 KB)", "", GREY, "#F4F5F7", fs=9.5)
    _arrow(ax, 7.02, 4.2, 8.85, 3.82)
    fig.savefig(OUT / "fig5_1_hld.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def dataflow():
    fig, ax = _canvas(10, 5.4)
    _box(ax, 0.2, 4.2, 2.0, 0.9, "Frame I_t", "BGR, 640–1280 px", ORANGE)
    _box(ax, 2.8, 4.2, 2.2, 0.9, "YOLO(I_t)", "boxes, class, conf ≥ 0.10", RUST)
    _arrow(ax, 2.22, 4.65, 2.78, 4.65)
    cols = [("Frame quality", "sharpness, noise,\nbrightness, contrast,\nblockiness", 0.2),
            ("Camera baseline", "frame quality minus\n30 s rolling median", 2.6),
            ("IoU tracker", "age, hit rate,\nconfidence μ / σ", 5.0),
            ("Per-box evidence", "crop vs frame quality,\nbox geometry, overlap", 7.4)]
    for t, s, x in cols:
        _box(ax, x, 2.35, 2.2, 1.25, t, s, BLUE)
    for x in (1.3, 3.7, 6.1, 8.5):
        _arrow(ax, 3.9, 4.18, x, 3.62)
    _box(ax, 3.4, 0.9, 3.2, 0.95, "Feature vector x (30 cues)", "standardise, clip to ±3σ", BLUE, "#E8EFFA")
    for x in (1.3, 3.7, 6.1, 8.5):
        _arrow(ax, x, 2.33, 5.0, 1.87)
    _box(ax, 7.3, 0.9, 2.5, 0.95, "trust = σ(w·z + b)", "≥ τ → ALERT, else\nSUPPRESS + reason", GREEN)
    _arrow(ax, 6.62, 1.37, 7.28, 1.37)
    ax.text(0.2, 0.35, "State kept per camera stream: tracker tracks, persistence history (4 frames), quality baseline "
                       "(300 frames).", fontsize=8.5, color=GREY)
    fig.savefig(OUT / "fig5_2_dataflow.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def classes():
    fig, ax = _canvas(10, 6.4)
    ax.set_ylim(-0.6, 6.5)

    def cls(x, y, w, h, name, attrs, meths, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", lw=1.4, edgecolor=color, facecolor="white"))
        ax.add_patch(FancyBboxPatch((x, y + h - 0.38), w, 0.38, boxstyle="square,pad=0", lw=1.4, edgecolor=color,
                                    facecolor=color))
        ax.text(x + w / 2, y + h - 0.19, name, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        ty = y + h - 0.55
        for a in attrs:
            ax.text(x + 0.08, ty, a, fontsize=7.8, color=INK, va="center", family="DejaVu Sans Mono")
            ty -= 0.22
        ax.plot([x, x + w], [ty + 0.08, ty + 0.08], color=color, lw=0.8)
        ty -= 0.12
        for m in meths:
            ax.text(x + 0.08, ty, m, fontsize=7.8, color=INK, va="center", family="DejaVu Sans Mono")
            ty -= 0.22

    cls(0.1, 3.0, 3.0, 2.4, "UncertaintyAwareDetector", ["gate: LearnedGate", "detector: YoloDetector", "state: StreamState"],
        ["process(frame) -> FrameResult", "reset()"], BLUE)
    cls(3.5, 3.6, 2.9, 1.8, "YoloDetector", ["model, imgsz, conf, device"], ["__call__(frame) -> [Detection]"], RUST)
    cls(6.8, 3.0, 3.1, 2.4, "LearnedGate", ["features, mean, std", "coef, intercept", "threshold, z_clip, physics"],
        ["fit(df, labels, retain)", "score_matrix(X)", "explain(x) -> reasons", "save() / load()"], BLUE)
    cls(0.1, 0.2, 3.0, 2.4, "StreamState", ["persist: PersistenceTracker", "tracks: TrackFeaturizer", "cam: CameraBaseline"],
        ["step(img, dets) -> features"], ORANGE)
    cls(3.5, 0.2, 2.9, 2.4, "TrackFeaturizer", ["tracks: [_Track]", "iou_thr, max_misses"], ["step(boxes, cls, conf)", "reset()"],
        ORANGE)
    cls(6.8, 0.2, 3.1, 2.4, "quality / features", ["FrameQuality dataclass"], ["frame_quality(img)", "crop_quality(img, box)",
                                                                              "detection_features(...)"], ORANGE)
    _arrow(ax, 3.12, 4.5, 3.48, 4.5)
    _arrow(ax, 1.6, 5.42, 8.35, 5.42, rad=-0.12)   # detector -> gate, arcs above YoloDetector
    _arrow(ax, 1.6, 2.98, 1.6, 2.62)
    _arrow(ax, 3.12, 1.4, 3.48, 1.4)
    _arrow(ax, 1.6, 0.18, 8.35, 0.18, rad=0.12)    # state -> quality/features, arcs below TrackFeaturizer
    fig.savefig(OUT / "fig5_3_classes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def deployment():
    fig, ax = _canvas(10, 3.4)
    _box(ax, 0.2, 1.0, 2.4, 1.4, "Browser", "React + Tailwind +\nRecharts (ui/dist)", ORANGE, "#FDF1E4")
    _box(ax, 3.4, 1.0, 3.0, 1.4, "uaev.api (FastAPI)", "/api/stream (SSE), /api/videos,\n/api/results/*, /api/gates", BLUE, "#E8EFFA")
    _box(ax, 7.2, 1.85, 2.6, 1.0, "Wrapper per stream", "StreamState + gate", BLUE)
    _box(ax, 7.2, 0.4, 2.6, 1.0, "Shared YOLO model", "one model, thread lock", RUST)
    _arrow(ax, 2.62, 1.85, 3.38, 1.85, text="GET /api/stream")
    _arrow(ax, 3.38, 1.45, 2.62, 1.45, text="JSON frames (SSE)")
    _arrow(ax, 6.42, 2.0, 7.18, 2.3)
    _arrow(ax, 6.42, 1.4, 7.18, 0.95)
    ax.text(3.4, 0.55, "data/ (videos, uploads) · uaev/assets (gates) · results/ (metrics, figures)", fontsize=8.5, color=GREY)
    fig.savefig(OUT / "fig5_4_deployment.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def corruption_grid():
    from uaev.degrade import apply_corruption

    cap = cv2.VideoCapture(str(ROOT / "data" / "VIRAT_S_050202_01_000150_000280.mp4"))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 300)
    ok, frame = cap.read()
    frame = cv2.resize(frame, (640, 360))
    names = ["clean", "low_light", "gaussian_noise", "motion_blur", "defocus_blur", "jpeg", "rain", "fog"]
    fig, axes = plt.subplots(2, 4, figsize=(10, 3.2))
    for ax, n in zip(axes.ravel(), names):
        img = apply_corruption(frame, n, 3, seed=7)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(n.replace("_", " ") + ("" if n == "clean" else " (severity 3)"), fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "fig6_1_corruptions.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def protocol():
    fig, ax = _canvas(10, 3.6)
    cols = [("Leave-one-video-out", "Synthetic study (VIRAT)\ntrain 2 videos → test 3rd", ORANGE),
            ("Leave-one-site-out", "AAU: 6 intersections → 7th\nMOT17: 6 sequences → 7th", BLUE),
            ("Cross-dataset", "train all AAU → test MOT17\nand the reverse", GREEN)]
    for i, (t, s, c) in enumerate(cols):
        _box(ax, 0.2 + i * 3.3, 1.75, 3.0, 1.4, t, s, c)
    rules = ["Threshold fixed on training data only (out-of-fold scores), at stock-YOLO recall",
             "Changes reported vs a tuned confidence threshold; 95% bootstrap CIs over clips / 3 s blocks",
             "Threshold-free comparison inside each held-out group (scores from different folds never pooled)"]
    for k, r in enumerate(rules):
        ax.text(0.25, 1.25 - k * 0.38, "•  " + r, fontsize=9, color=INK)
    fig.savefig(OUT / "fig6_2_protocol.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def error_anatomy():
    study = json.loads((RES / "real" / "study.json").read_text())["E1"]["by_type"]
    paper = json.loads((RES / "paper" / "paper_study.json").read_text())
    mot = paper["runs"]["mot17_yolo11n"]["error_anatomy"]
    order = ["wrong_class", "background", "poor_box", "duplicate"]
    labels = ["Wrong class on\nreal object", "Box on nothing\n(hallucination)", "Badly placed box\non real object", "Duplicate"]
    aau_tot = sum(study[t]["count"] for t in study)
    mot_tot = sum(mot.values())
    aau = [100 * study.get(t, {"count": 0})["count"] / aau_tot for t in order]
    mo = [100 * mot.get(t, 0) / mot_tot for t in order]
    fig, ax = plt.subplots(figsize=(8.5, 3.4))
    import numpy as np

    x = np.arange(len(order))
    b1 = ax.bar(x - 0.2, aau, 0.4, color=RUST, label=f"AAU RainSnow, YOLO11n ({aau_tot} false alarms)")
    b2 = ax.bar(x + 0.2, mo, 0.4, color=BLUE, label=f"MOT17, YOLO11n ({mot_tot} false alarms)")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1, f"{r.get_height():.0f}%", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("share of stock-YOLO false alarms (%)")
    ax.set_ylim(0, 75)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8.5, frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "fig8_7_error_anatomy.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def copy_existing():
    pairs = {
        RES / "fp_recall_by_severity.png": "fig8_1_fp_recall_by_severity.png",
        RES / "precision_recall.png": "fig8_2_precision_recall.png",
        RES / "gate_coefficients.png": "fig8_3_gate_coefficients.png",
        RES / "paper" / "fig_robustness.png": "fig8_8_robustness.png",
        ROOT / "docs" / "review3" / "assets" / "demo_rain.jpg": "fig1_1_demo_rain.jpg",
        ROOT / "docs" / "review3" / "assets" / "demo_aau.jpg": "fig8_9_demo_aau.jpg",
        ROOT / "docs" / "review3" / "assets" / "ui_live.jpg": "fig7_1_ui_live.jpg",
        ROOT / "docs" / "review3" / "assets" / "ui_panels.jpg": "fig7_2_ui_panels.jpg",
    }
    for src, dst in pairs.items():
        shutil.copy(src, OUT / dst)


if __name__ == "__main__":
    hld()
    dataflow()
    classes()
    deployment()
    corruption_grid()
    protocol()
    error_anatomy()
    copy_existing()
    print("\n".join(sorted(p.name for p in OUT.glob("fig*"))))
