"""Figures for the VIGIL report (edge-VLM hallucination detector). Reads the benchmark outputs.

    python docs/report/gen_figures_lvlm.py
"""
import json
import shutil
import sys
import textwrap
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "report" / "figures" / "lvlm"
OUT.mkdir(parents=True, exist_ok=True)
RES = ROOT / "docs" / "uaev_results" / "lvlm"
R = json.loads((RES / "lvlm_results.json").read_text())
EDGE = json.loads((RES / "edge_profiles.json").read_text())
M = {"smolvlm-256m": ("SmolVLM-256M", "#257de0"), "smolvlm-500m": ("SmolVLM-500M", "#f47230")}
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
COND = [("clean", "Clean"), ("rain-1", "Rain 1"), ("rain-3", "Rain 3"), ("rain-5", "Rain 5"), ("fog-3", "Fog 3"),
        ("low_light-3", "Low light 3"), ("gaussian_noise-3", "Noise 3")]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def grouped(ax, labels, series, fmt="{:.0f}", ylim=None, ylabel=""):
    w = 0.38
    for i, (lab, col, vals) in enumerate(series):
        xs = [j + (i - (len(series) - 1) / 2) * (w + 0.03) for j in range(len(labels))]
        ax.bar(xs, vals, w, color=col, label=lab, edgecolor="white", linewidth=1.2)
        for x, v in zip(xs, vals):
            ax.text(x, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(range(len(labels)), labels)
    if ylim:
        ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel)
    style(ax)


# ---- conditions: one masked AAU frame under every benchmark condition
def conditions_panel():
    from uaev.degrade import apply_corruption
    from uaev.lvlm.bench import _seed, aau_frames

    fr = [f for f in aau_frames(1) if f.clip == "Hadsundvej-2"][0]
    fig, axes = plt.subplots(2, 4, figsize=(10, 4.3), dpi=200)
    for ax, (cond, lab) in zip(axes.flat, COND + [("", "")]):
        ax.axis("off")
        if not cond:
            continue
        name, sev = (cond.rsplit("-", 1)[0], int(cond.rsplit("-", 1)[1])) if "-" in cond else ("clean", 0)
        img = apply_corruption(fr.image, name, sev, seed=_seed(fr.clip, fr.key, cond)) if sev else fr.image.copy()
        img[fr.image.sum(axis=2) == 0] = 0
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(lab, fontsize=10, color=INK)
    axes.flat[-1].text(0.5, 0.5, "Black = outside the\nlabelled region\n(masked out)", ha="center", va="center",
                       fontsize=9, color=MUTED, transform=axes.flat[-1].transAxes)
    fig.tight_layout()
    fig.savefig(OUT / "conditions.jpg", dpi=200)
    plt.close(fig)


# ---- real hallucinations: frame + caption + truth
def examples_panel():
    from uaev.degrade import apply_corruption
    from uaev.lvlm.bench import _seed, aau_frames
    from uaev.lvlm.claims import extract_claims

    want = [("smolvlm-256m", "Hasserisvej-1", "cam1-00134", "fog-3"),
            ("smolvlm-256m", "Hasserisvej-2", "cam1-00007", "clean"),
            ("smolvlm-500m", None, None, None)]
    recs = {m: [json.loads(l) for l in open(ROOT / "results" / "lvlm" / f"{m}.jsonl")] for m in M}
    frames = {(f.clip, f.key): f for f in aau_frames(5)}
    picks = []
    for m, clip, key, cond in want:
        if clip:
            r = next(r for r in recs[m] if r["clip"] == clip and r["key"] == key and r["cond"] == cond)
        else:  # first 500M low-light caption with a hallucinated object
            ex = [e for e in R[m]["caption_examples"] if e["cond"] in ("low_light-3", "fog-3")] or R[m]["caption_examples"]
            e = ex[0]
            r = next(r for r in recs[m] if r["clip"] == e["clip"] and r["key"] == e["key"] and r["cond"] == e["cond"])
        picks.append((m, r))
    fig, axes = plt.subplots(1, 3, figsize=(11, 4.1), dpi=200)
    for ax, (m, r) in zip(axes, picks):
        fr = frames[(r["clip"], r["key"])]
        cond = r["cond"]
        name, sev = (cond.rsplit("-", 1)[0], int(cond.rsplit("-", 1)[1])) if "-" in cond else ("clean", 0)
        img = apply_corruption(fr.image, name, sev, seed=_seed(fr.clip, fr.key, cond)) if sev else fr.image.copy()
        img[fr.image.sum(axis=2) == 0] = 0
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(MUTED)
        bad = [c.obj for c in extract_claims(r["caption"]) if not c.negated and c.obj not in r["present"]
               and c.obj in ("person", "bicycle", "car", "motorcycle", "bus", "truck", "boat", "train", "airplane", "horse")]
        cap = "\n".join(textwrap.wrap("“" + r["caption"] + "”", 46))
        ax.set_title(f"{M[m][0]} · {r['clip']} · {dict(COND).get(cond, cond)}", fontsize=8.5, color=INK)
        ax.text(0.0, -0.04, cap, transform=ax.transAxes, va="top", fontsize=8.2, color=INK)
        ax.text(0.0, -0.04 - 0.065 * (cap.count("\n") + 1) - 0.02,
                f"Invented: {', '.join(sorted(set(bad)))}   ·   Labelled: {', '.join(r['present']) or 'none'}",
                transform=ax.transAxes, va="top", fontsize=8.2, color="#b91c1c", fontweight="bold")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.93, bottom=0.2, wspace=0.08)
    fig.savefig(OUT / "examples.jpg", dpi=200)
    plt.close(fig)


# ---- asynchronous timeline
def timeline():
    fig, ax = plt.subplots(figsize=(8.6, 2.9), dpi=220)
    n = 30
    for i in range(n):
        ax.add_patch(plt.Rectangle((i, 2.1), 0.8, 0.6, fc="#dbeafe", ec="#257de0", lw=0.8))
    ax.text(-0.4, 2.4, "YOLO11n +\nwindow", ha="right", va="center", fontsize=8.5, color=INK)
    jobs = [(0, 11), (12, 23), (24, 35)]
    for k, (a, b) in enumerate(jobs):
        bb = min(b, n)
        ax.add_patch(plt.Rectangle((a, 1.1), bb - a - 0.2, 0.6, fc="#ffedd5", ec="#f47230", lw=0.8))
        ax.text(a + 0.3, 1.4, (f"job {k + 1}: caption + 10 probes (frame {a})" if b <= n else f"job {k + 1} (frame {a}) …"), fontsize=7.2, va="center",
                color=INK, clip_on=True)
        if b <= n:
            ax.add_patch(plt.Rectangle((b - 0.1, 0.1), 0.9, 0.6, fc="#dcfce7", ec="#16a34a", lw=0.8))
            ax.annotate("", (b + 0.35, 0.75), (b - 0.2, 1.1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.text(-0.4, 1.4, "VLM worker\n(async)", ha="right", va="center", fontsize=8.5, color=INK)
    ax.text(-0.4, 0.4, "Checker", ha="right", va="center", fontsize=8.5, color=INK)
    ax.text(11.9, 0.4, "  verdicts for frame 0, against the\n  window ending at frame 11", fontsize=7.2,
            va="center", color=MUTED)
    ax.set_xlim(-4.2, n + 0.5)
    ax.set_ylim(0, 3.1)
    ax.set_xticks(range(0, n + 1, 5), [f"{i}" for i in range(0, n + 1, 5)])
    ax.set_xlabel("processed frame (10 fps)")
    ax.set_yticks([])
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "timeline.png", dpi=220)
    plt.close(fig)


# ---- deployment
def deployment():
    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=220)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, t, sub, fc, ec, fs=9):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=1.3))
        ax.text(x + w / 2, y + h / 2 + (1.6 if sub else 0), t, ha="center", va="center", fontsize=fs,
                fontweight="bold", color=INK)
        if sub:
            ax.text(x + w / 2, y + h / 2 - 2.2, sub, ha="center", va="center", fontsize=7.3, color=MUTED)

    ax.add_patch(FancyBboxPatch((1, 1), 69, 41, boxstyle="round,pad=0.3,rounding_size=2", fc="#f9fafb", ec=MUTED,
                                lw=1.2, ls="--"))
    ax.text(3, 39.3, "Edge device (Raspberry Pi 5 / Jetson Orin Nano; Apple M3 in development)", fontsize=7.6,
            color=MUTED)
    box(4, 27, 18, 8, "Camera / video", "RTSP or file", "#f3f4f6", "#6b7280")
    box(26, 27, 18, 8, "YOLO11n", "PyTorch · every frame", "#dbeafe", "#257de0")
    box(48, 27, 17, 8, "SmolVLM", "Transformers · worker", "#ffedd5", "#f47230")
    box(26, 14, 39, 8, "Claim extraction + checker", "uaev.lvlm (NumPy / SciPy)", "#dcfce7", "#16a34a")
    box(4, 3, 61, 7, "FastAPI service  ·  /api/lvlm/stream (server-sent events)", None, "#eef2ff", "#4f46e5", 8.5)
    box(75, 14, 23, 14, "Browser", "React dashboard:\nvideo, caption,\nverdicts, budget", "#fdf2f8", "#db2777")
    for (x1, y1, x2, y2) in [(22.5, 31, 25.5, 31), (13, 27, 13, 10.5), (35, 27, 40, 22.5), (56, 27, 51, 22.5),
                             (45, 14, 45, 10.5), (65.5, 6.5, 74.5, 19)]:
        ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1))
    ax.plot([13, 13, 56.5], [35.4, 37, 37], color=INK, lw=1.1)
    ax.annotate("", (56.5, 35.4), (56.5, 37), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1))
    fig.savefig(OUT / "deployment.png", dpi=220, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# ---- POPE hallucination and recall by condition (two panels, one measure each)
def pope_panels():
    labs = [l for _, l in COND]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), dpi=220)
    grouped(a1, labs, [(M[m][0], M[m][1], [100 * R[m]["pope"][c]["hallucination_rate_road"] for c, _ in COND])
                       for m in M], ylim=(0, 42), ylabel="‘Yes’ to an absent road object (%)")
    grouped(a2, labs, [(M[m][0], M[m][1], [100 * R[m]["pope"][c]["recall"] for c, _ in COND]) for m in M],
            ylim=(0, 85), ylabel="Recall on present objects (%)")
    for a in (a1, a2):
        a.tick_params(axis="x", labelsize=8, rotation=25)
        a.legend(frameon=False, fontsize=8, loc="upper right")
    a1.set_title("Hallucination rate (POPE probes)", fontsize=10)
    a2.set_title("Recall (POPE probes)", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "pope_by_condition.png", dpi=220)
    plt.close(fig)


def chair_panel():
    labs = [l for _, l in COND]
    fig, ax = plt.subplots(figsize=(8.6, 3.2), dpi=220)
    grouped(ax, labs, [(M[m][0], M[m][1], [100 * R[m]["chair"][c]["CHAIR_s"] for c, _ in COND]) for m in M],
            ylim=(0, 75), ylabel="Captions with an invented object (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "chair_by_condition.png", dpi=220)
    plt.close(fig)


def auroc_panel():
    keys = [("VLM's own\nconfidence", "VLM confidence only"), ("Detector\nalone", "detector only"),
            ("Checker,\nsingle frame", "checker, single-frame evidence"),
            ("Checker,\n5-frame window\n(deployed)", None)]
    fig, ax = plt.subplots(figsize=(8.0, 3.4), dpi=220)
    grouped(ax, [k for k, _ in keys],
            [(M[m][0], M[m][1], [R[m]["checker"]["variants"][k]["auroc"] if k else R[m]["checker"]["auroc_checker"]
                                 for _, k in keys]) for m in M], fmt="{:.2f}", ylim=(0, 0.85),
            ylabel="AUROC")
    ax.axhline(0.5, color=MUTED, ls="--", lw=1, zorder=0)
    ax.text(3.6, 0.51, "chance", fontsize=8, color=MUTED, ha="right", va="bottom")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "auroc.png", dpi=220)
    plt.close(fig)


def before_after():
    m = "smolvlm-500m"
    bc = R[m]["checker"]["by_condition"]
    labs = [l for _, l in COND]
    fig, ax = plt.subplots(figsize=(8.6, 3.2), dpi=220)
    grouped(ax, labs, [("Before the checker", "#9ca3af", [100 * bc[c]["hallucination_share_before"] for c, _ in COND]),
                       ("After the checker", "#f47230", [100 * bc[c]["hallucination_share_after"] for c, _ in COND])],
            ylim=(0, 70), ylabel="Claims that are false (%)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.set_title("SmolVLM-500M, deployed threshold (keep 95% of true claims)", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(OUT / "before_after_500m.png", dpi=220)
    plt.close(fig)


def edge_panel():
    rows = [r for r in EDGE if "median_ms" in r]
    names = {"rpi5-8gb": "Pi 5\nfp32", "rpi5-8gb-int8": "Pi 5\nint8", "jetson-orin-nano-8gb": "Orin Nano\nfp16",
             "jetson-nano-4gb": "Jetson Nano\nfp16"}
    profs = list(dict.fromkeys(r["profile"] for r in rows))
    get = lambda p, m, f: next(f(r) for r in rows if r["profile"] == p and r["model"] == m)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.4), dpi=220)
    grouped(a1, [names[p] for p in profs], [(M[m][0], M[m][1], [get(p, m, lambda r: r["claim_latency_s"]) for p in profs])
                                            for m in M], fmt="{:.1f}", ylim=(0, 11.5),
            ylabel="Caption + 10 probes (s)")
    a1.set_title("VLM: time for one full set of claims", fontsize=10)
    grouped(a2, [names[p] for p in profs],
            [(M[m][0], M[m][1], [get(p, m, lambda r: r["detector_plus_checker_ms"]) for p in profs]) for m in M],
            fmt="{:.0f}", ylim=(0, 135), ylabel="YOLO11n + checker per frame (ms)")
    a2.axhline(100, color="#dc2626", ls="--", lw=1)
    a2.text(3.45, 101, "10 fps budget", fontsize=8, color="#dc2626", ha="right", va="bottom")
    a2.set_title("Per-frame path", fontsize=10)
    for a in (a1, a2):
        a.legend(frameon=False, fontsize=8, loc="upper left")
        a.tick_params(axis="x", labelsize=8.5)
    fig.tight_layout()
    fig.savefig(OUT / "edge_latency.png", dpi=220)
    plt.close(fig)


def weights_panel():
    feats = ["vlm_logit", "det_max", "det_count", "det_sum", "det_other_vehicle"]
    labs = ["VLM log-odds", "best det. conf.", "det. count", "det. conf. sum", "other-vehicle conf."]
    fig, ax = plt.subplots(figsize=(8.0, 3.0), dpi=220)
    grouped(ax, labs, [(M[m][0], M[m][1], [R[m]["verifier_weights"][f] for f in feats]) for m in M], fmt="{:.2f}",
            ylim=(-0.5, 2.3), ylabel="weight (standardised feature)")
    ax.axhline(0, color=MUTED, lw=1)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "checker_weights.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    for f in (conditions_panel, examples_panel, timeline, deployment, pope_panels, chair_panel, auroc_panel,
              before_after, edge_panel, weights_panel):
        f()
        print("ok", f.__name__)
    shutil.copy(ROOT / "docs" / "poster" / "figures" / "architecture.png", OUT / "architecture.png")
    shutil.copy(ROOT / "docs" / "poster" / "figures" / "demo_vlm_checker.png", OUT / "ui_demo.png")
    print("figures in", OUT)
