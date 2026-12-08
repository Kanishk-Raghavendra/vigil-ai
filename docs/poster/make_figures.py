"""Figures for the VIGIL poster (edge-VLM hallucination checker). Reads the benchmark JSON."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)
R = json.loads((ROOT / "docs/uaev_results/lvlm/lvlm_results.json").read_text())
M = {"smolvlm-256m": ("SmolVLM-256M", "#257de0"), "smolvlm-500m": ("SmolVLM-500M", "#f47230")}
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.yaxis.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)


# ---- 1. AUROC: can each score tell a real claim from a hallucinated one?
fig, ax = plt.subplots(figsize=(6.2, 3.4), dpi=300)
scores = [("VLM's own\nconfidence", "VLM confidence only"), ("Detector\nalone", "detector only"),
          ("VIGIL checker\n(5-frame window)", None)]
w = 0.36
for i, (m, (lab, col)) in enumerate(M.items()):
    ck = R[m]["checker"]
    vals = [ck["variants"][k]["auroc"] if k else ck["auroc_checker"] for _, k in scores]
    xs = [j + (i - 0.5) * (w + 0.03) for j in range(len(scores))]
    bars = ax.bar(xs, vals, w, color=col, label=lab, edgecolor="white", linewidth=1.5)
    for x, v in zip(xs, vals):
        ax.text(x, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=9.5, color=INK, zorder=4,
                bbox=dict(fc="white", ec="none", pad=0.5))
ax.axhline(0.5, color=MUTED, ls="--", lw=1.2, zorder=1)
ax.text(2.62, 0.505, "chance", color=MUTED, fontsize=9, va="bottom", ha="right")
ax.set_xticks(range(len(scores)), [s for s, _ in scores])
ax.set_ylim(0, 0.85)
ax.set_ylabel("AUROC (real vs. hallucinated claim)")
style(ax)
ax.legend(frameon=False, loc="upper left", fontsize=9.5)
fig.tight_layout()
fig.savefig(OUT / "auroc.png", dpi=300)
plt.close(fig)

# ---- 2. Caption hallucination (CHAIR_s) by condition
conds = [("clean", "Clean"), ("rain-1", "Rain 1"), ("rain-3", "Rain 3"), ("fog-3", "Fog"),
         ("low_light-3", "Low light"), ("gaussian_noise-3", "Noise")]
fig, ax = plt.subplots(figsize=(6.2, 3.2), dpi=300)
for i, (m, (lab, col)) in enumerate(M.items()):
    vals = [100 * R[m]["chair"][c]["CHAIR_s"] for c, _ in conds]
    xs = [j + (i - 0.5) * (w + 0.03) for j in range(len(conds))]
    ax.bar(xs, vals, w, color=col, label=lab, edgecolor="white", linewidth=1.5)
    for x, v in zip(xs, vals):
        ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
ax.set_xticks(range(len(conds)), [c for _, c in conds])
ax.set_ylim(0, 75)
ax.set_ylabel("Captions with an invented object (%)")
style(ax)
ax.legend(frameon=False, loc="upper left", fontsize=9.5, ncol=2)
fig.tight_layout()
fig.savefig(OUT / "chair_by_condition.png", dpi=300)
plt.close(fig)

# ---- 3. System architecture
fig, ax = plt.subplots(figsize=(6.4, 5.6), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")


def box(x, y, w_, h, title, sub, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w_, h, boxstyle="round,pad=0.6,rounding_size=2.5", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w_ / 2, y + h / 2 + (2.2 if sub else 0), title, ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=INK)
    if sub:
        ax.text(x + w_ / 2, y + h / 2 - 3.2, sub, ha="center", va="center", fontsize=8.3, color=MUTED)


def arrow(x1, y1, x2, y2, txt=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.4))
    if txt:
        ax.text((x1 + x2) / 2 + 1.5, (y1 + y2) / 2, txt, fontsize=8, color=MUTED, va="center")


blue, blue_e = "#dbeafe", "#257de0"
org, org_e = "#ffedd5", "#f47230"
grn, grn_e = "#dcfce7", "#16a34a"
gry, gry_e = "#f3f4f6", "#6b7280"
box(30, 88, 40, 9, "CCTV camera", "10 fps video stream", gry, gry_e)
box(2, 66, 42, 12, "YOLO11n detector", "every frame · 20–45 ms", blue, blue_e)
box(56, 66, 42, 12, "SmolVLM (256M / 500M)", "async worker · 0.5–2.5 s", org, org_e)
box(2, 45, 42, 12, "5-frame evidence", "window · max conf. per class", blue, blue_e)
box(56, 45, 42, 12, "Claim extraction", "caption objects + yes/no probes", org, org_e)
box(18, 22, 64, 13, "Grounded hallucination checker", "sign-constrained logistic score · ~3 ms", grn, grn_e)
box(2, 2, 30, 10, "Grounded", "detector confirms", "#ecfdf5", "#16a34a")
box(35, 2, 30, 10, "Unconfirmed", "no support yet", "#fffbeb", "#d97706")
box(68, 2, 30, 10, "HALLUCINATION", "flagged + reason", "#fef2f2", "#dc2626")
arrow(42, 88, 23, 79.5)
arrow(58, 88, 77, 79.5)
arrow(23, 65, 23, 58.5)
arrow(77, 65, 77, 58.5)
arrow(23, 44, 38, 36.5, "detector evidence")
arrow(77, 44, 62, 36.5)
ax.text(80, 40.5, "claims + P(yes)", fontsize=8, color=MUTED, va="center")
arrow(32, 21, 17, 13)
arrow(50, 21, 50, 13)
arrow(68, 21, 83, 13)
fig.savefig(OUT / "architecture.png", dpi=300, bbox_inches="tight", pad_inches=0.05)
plt.close(fig)
print("figures in", OUT)
