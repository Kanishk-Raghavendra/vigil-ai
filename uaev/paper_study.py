"""Publication study: baselines, ablations, two real datasets, two detectors, cross-dataset transfer.

Inputs are the per-detection tables written by `uaev.real_eval` into one folder (default
results/paper), one run per (dataset, detector), e.g. aau_yolo11n, mot17_yolov8n.

For every run, leave-one-group-out (AAU: intersection, MOT17: sequence). Every method's
threshold is set on the training groups to keep the same share of true detections as stock
YOLO (conf >= 0.25) does there, so methods are compared at (approximately) equal recall.
Changes are reported relative to the TUNED CONFIDENCE THRESHOLD baseline, with 95% bootstrap
CIs over evaluation units (AAU: clips; MOT17: 3-second blocks).

Methods
  baselines  tuned_conf        global confidence threshold
             class_calibrated  per-class Platt scaling of confidence (= per-class thresholds)
             track_confirm     alert only after k tracked hits (k chosen on training data)
             metadetect        MetaDetect-style meta-classifier: box geometry, neighbour overlap,
                               time-dynamic confidence stats; gradient boosting (no image evidence)
  ours       ours              physics-constrained logistic gate on camera-invariant evidence
  ablations  ours_track_only   same gate, tracker/persistence evidence only
             ours_quality_only same gate, camera-relative image evidence only (no temporal)
             ours_unconstrained  no sign constraints
             ours_plus_class   + class prior

Usage:
  python -m uaev.paper_study --runs results/paper
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from .evaluate import DEFAULT_CONF, ranking_metrics
from .features import FEATURE_SETS
from .gate import LearnedGate, retain_threshold
from .real_study import GBMGate, fp_at_matched_tp
from .tracking import MAX_AGE

BASELINES = ["tuned_conf", "class_calibrated", "track_confirm", "metadetect"]
PROPOSED = "combo_lr"
OURS = ["combo_lr", "combo_gbm", "ours", "ours_track_only", "ours_quality_only", "ours_unconstrained",
        "ours_plus_class"]
LABELS = {
    "yolo_default": "Stock YOLO (conf ≥ 0.25)", "tuned_conf": "Tuned confidence threshold",
    "class_calibrated": "Per-class calibrated confidence", "track_confirm": "Track confirmation (k hits)",
    "metadetect": "MetaDetect-style meta-classifier", "ours": "Ablation: invariant cues only (no box cues)",
    "ours_track_only": "Ablation: tracker evidence only", "ours_quality_only": "Ablation: image evidence only",
    "ours_unconstrained": "Ablation: no sign constraints", "ours_plus_class": "Ablation: + class prior",
    "combo_lr": "Ours (UAEV): physics LR, invariant + box cues", "combo_gbm": "Ablation: UAEV cues, boosted trees",
}


# ------------------------------------------------------------------ methods

def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def default_retention(df: pd.DataFrame, label: str) -> float:
    tp = df[df[label] == 1]
    return float((tp["conf"] >= DEFAULT_CONF).mean()) if len(tp) else 1.0


class TunedConf:
    def fit(self, df, y, retain):
        self.threshold = retain_threshold(df["conf"].to_numpy(), y, retain)
        return self

    def score(self, df):
        return df["conf"].to_numpy()


class ClassCalibrated:
    """Per-class Platt scaling: sigmoid(a_c * logit(conf) + b_c). A single threshold on the
    calibrated probability equals a tuned per-class confidence threshold."""

    def fit(self, df, y, retain):
        from sklearn.linear_model import LogisticRegression

        self.params = {}
        x = _logit(df["conf"].to_numpy())[:, None]
        glob_m = LogisticRegression().fit(x, y)
        self.glob = (glob_m.coef_[0, 0], glob_m.intercept_[0])
        cls = df["cls"].to_numpy()
        for c in np.unique(cls):
            m = cls == c
            if m.sum() >= 30 and len(np.unique(y[m])) == 2:
                lr = LogisticRegression().fit(x[m], y[m])
                self.params[int(c)] = (lr.coef_[0, 0], lr.intercept_[0])
        self.threshold = retain_threshold(self.score(df), y, retain)
        return self

    def score(self, df):
        x = _logit(df["conf"].to_numpy())
        a = np.array([self.params.get(int(c), self.glob)[0] for c in df["cls"]])
        b = np.array([self.params.get(int(c), self.glob)[1] for c in df["cls"]])
        return 1 / (1 + np.exp(-(a * x + b)))


class TrackConfirm:
    """Classic temporal confirmation: raise an alert only once the object has been detected in
    at least k frames of its track. k and the confidence threshold are chosen on training data."""

    @staticmethod
    def hits(df):
        age = np.rint(df["trk_age"].to_numpy() * MAX_AGE)
        return np.rint(df["trk_hit_rate"].to_numpy() * age)

    def _score(self, df, k):
        conf = df["conf"].to_numpy()
        return np.where(self.hits(df) >= k, conf, conf * 1e-3)

    def fit(self, df, y, retain):
        best = None
        for k in (1, 2, 3, 4):
            s = self._score(df, k)
            thr = retain_threshold(s, y, retain)
            fp = int(((s >= thr) & (y == 0)).sum())
            if best is None or fp < best[0]:
                best = (fp, k, thr)
        _, self.k, self.threshold = best
        return self

    def score(self, df):
        return self._score(df, self.k)


class Learned:
    def __init__(self, fs, physics):
        self.g = LearnedGate(features=FEATURE_SETS[fs], physics=physics)

    def fit(self, df, y, retain):
        self.g.fit(df, y, retain=retain)
        self.threshold = self.g.threshold
        return self

    def score(self, df):
        return self.g.score(df)


class MetaDetect:
    def fit(self, df, y, retain):
        self.g = GBMGate(FEATURE_SETS["metadetect"], physics=False).fit(df, y, retain)
        self.threshold = self.g.threshold
        return self

    def score(self, df):
        return self.g.score(df)


def make(name: str):
    return {
        "tuned_conf": TunedConf, "class_calibrated": ClassCalibrated, "track_confirm": TrackConfirm,
        "metadetect": MetaDetect,
        "ours": lambda: Learned("invariant", True),
        "ours_track_only": lambda: Learned("track", True),
        "ours_quality_only": lambda: Learned("quality_rel", True),
        "ours_unconstrained": lambda: Learned("invariant", False),
        "ours_plus_class": lambda: Learned("invariant_class", True),
        "combo_lr": lambda: Learned("combo", True),
        "combo_gbm": lambda: GBM("combo", True),
    }[name]()


class GBM:
    def __init__(self, fs, physics):
        self.fs, self.physics = fs, physics

    def fit(self, df, y, retain):
        self.g = GBMGate(FEATURE_SETS[self.fs], physics=self.physics).fit(df, y, retain)
        self.threshold = self.g.threshold
        return self

    def score(self, df):
        return self.g.score(df)


# Thresholds of learned methods are set from OUT-OF-FOLD scores on the training groups: a flexible
# model's scores on its own training data are optimistic, and a threshold fitted there over-suppresses
# on new sites. Confidence-only rules have nothing to overfit and keep their direct threshold.
OOF_METHODS = {"class_calibrated", "metadetect", "ours", "ours_track_only", "ours_quality_only",
               "ours_unconstrained", "ours_plus_class", "combo_lr", "combo_gbm"}


def fit_method(name: str, train: pd.DataFrame, label: str, retain: float, folds: int = 3):
    y = train[label].to_numpy()
    model = make(name).fit(train, y, retain)
    groups = train["group"].to_numpy() if "group" in train else None
    if name not in OOF_METHODS or groups is None or len(np.unique(groups)) < 2:
        return model, model.threshold
    from sklearn.model_selection import GroupKFold

    oof = np.zeros(len(train))
    k = min(folds, len(np.unique(groups)))
    for tr_i, va_i in GroupKFold(n_splits=k).split(train, y, groups):
        inner = make(name).fit(train.iloc[tr_i], y[tr_i], retain)
        oof[va_i] = inner.score(train.iloc[va_i])
    return model, retain_threshold(oof, y, retain)


# ------------------------------------------------------------------ data

def load_run(stem: str):
    meta = json.load(open(stem + ".json"))
    df = pd.read_csv(stem + "_detections.csv.gz")
    seq = pd.DataFrame(meta["per_sequence"])[["sequence", "frames", "gt"]]
    ds = meta["setup"]["tags"].get("dataset", os.path.basename(stem).split("_")[0])
    if ds == "aau":
        df["group"] = df["sequence"].str.rsplit("-", n=1).str[0]
        seq["group"] = seq["sequence"].str.rsplit("-", n=1).str[0]
        df["unit"] = df["sequence"]
    else:
        df["group"] = df["sequence"]
        seq["group"] = seq["sequence"]
        df["unit"] = df["sequence"] + "#" + (df["frame"] // 30).astype(str)  # ~3 s blocks
    return df, seq, meta, ds


# ------------------------------------------------------------------ evaluation

def _summ(y, keep, n_gt, n_frames):
    tp = int(((y == 1) & keep).sum())
    fp = int(((y == 0) & keep).sum())
    return {"tp": tp, "fp": fp, "recall": tp / max(n_gt, 1), "precision": tp / max(tp + fp, 1),
            "fp_per_frame": fp / max(n_frames, 1)}


def _boot(units: np.ndarray, fp_a: np.ndarray, fp_b: np.ndarray, n=2000, seed=0):
    """95% CI of sum(fp_b)/sum(fp_a) - 1, resampling evaluation units."""
    u, inv = np.unique(units, return_inverse=True)
    A = np.bincount(inv, weights=fp_a, minlength=len(u))
    B = np.bincount(inv, weights=fp_b, minlength=len(u))
    rng = np.random.default_rng(seed)
    st = []
    for _ in range(n):
        i = rng.integers(0, len(u), len(u))
        st.append(B[i].sum() / max(A[i].sum(), 1e-9) - 1)
    return [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]


def _per_fold(pred: pd.DataFrame, y: np.ndarray, col: str, base_keep: np.ndarray):
    """Threshold-free comparisons done INSIDE each held-out fold (scores from different folds come
    from different models and are not on a common scale, so they must not be pooled):
      macro AUROC, and total FPs when each fold keeps exactly the baseline's number of TPs."""
    aucs, fps = [], 0
    for f in pred["fold"].unique():
        m = (pred["fold"] == f).to_numpy()
        yf, sf = y[m], pred[col].to_numpy()[m]
        if len(np.unique(yf)) == 2:
            aucs.append(ranking_metrics(sf, yf)["auroc"])
        fps += fp_at_matched_tp(sf, yf, int(((yf == 1) & base_keep[m]).sum()))
    return float(np.mean(aucs)) if aucs else float("nan"), fps


def _boot_equal_tp(pred: pd.DataFrame, y: np.ndarray, col: str, base_keep: np.ndarray, n: int = 500, seed: int = 0):
    """95% CI of the equal-TP false-alarm change, resampling evaluation units (single-fold evaluations)."""
    units = pred["unit"].to_numpy()
    u, inv = np.unique(units, return_inverse=True)
    idx_by_unit = [np.where(inv == k)[0] for k in range(len(u))]
    score = pred[col].to_numpy()
    rng = np.random.default_rng(seed)
    st = []
    for _ in range(n):
        pick = np.concatenate([idx_by_unit[k] for k in rng.integers(0, len(u), len(u))])
        yy, ss, bk = y[pick], score[pick], base_keep[pick]
        b_fp = int(((yy == 0) & bk).sum())
        st.append(fp_at_matched_tp(ss, yy, int(((yy == 1) & bk).sum())) / max(b_fp, 1) - 1)
    return [float(np.percentile(st, 2.5)), float(np.percentile(st, 97.5))]


def evaluate(pred: pd.DataFrame, y: np.ndarray, methods: List[str], n_gt: int, n_frames: int) -> Dict:
    out = {}
    if "fold" not in pred:
        pred = pred.assign(fold=0)
    base_keep = pred["keep_tuned_conf"].to_numpy()
    base_fp = ((y == 0) & base_keep).astype(float)
    base_tp = int(((y == 1) & base_keep).sum())
    yolo = pred["conf"].to_numpy() >= DEFAULT_CONF
    conf_auc, _ = _per_fold(pred, y, "conf", base_keep)
    out["yolo_default"] = {**_summ(y, yolo, n_gt, n_frames), "auroc": conf_auc}
    for m in methods:
        keep = pred[f"keep_{m}"].to_numpy()
        s = _summ(y, keep, n_gt, n_frames)
        auc, fp_eq = _per_fold(pred, y, f"score_{m}", base_keep)
        s["auroc"] = auc
        s["fp_change"] = s["fp"] / max(base_fp.sum(), 1) - 1
        s["recall_change"] = s["tp"] / max(base_tp, 1) - 1
        s["fp_change_ci95"] = _boot(pred["unit"].to_numpy(), base_fp, ((y == 0) & keep).astype(float))
        # threshold-free: FPs when each fold keeps exactly as many TPs as the baseline does there
        s["fp_change_equal_tp"] = fp_eq / max(base_fp.sum(), 1) - 1
        if pred["fold"].nunique() == 1:
            s["fp_change_equal_tp_ci95"] = _boot_equal_tp(pred, y, f"score_{m}", base_keep)
        out[m] = s
    return out


def logo(df: pd.DataFrame, seq: pd.DataFrame, label: str, methods: List[str]) -> Dict:
    d = df[df[label] != -1].copy()
    preds = []
    for g in sorted(d["group"].unique()):
        tr, te = d[d["group"] != g], d[d["group"] == g].copy()
        te["fold"] = g
        y_tr = tr[label].to_numpy()
        r = default_retention(tr, label)
        for m in methods:
            mm, thr = fit_method(m, tr, label, r)
            te[f"score_{m}"] = mm.score(te)
            te[f"keep_{m}"] = te[f"score_{m}"] >= thr
        preds.append(te)
    pred = pd.concat(preds)
    y = pred[label].to_numpy()
    res = evaluate(pred, y, methods, int(seq["gt"].sum()), int(seq["frames"].sum()))
    res["_n"] = {"groups": int(d["group"].nunique()), "frames": int(seq["frames"].sum()), "gt": int(seq["gt"].sum()),
                 "candidates": int(len(d)), "units": int(pred["unit"].nunique())}
    return res


def transfer(src: pd.DataFrame, dst: pd.DataFrame, dst_seq: pd.DataFrame, methods: List[str]) -> Dict:
    s = src[src["label"] != -1]
    t = dst[dst["label"] != -1].copy()
    r = default_retention(s, "label")
    for m in methods:
        mm, thr = fit_method(m, s, "label", r)
        t[f"score_{m}"] = mm.score(t)
        t[f"keep_{m}"] = t[f"score_{m}"] >= thr
    return evaluate(t, t["label"].to_numpy(), methods, int(dst_seq["gt"].sum()), int(dst_seq["frames"].sum()))


def error_anatomy(df: pd.DataFrame) -> Dict:
    a = df[(df["label"] == 0) & (df["conf"] >= DEFAULT_CONF)]
    return {t: int(n) for t, n in a["fp_type"].value_counts().items()}


# ------------------------------------------------------------------ report

def _pct(x):
    return f"{100 * x:+.1f}%"


def _table(res: Dict, methods: List[str]) -> List[str]:
    L = ["| Method | Recall | Precision | FP / frame | AUROC | FP vs tuned conf [95% CI] | FP at equal TPs | Recall vs tuned |",
         "|---|---|---|---|---|---|---|---|"]
    y = res["yolo_default"]
    L.append(f"| {LABELS['yolo_default']} | {100 * y['recall']:.1f}% | {100 * y['precision']:.1f}% | {y['fp_per_frame']:.3f} | "
             f"{y['auroc']:.3f} | - | - | - |")
    for m in methods:
        r = res[m]
        bold = "**" if m == PROPOSED else ""
        ci = r["fp_change_ci95"]
        L.append(f"| {bold}{LABELS[m]}{bold} | {100 * r['recall']:.1f}% | {100 * r['precision']:.1f}% | {r['fp_per_frame']:.3f} | "
                 f"{r['auroc']:.3f} | {'-' if m == 'tuned_conf' else f'{_pct(r['fp_change'])} [{_pct(ci[0])}, {_pct(ci[1])}]'} | "
                 f"{'-' if m == 'tuned_conf' else _pct(r['fp_change_equal_tp'])} | "
                 f"{'-' if m == 'tuned_conf' else _pct(r['recall_change'])} |")
    return L


def write_report(path: str, R: Dict, methods: List[str]) -> None:
    L = ["# Publication study: baselines, ablations, two datasets, two detectors\n",
         "*Generated by `python -m uaev.paper_study`. Human-labelled real footage only. Leave-one-group-out "
         "(AAU: intersection, MOT17: sequence); every threshold set on training groups at equal recall to stock YOLO there. "
         "AUROC is the mean over held-out groups; 'FP at equal TPs' matches the baseline's true positives inside each "
         "held-out group (scores from different folds are never pooled).*\n"]
    L.append("## Summary: false-alarm change vs a tuned confidence threshold (95% CI)\n")
    hdr = ["Run", "Labels"] + [LABELS[m].split(":")[-1].strip() if m.startswith("ours") else LABELS[m] for m in methods if m != "tuned_conf"]
    L.append("| " + " | ".join(hdr) + " |")
    L.append("|" + "---|" * len(hdr))
    for run, rr in R["runs"].items():
        for lab, res in rr["logo"].items():
            cells = []
            for m in methods:
                if m == "tuned_conf":
                    continue
                r = res[m]
                flag = "" if r["recall_change"] > -0.03 else " ⚠"
                cells.append(f"{_pct(r['fp_change'])} [{_pct(r['fp_change_ci95'][0])}, {_pct(r['fp_change_ci95'][1])}]{flag}")
            L.append(f"| {run} | {lab} | " + " | ".join(cells) + " |")
    L.append("\n⚠ = recall more than 3% below the tuned-confidence baseline (not a fair win).\n")
    L.append("## Summary: threshold-free (false alarms at equal true positives, per held-out group)\n")
    L.append("| Run | Labels | " + " | ".join(hdr[2:]) + " |")
    L.append("|" + "---|" * len(hdr))
    for run, rr in R["runs"].items():
        for lab, res in rr["logo"].items():
            L.append(f"| {run} | {lab} | " + " | ".join(_pct(res[m]["fp_change_equal_tp"]) for m in methods if m != "tuned_conf") + " |")
    if R.get("transfer"):
        L.append("\n## Summary: cross-dataset, threshold-free (95% CI)\n")
        tm = [m for m in methods if m != "tuned_conf" and m in next(iter(R["transfer"].values()))]
        L.append("| Train → test | " + " | ".join(LABELS[m] for m in tm) + " |")
        L.append("|---|" + "---|" * len(tm))
        for k, res in R["transfer"].items():
            cells = [f"{_pct(res[m]['fp_change_equal_tp'])} [{_pct(res[m]['fp_change_equal_tp_ci95'][0])}, "
                     f"{_pct(res[m]['fp_change_equal_tp_ci95'][1])}]" for m in tm]
            L.append(f"| {k} | " + " | ".join(cells) + " |")
    L.append("")
    for run, rr in R["runs"].items():
        L.append(f"## {run}\n")
        n = rr["logo"]["strict"]["_n"]
        L.append(f"{n['groups']} groups · {n['frames']} frames · {n['gt']} labelled objects · {n['candidates']} judged candidates · "
                 f"{n['units']} bootstrap units. Stock-YOLO false alarms by type: {rr['error_anatomy']}.\n")
        for lab, res in rr["logo"].items():
            L.append(f"### Labels: {lab}\n")
            L += _table(res, methods)
            L.append("")
    if R.get("transfer"):
        L.append("## Cross-dataset transfer (train on all of one dataset, test on all of the other)\n")
        for k, res in R["transfer"].items():
            L.append(f"### {k}\n")
            L += _table(res, [m for m in methods if m in res])
            L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def plot(R: Dict, methods: List[str], path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [(run, lab) for run, rr in R["runs"].items() for lab in rr["logo"]]
    ms = [m for m in methods if m != "tuned_conf"]
    fig, ax = plt.subplots(figsize=(1.6 + 1.25 * len(runs) * len(ms) / 3, 4.2))
    w = 0.8 / len(ms)
    colors = {"class_calibrated": "#cbd5e1", "track_confirm": "#94a3b8", "metadetect": "#64748b", "ours": "#7dd3fc",
              "combo_lr": "#0ea5e9", "combo_gbm": "#075985",
              "ours_track_only": "#7dd3fc", "ours_quality_only": "#bae6fd", "ours_unconstrained": "#38bdf8",
              "ours_plus_class": "#0369a1"}
    for j, m in enumerate(ms):
        xs, vals, lo, hi = [], [], [], []
        for i, (run, lab) in enumerate(runs):
            r = R["runs"][run]["logo"][lab][m]
            xs.append(i + (j - len(ms) / 2) * w + w / 2)
            vals.append(100 * r["fp_change"])
            lo.append(100 * (r["fp_change"] - r["fp_change_ci95"][0]))
            hi.append(100 * (r["fp_change_ci95"][1] - r["fp_change"]))
        ax.bar(xs, vals, w, yerr=[lo, hi], capsize=2, label=LABELS[m], color=colors.get(m, "#999"),
               edgecolor="#0f172a" if m == PROPOSED else "none", linewidth=1.2)
    ax.axhline(0, color="#334155", lw=1)
    ax.set_xticks(range(len(runs)))
    ax.set_xticklabels([f"{r}\n{l}" for r, l in runs], fontsize=8)
    ax.set_ylabel("false alarms vs tuned confidence (%)")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.set_title("Leave-one-site-out on real footage (95% bootstrap CI)")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_robustness(R: Dict, path: str) -> None:
    """Main paper figure: threshold-free false-alarm change at equal TPs, within vs across datasets."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ms = [("class_calibrated", "Per-class calibrated conf.", "#cbd5e1"),
          ("metadetect", "MetaDetect-style", "#475569"),
          ("ours", "Invariant cues only", "#7dd3fc"),
          ("combo_lr", "UAEV (ours)", "#0284c7")]
    within = [(f"{r.split('_')[0].upper()} {r.split('_')[1]}" + ("\nmerged" if lab == "merged" else ""), R["runs"][r]["logo"][lab])
              for r in R["runs"] for lab in R["runs"][r]["logo"]]
    across = [(k.replace("_yolo11n", "").replace("_yolov8n", "").replace("aau", "AAU").replace("mot17", "MOT17")
               + ("\n" + ("yolo11n" if "yolo11n" in k else "yolov8n")), v) for k, v in R.get("transfer", {}).items()]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True, gridspec_kw={"width_ratios": [len(within), max(len(across), 1)]})
    for ax, data, title in [(axes[0], within, "Within dataset (unseen sites)"), (axes[1], across, "Across datasets")]:
        w = 0.8 / len(ms)
        for j, (m, lab, col) in enumerate(ms):
            xs = [i + (j - len(ms) / 2) * w + w / 2 for i in range(len(data))]
            vals = [100 * d[m]["fp_change_equal_tp"] for _, d in data]
            ax.bar(xs, vals, w, label=lab, color=col, edgecolor="#0f172a" if m == "combo_lr" else "none", linewidth=1.0)
            for x, v in zip(xs, vals):
                if v > 118:  # clipped: print the value
                    ax.text(x, 112, f"+{v:.0f}%", ha="center", va="top", fontsize=7, rotation=90, color="white")
            cis = [d[m].get("fp_change_equal_tp_ci95") for _, d in data]
            if all(cis):
                ax.errorbar(xs, vals, yerr=[[v - 100 * c[0] for v, c in zip(vals, cis)], [100 * c[1] - v for v, c in zip(vals, cis)]],
                            fmt="none", ecolor="#334155", capsize=2, lw=0.8)
        ax.axhline(0, color="#334155", lw=1)
        ax.set_xticks(range(len(data)))
        ax.set_xticklabels([n for n, _ in data], fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(-70, 120)
    axes[0].set_ylabel("false alarms at equal true positives\nvs tuned confidence (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(ms), fontsize=9, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="results/paper")
    ap.add_argument("--out", default="results/paper")
    a = ap.parse_args(argv)
    methods = BASELINES + OURS

    stems = sorted(p[:-5] for p in glob.glob(os.path.join(a.runs, "*.json"))
                   if os.path.exists(p[:-5] + "_detections.csv.gz"))
    data = {}
    R: Dict = {"runs": {}, "transfer": {}}
    for stem in stems:
        df, seq, meta, ds = load_run(stem)
        name = os.path.basename(stem)
        data[name] = (df, seq, ds, meta["setup"].get("detector", ""))
        rr = {"dataset": ds, "detector": meta["setup"].get("detector", ""), "error_anatomy": error_anatomy(df), "logo": {}}
        rr["logo"]["strict"] = logo(df, seq, "label", methods)
        if ds == "aau" and "label_merged" in df:
            rr["logo"]["merged"] = logo(df, seq, "label_merged", methods)
        R["runs"][name] = rr
        print(f"{name}: done", flush=True)
    # cross-dataset transfer, same detector
    tr_methods = ["tuned_conf", "class_calibrated", "track_confirm", "metadetect", "combo_lr", "combo_gbm",
                  "ours", "ours_track_only", "ours_quality_only"]
    for a_name, (adf, _, ads, adet) in data.items():
        for b_name, (bdf, bseq, bds, bdet) in data.items():
            if ads != bds and adet == bdet:
                R["transfer"][f"{a_name} → {b_name}"] = transfer(adf, bdf, bseq, tr_methods)
                print(f"transfer {a_name} -> {b_name}: done", flush=True)
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "paper_study.json"), "w") as f:
        json.dump(R, f, indent=2)
    write_report(os.path.join(a.out, "PAPER_RESULTS.md"), R, methods)
    plot(R, methods, os.path.join(a.out, "fig_logo_fp_change.png"))
    plot_robustness(R, os.path.join(a.out, "fig_robustness.png"))
    print(open(os.path.join(a.out, "PAPER_RESULTS.md")).read())


if __name__ == "__main__":
    main()
