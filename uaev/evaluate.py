"""Stage 2 of the experiment: train and evaluate the gates on the labelled table.

Protocol (what makes the numbers honest):
* Leave-one-video-out: gates are trained on two videos and tested on the third.
  Every reported test number comes from a video the gate never saw.
* Matched recall: each gate's threshold is chosen on the TRAINING videos so that it
  keeps the same fraction of true detections as stock YOLO (conf >= 0.25). So
  "fewer false alarms" never comes from simply throwing away real objects.
* Unseen corruption: the gate is also trained without a corruption type and tested
  only on that type, to check that it generalises beyond what it was fitted on.

Usage:
  python -m uaev.evaluate --data results/uaev
"""

from __future__ import annotations

import argparse
import json
import os
import time
from typing import Dict, List

import numpy as np
import pandas as pd

from .features import FEATURE_LABELS, FEATURE_SETS
from .gate import LearnedGate, RuleGate, retain_threshold

DEFAULT_CONF = 0.25


# --------------------------------------------------------------------------- metrics

def summarize(dets: pd.DataFrame, frames: pd.DataFrame, kept: np.ndarray) -> Dict[str, float]:
    lab = dets["label"].to_numpy()
    tp = int(((lab == 1) & kept).sum())
    fp = int(((lab == 0) & kept).sum())
    n_gt = int(frames["num_gt"].sum())
    n_frames = len(frames)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / n_gt if n_gt else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "fp": fp, "num_gt": n_gt, "frames": n_frames, "precision": prec,
            "recall": rec, "f1": f1, "fp_per_frame": fp / max(n_frames, 1)}


def ece(prob: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(prob, edges) - 1, 0, bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(prob[m].mean() - y[m].mean())
    return float(total)


def ranking_metrics(score: np.ndarray, y: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {"auroc": float(roc_auc_score(y, score)), "ap_true_det": float(average_precision_score(y, score))}


# --------------------------------------------------------------------------- training

def fit_methods(train: pd.DataFrame, retain: float) -> Dict[str, object]:
    y = train["label"].to_numpy()
    methods: Dict[str, object] = {}
    clean = (train["corruption"] == "clean").to_numpy()
    methods["rule_quality"] = RuleGate().fit(train, y, clean_mask=clean, retain=retain)
    for fs, names in FEATURE_SETS.items():
        methods[f"learned_{fs}"] = LearnedGate(features=list(names), name=f"learned_{fs}").fit(train, y, retain=retain)
    methods["physics_full"] = LearnedGate(features=FEATURE_SETS["full"], name="physics_full",
                                          physics=True).fit(train, y, retain=retain)
    return methods


def conf_threshold(train: pd.DataFrame, retain: float) -> float:
    return retain_threshold(train["conf"].to_numpy(), train["label"].to_numpy(), retain)


def default_retention(train: pd.DataFrame) -> float:
    tp = train[train["label"] == 1]
    return float((tp["conf"] >= DEFAULT_CONF).mean())


# --------------------------------------------------------------------------- experiments

def leave_one_video_out(dets: pd.DataFrame, op_scale: float) -> pd.DataFrame:
    """Returns dets with per-method test scores and keep decisions (cols score_*, keep_*)."""
    out = []
    for v in sorted(dets["video"].unique()):
        train, test = dets[dets["video"] != v], dets[dets["video"] == v].copy()
        retain = default_retention(train) * op_scale
        thr = conf_threshold(train, retain)
        test["score_yolo_conf"] = test["conf"].to_numpy()
        test["keep_yolo_conf"] = test["conf"].to_numpy() >= thr
        for name, m in fit_methods(train, retain).items():
            s = m.score(test)
            test[f"score_{name}"] = s
            test[f"keep_{name}"] = s >= m.threshold
        out.append(test)
    return pd.concat(out)


def unseen_corruption(dets: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in sorted(set(dets["corruption"]) - {"clean"}):
        for v in sorted(dets["video"].unique()):
            train = dets[(dets["video"] != v) & (dets["corruption"] != c)]
            test = dets[(dets["video"] == v) & (dets["corruption"] == c)]
            if test.empty:
                continue
            retain = default_retention(train)
            y = test["label"].to_numpy()
            kc = test["conf"].to_numpy() >= conf_threshold(train, retain)
            row = {"corruption": c, "video": v,
                   "tp_yolo": int(((y == 1) & kc).sum()), "fp_yolo": int(((y == 0) & kc).sum())}
            for tag, phys in (("gate", False), ("phys", True)):
                gate = LearnedGate(features=FEATURE_SETS["full"], physics=phys).fit(
                    train, train["label"].to_numpy(), retain=retain)
                kg = gate.score(test) >= gate.threshold
                row[f"tp_{tag}"] = int(((y == 1) & kg).sum())
                row[f"fp_{tag}"] = int(((y == 0) & kg).sum())
            rows.append(row)
    cols = ["tp_yolo", "fp_yolo", "tp_gate", "fp_gate", "tp_phys", "fp_phys"]
    df = pd.DataFrame(rows).groupby("corruption")[cols].sum()
    for tag in ("gate", "phys"):
        df[f"fp_reduction_{tag}"] = 1 - df[f"fp_{tag}"] / df["fp_yolo"].clip(lower=1)
        df[f"tp_kept_{tag}"] = df[f"tp_{tag}"] / df["tp_yolo"].clip(lower=1)
    return df.reset_index()


# --------------------------------------------------------------------------- reporting

def condition_table(res: pd.DataFrame, frames: pd.DataFrame, methods: List[str]) -> pd.DataFrame:
    rows = []
    for (c, s), g in res.groupby(["corruption", "severity"]):
        fr = frames[(frames["corruption"] == c) & (frames["severity"] == s)]
        row = {"corruption": c, "severity": s}
        for m in methods:
            sm = summarize(g, fr, g[f"keep_{m}"].to_numpy())
            row[f"{m}_fp_per_frame"] = sm["fp_per_frame"]
            row[f"{m}_recall"] = sm["recall"]
            row[f"{m}_precision"] = sm["precision"]
        rows.append(row)
    return pd.DataFrame(rows)


def make_plots(res, frames, cond_df, final_gate, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    corrs = [c for c in cond_df["corruption"].unique() if c != "clean"]
    clean = cond_df[cond_df["corruption"] == "clean"].iloc[0]
    fig, axes = plt.subplots(2, len(corrs), figsize=(3.0 * len(corrs), 5.6), sharey="row")
    series = [("yolo_conf", "YOLO (conf≥0.25)", "#888888"), ("rule_quality", "Rule gate (fitted to = YOLO)", "#d08c2c"),
              ("learned_full", "Learned gate (unconstrained)", "#9bb7e8"),
              ("physics_full", "Physics-constrained gate", "#2a6fdb")]
    for j, c in enumerate(corrs):
        g = cond_df[cond_df["corruption"] == c].sort_values("severity")
        sev = [0] + g["severity"].tolist()
        for m, lab, col in series:
            st = "o--" if m == "rule_quality" else "o-"
            axes[0, j].plot(sev, [clean[f"{m}_fp_per_frame"]] + g[f"{m}_fp_per_frame"].tolist(), st, color=col, label=lab)
            axes[1, j].plot(sev, [clean[f"{m}_recall"]] + g[f"{m}_recall"].tolist(), st, color=col, label=lab)
        axes[0, j].set_title(c.replace("_", " "))
        axes[1, j].set_xlabel("severity (0 = clean)")
    axes[0, 0].set_ylabel("false alarms / frame")
    axes[1, 0].set_ylabel("recall")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fp_recall_by_severity.png"), dpi=140)
    plt.close(fig)

    # precision-recall curves on all test detections
    fig, ax = plt.subplots(figsize=(5, 4))
    n_gt = frames["num_gt"].sum()
    y = res["label"].to_numpy()
    for m, lab, col in series:
        s = res[f"score_{m}"].to_numpy()
        order = np.argsort(-s)
        tp = np.cumsum(y[order] == 1)
        fp = np.cumsum(y[order] == 0)
        ax.plot(tp / n_gt, tp / np.maximum(tp + fp, 1), color=col, label=lab)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_title("All conditions, held-out videos")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "precision_recall.png"), dpi=140)
    plt.close(fig)

    # learned coefficients
    fig, ax = plt.subplots(figsize=(6, 5))
    order = np.argsort(final_gate.coef)
    ax.barh([final_gate.features[i] for i in order], final_gate.coef[order],
            color=["#c0392b" if final_gate.coef[i] < 0 else "#27ae60" for i in order])
    ax.set_xlabel("weight on standardized feature (+ = more trustworthy)")
    ax.set_title("What the learned gate relies on")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "gate_coefficients.png"), dpi=140)
    plt.close(fig)


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def write_report(out_dir, overall, ablation, rank, cond_df, unseen, latency, ece_val, gate, n_info, op_tables):
    L = []
    L.append("# Uncertainty-Aware Edge Vision: Results\n")
    L.append("*Generated by `python -m uaev.evaluate`. Every number below is computed from this run's data.*\n")
    L.append("## Setup\n")
    L.append(f"- Videos: {n_info['videos']} (VIRAT Ground). Frames per condition: {n_info['frames_per_cond']}. "
             f"Conditions: clean + {n_info['n_corr']} corruptions × severities {n_info['severities']}.")
    L.append(f"- Edge detector: YOLO11n @640. Reference (pseudo ground truth): YOLO11x @1280 on the *clean* frame, "
             f"conf ≥ 0.40 = object, 0.15–0.40 = ignored.")
    L.append(f"- Candidate detections: {n_info['n_dets']:,} (TP {n_info['n_tp']:,} / FP {n_info['n_fp']:,}, "
             f"ignored {n_info['n_ign']:,}).")
    L.append("- Protocol: leave-one-video-out. Gate thresholds are set on the training videos so that the gate keeps "
             "the same share of true detections as stock YOLO at conf ≥ 0.25 (matched recall).\n")

    for title, tbl in op_tables:
        L.append(f"## {title}\n")
        L.append("| Method | Recall | Precision | False alarms / frame | FP vs YOLO |")
        L.append("|---|---|---|---|---|")
        base_fp = tbl["yolo_conf"]["fp"]
        for m, s in tbl.items():
            red = "-" if m == "yolo_conf" else f"{-100 * (1 - s['fp'] / max(base_fp, 1)):+.1f}%"
            L.append(f"| {m} | {pct(s['recall'])} | {pct(s['precision'])} | {s['fp_per_frame']:.2f} | {red} |")
        L.append("")

    L.append("## Ranking quality (threshold-free, held-out videos)\n")
    L.append("How well each score separates real detections from hallucinations, over all conditions.\n")
    L.append("| Score | AUROC | AP (real detections) |")
    L.append("|---|---|---|")
    for m, r in rank.items():
        L.append(f"| {m} | {r['auroc']:.3f} | {r['ap_true_det']:.3f} |")
    L.append(f"\nCalibration of the deployed (physics-constrained) gate's trust probability: ECE = {ece_val:.3f}.\n")

    L.append("## Per-condition breakdown (matched recall; gate = physics-constrained)\n")
    L.append("| Corruption | Sev | YOLO FA/frame | Gate FA/frame | YOLO recall | Gate recall | YOLO prec | Gate prec |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in cond_df.sort_values(["corruption", "severity"]).iterrows():
        L.append(f"| {r['corruption']} | {r['severity']} | {r['yolo_conf_fp_per_frame']:.2f} | "
                 f"{r['physics_full_fp_per_frame']:.2f} | {pct(r['yolo_conf_recall'])} | "
                 f"{pct(r['physics_full_recall'])} | {pct(r['yolo_conf_precision'])} | {pct(r['physics_full_precision'])} |")
    L.append("")

    L.append("## Generalisation to an unseen corruption\n")
    L.append("The gate is trained *without* the corruption in the row (and without the test video), then tested only on it.\n")
    L.append("Ideal: a large FP reduction while keeping about 100% of YOLO's true detections. Keeping >100% "
             "means the gate let in more detections overall, false ones included.\n")
    L.append("| Held-out corruption | YOLO FP | Unconstrained gate: FP change / TP kept | "
             "Physics-constrained gate: FP change / TP kept |")
    L.append("|---|---|---|---|")
    for _, r in unseen.iterrows():
        L.append(f"| {r['corruption']} | {r['fp_yolo']} | {-100 * r['fp_reduction_gate']:+.1f}% / "
                 f"{pct(r['tp_kept_gate'])} | {-100 * r['fp_reduction_phys']:+.1f}% / {pct(r['tp_kept_phys'])} |")
    L.append("")

    L.append("## Latency (this laptop)\n")
    L.append("| Stage | Mean ms / frame |")
    L.append("|---|---|")
    for k, v in latency.items():
        L.append(f"| {k} | {v:.3f} |")
    L.append("")

    L.append("## Deployed gate weights (physics-constrained, trained on all data)\n")
    L.append("Positive weight: more of this raises trust. Negative weight: more of this lowers trust. "
             "0.000 means the sign constraint switched the feature off.\n")
    L.append("| Feature | Cue | Weight |")
    L.append("|---|---|---|")
    for i in np.argsort(gate.coef):
        f = gate.features[i]
        L.append(f"| `{f}` | {FEATURE_LABELS.get(f, f)} | {gate.coef[i]:+.3f} |")
    L.append("")
    L.append("## Figures\n")
    L.append("![FP and recall vs severity](fp_recall_by_severity.png)\n")
    L.append("![Precision-recall](precision_recall.png)\n")
    L.append("![Gate weights](gate_coefficients.png)\n")
    L.append("## Caveats\n")
    L.append("- Ground truth is a larger model on clean frames, not human labels. A reference miss on a real "
             "object counts against the edge model. Spot-check with `python -m uaev.demo` and report it as a limitation.")
    L.append("- Two of the three VIRAT videos come from the same camera scene, so leave-one-video-out "
             "is only partly a new-scene test.")
    L.append("- Corruptions are synthetic. Real night or rain footage is the natural next test.")
    with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
        f.write("\n".join(L))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="results/uaev")
    ap.add_argument("--gate-out", default="uaev/assets/gate_full.json")
    args = ap.parse_args(argv)

    dets_all = pd.read_csv(os.path.join(args.data, "detections.csv.gz"))
    frames = pd.read_csv(os.path.join(args.data, "frames.csv.gz"))
    dets = dets_all[dets_all["label"] != -1].reset_index(drop=True)
    methods = ["yolo_conf", "rule_quality"] + [f"learned_{k}" for k in FEATURE_SETS] + ["physics_full"]

    op_tables = []
    results = {}
    for title, scale in [("Main result: same recall as stock YOLO", 1.0),
                         ("Stricter operating point: 95% of stock YOLO's recall", 0.95)]:
        res = leave_one_video_out(dets, scale)
        tbl = {m: summarize(res, frames, res[f"keep_{m}"].to_numpy()) for m in methods}
        op_tables.append((title, tbl))
        results[title] = tbl
        if scale == 1.0:
            main_res = res

    y = main_res["label"].to_numpy()
    rank = {m: ranking_metrics(main_res[f"score_{m}"].to_numpy(), y) for m in methods}
    ece_val = ece(main_res["score_physics_full"].to_numpy(), y)
    cond_df = condition_table(main_res, frames, ["yolo_conf", "rule_quality", "learned_full", "physics_full"])
    unseen = unseen_corruption(dets)

    final_gate = LearnedGate(features=FEATURE_SETS["full"], name="physics_full", physics=True).fit(
        dets, dets["label"].to_numpy(), retain=default_retention(dets))
    os.makedirs(os.path.dirname(args.gate_out), exist_ok=True)
    final_gate.save(args.gate_out)

    # gate inference cost per frame (feature cost measured during extraction)
    X = dets[final_gate.features].to_numpy()[:30]
    t0 = time.perf_counter()
    for _ in range(2000):
        final_gate.score_matrix(X)
    gate_ms = (time.perf_counter() - t0) / 2000 * 1000
    fr = frames.iloc[5:]  # skip warm-up
    latency = {"YOLO11n inference (MPS)": fr["detector_ms"].mean(),
               "Wrapper: quality + temporal features": fr["feature_ms"].mean(),
               "Wrapper: gate scoring (30 boxes)": gate_ms,
               "Mean candidate boxes per frame": fr["num_dets"].mean()}

    n_info = {"videos": dets_all["video"].nunique(),
              "frames_per_cond": int(len(frames[frames["corruption"] == "clean"])),
              "n_corr": dets_all["corruption"].nunique() - 1,
              "severities": sorted(int(s) for s in dets_all["severity"].unique() if s > 0),
              "n_dets": len(dets_all), "n_tp": int((dets_all.label == 1).sum()),
              "n_fp": int((dets_all.label == 0).sum()), "n_ign": int((dets_all.label == -1).sum())}

    make_plots(main_res, frames, cond_df, final_gate, args.data)
    write_report(args.data, results, None, rank, cond_df, unseen, latency, ece_val, final_gate, n_info, op_tables)
    cond_df.to_csv(os.path.join(args.data, "per_condition.csv"), index=False)
    unseen.to_csv(os.path.join(args.data, "unseen_corruption.csv"), index=False)
    with open(os.path.join(args.data, "metrics.json"), "w") as f:
        json.dump({"operating_points": results, "ranking": rank, "ece_physics_full": ece_val,
                   "latency_ms": latency, "info": n_info}, f, indent=2)
    print(open(os.path.join(args.data, "REPORT.md")).read())


if __name__ == "__main__":
    main()
