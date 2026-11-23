"""Real-footage study on AAU RainSnow (human labels): why the synthetic-trained gate failed,
and what works instead.

Experiments (all numbers on human-labelled frames, road users inside each clip's ROI):
  E1 error anatomy     - what kind of false alarms stock YOLO makes, and which each gate removes
  E2 resolution        - deployed (v1) gate at native 640 px vs upscaled 1280 px
  E3 synthetic -> real - gates trained only on synthetic VIRAT corruptions, per feature set
  E4 real -> real      - leave-one-intersection-out (LOIO) on AAU: train 6 sites, test the 7th
  E5 mixed             - VIRAT synthetic + the other AAU sites -> held-out site
  E6 site calibration  - E4 plus the first 20% of the new site's frames; test on the last 80%

Protocol: a gate's threshold is fixed on its TRAINING data to keep the same share of real
detections as stock YOLO (conf >= 0.25) does there. The baseline gets the same treatment
(a tuned confidence threshold). Nothing is tuned on the test site.

Usage:
  python -m uaev.real_study --aau results/uaev_real/aau_rainsnow_clean --virat results/uaev
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Callable, Dict, List, Optional

import numpy as np
import pandas as pd

from .evaluate import DEFAULT_CONF, ranking_metrics
from .features import FEATURE_SETS
from .gate import PHYSICS_SIGNS, LearnedGate, retain_threshold

SETS = ["full", "full_no_class", "track", "invariant", "invariant_class"]
SET_LABELS = {
    "full": "v1 cues (deployed set)",
    "full_no_class": "v1 cues, no class prior",
    "track": "confidence + tracker only",
    "invariant": "v2 camera-invariant (no class prior)",
    "invariant_class": "v2 camera-invariant + class prior",
}


# ------------------------------------------------------------------ data

def load_aau(stem: str):
    meta = json.load(open(stem + ".json"))
    df = pd.read_csv(stem + "_detections.csv.gz")
    df["site"] = df["sequence"].str.rsplit("-", n=1).str[0]
    seq = pd.DataFrame(meta["per_sequence"])[["sequence", "frames", "gt"]]
    seq["site"] = seq["sequence"].str.rsplit("-", n=1).str[0]
    return df, seq, meta


def judged(df: pd.DataFrame) -> pd.DataFrame:
    return df[df["label"] != -1]


# ------------------------------------------------------------------ gates

class GBMGate:
    """Gradient-boosted trees with the same physics sign constraints (monotone in each cue)."""

    def __init__(self, features: List[str], physics: bool = True):
        self.features = features
        self.physics = physics
        self.threshold = 0.5

    def fit(self, df, y, retain):
        from sklearn.ensemble import HistGradientBoostingClassifier

        cst = [PHYSICS_SIGNS.get(f, 0) if self.physics else 0 for f in self.features]
        self.model = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.08, max_leaf_nodes=15,
                                                    l2_regularization=1.0, monotonic_cst=cst, random_state=0)
        self.model.fit(df[self.features].to_numpy(), y)
        self.threshold = retain_threshold(self.score(df), y, retain)
        return self

    def score(self, df):
        return self.model.predict_proba(df[self.features].to_numpy())[:, 1]


def make_gate(kind: str, fs: str):
    feats = FEATURE_SETS[fs]
    if kind == "physics_lr":
        return LearnedGate(features=feats, physics=True, name=f"physics_lr:{fs}")
    if kind == "lr":
        return LearnedGate(features=feats, physics=False, name=f"lr:{fs}")
    if kind == "physics_gbm":
        return GBMGate(feats, physics=True)
    raise ValueError(kind)


def default_retention(df: pd.DataFrame) -> float:
    tp = df[df["label"] == 1]
    return float((tp["conf"] >= DEFAULT_CONF).mean()) if len(tp) else 1.0


def fit_gate(kind: str, fs: str, train: pd.DataFrame, retain: Optional[float] = None):
    y = train["label"].to_numpy()
    g = make_gate(kind, fs)
    if isinstance(g, LearnedGate):
        g.fit(train, y, retain=retain if retain is not None else default_retention(train))
    else:
        g.fit(train, y, retain if retain is not None else default_retention(train))
    return g


# ------------------------------------------------------------------ metrics

def summ(df: pd.DataFrame, keep: np.ndarray, n_gt: int, n_frames: int) -> Dict[str, float]:
    y = df["label"].to_numpy()
    tp = int(((y == 1) & keep).sum())
    fp = int(((y == 0) & keep).sum())
    return {"tp": tp, "fp": fp, "recall": tp / max(n_gt, 1), "precision": tp / max(tp + fp, 1),
            "fp_per_frame": fp / max(n_frames, 1)}


def fp_at_matched_tp(score: np.ndarray, y: np.ndarray, n_tp: int) -> int:
    """False positives a score lets through when its threshold keeps exactly n_tp true positives."""
    tp_scores = np.sort(score[y == 1])[::-1]
    if n_tp <= 0 or len(tp_scores) == 0:
        return 0
    thr = tp_scores[min(n_tp, len(tp_scores)) - 1]
    return int(((score >= thr) & (y == 0)).sum())


def bootstrap_ci(per_clip: pd.DataFrame, a: str, b: str, n: int = 2000, seed: int = 0):
    """95% CI of the relative change sum(b)/sum(a) - 1, resampling clips."""
    rng = np.random.default_rng(seed)
    A, B = per_clip[a].to_numpy(float), per_clip[b].to_numpy(float)
    k = len(A)
    stats = []
    for _ in range(n):
        idx = rng.integers(0, k, k)
        stats.append(B[idx].sum() / max(A[idx].sum(), 1e-9) - 1)
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


# ------------------------------------------------------------------ experiments

def e1_error_anatomy(df: pd.DataFrame, score_cols: Dict[str, tuple]) -> Dict:
    alerts = judged(df)
    alerts = alerts[(alerts["conf"] >= DEFAULT_CONF) & (alerts["label"] == 0)]
    out = {"total_yolo_false_alarms": int(len(alerts)), "by_type": {}}
    for t, g in alerts.groupby("fp_type"):
        row = {"count": int(len(g)), "share": len(g) / max(len(alerts), 1)}
        for name, (col, thr) in score_cols.items():
            row[f"removed_by_{name}"] = float((g[col] < thr).mean())
        out["by_type"][t] = row
    return out


def e2_resolution(stems: Dict[str, str]) -> Dict:
    out = {}
    for label, stem in stems.items():
        if not os.path.exists(stem + ".json"):
            continue
        df, seq, meta = load_aau(stem)
        d = judged(df)
        y = d["label"].to_numpy()
        thr = meta["setup"]["gate_threshold"]
        yk = d["conf"].to_numpy() >= DEFAULT_CONF
        gk = d["trust"].to_numpy() >= thr
        n_gt, n_fr = int(seq["gt"].sum()), int(seq["frames"].sum())
        ys, gs = summ(d, yk, n_gt, n_fr), summ(d, gk, n_gt, n_fr)
        out[label] = {"yolo": ys, "gate": gs, "fp_change": gs["fp"] / max(ys["fp"], 1) - 1,
                      "fp_change_matched": fp_at_matched_tp(d["trust"].to_numpy(), y, gs["tp"]) /
                      max(fp_at_matched_tp(d["conf"].to_numpy(), y, gs["tp"]), 1) - 1,
                      "auroc_gate": ranking_metrics(d["trust"].to_numpy(), y)["auroc"],
                      "auroc_conf": ranking_metrics(d["conf"].to_numpy(), y)["auroc"]}
    return out


def evaluate_fold_scores(test: pd.DataFrame, score: np.ndarray, thr: float, conf_thr: float,
                         n_gt: int, n_fr: int) -> Dict:
    y = test["label"].to_numpy()
    g = summ(test, score >= thr, n_gt, n_fr)
    c = summ(test, test["conf"].to_numpy() >= conf_thr, n_gt, n_fr)
    return {"gate": g, "conf": c}


def run_split(train: pd.DataFrame, test: pd.DataFrame, kind: str, fs: str) -> np.ndarray:
    g = fit_gate(kind, fs, train)
    return g.score(test), g.threshold


def e3_transfer(virat: pd.DataFrame, aau: pd.DataFrame, seq: pd.DataFrame, kinds: List[str]) -> Dict:
    d = judged(aau)
    y = d["label"].to_numpy()
    n_gt, n_fr = int(seq["gt"].sum()), int(seq["frames"].sum())
    yolo = summ(d, d["conf"].to_numpy() >= DEFAULT_CONF, n_gt, n_fr)
    out = {"yolo": yolo, "auroc_conf": ranking_metrics(d["conf"].to_numpy(), y)["auroc"], "gates": {}}
    for kind in kinds:
        for fs in SETS:
            s, thr = run_split(virat, d, kind, fs)
            dep = summ(d, s >= thr, n_gt, n_fr)
            fp_m = fp_at_matched_tp(s, y, yolo["tp"])
            out["gates"][f"{kind}:{fs}"] = {
                "auroc": ranking_metrics(s, y)["auroc"],
                "deployed": dep,
                "fp_change_deployed": dep["fp"] / max(yolo["fp"], 1) - 1,
                "recall_change_deployed": dep["recall"] / max(yolo["recall"], 1e-9) - 1,
                "fp_change_at_yolo_recall": fp_m / max(yolo["fp"], 1) - 1,
            }
    return out


def loio(aau: pd.DataFrame, seq: pd.DataFrame, kinds: List[str], virat: Optional[pd.DataFrame] = None,
         calib_frac: float = 0.0) -> Dict:
    """Leave-one-intersection-out. With `virat`, synthetic data is added to training.
    With calib_frac > 0, the first fraction of each held-out clip's labelled frames is added
    to training and excluded from testing."""
    d = judged(aau)
    sites = sorted(d["site"].unique())
    preds: Dict[str, List[pd.DataFrame]] = {}
    per_clip_rows = []
    for site in sites:
        train = d[d["site"] != site]
        test = d[d["site"] == site]
        test_seq = seq[seq["site"] == site].copy()
        if calib_frac > 0:
            calib_parts, test_parts = [], []
            for name, g in test.groupby("sequence"):
                frames = np.sort(g["frame"].unique())
                cut = frames[int(np.floor(calib_frac * len(frames)))] if len(frames) else 0
                calib_parts.append(g[g["frame"] < cut])
                test_parts.append(g[g["frame"] >= cut])
            calib = pd.concat(calib_parts)
            test = pd.concat(test_parts)
            train = pd.concat([train, calib])
            frac_test = 1.0 - calib_frac
            test_seq["gt"] = (test_seq["gt"] * frac_test).round().astype(int)
            test_seq["frames"] = (test_seq["frames"] * frac_test).round().astype(int)
        if virat is not None:
            common = [c for c in train.columns if c in virat.columns]
            train = pd.concat([train[common], virat[common]])
        retain = default_retention(train)
        conf_thr = retain_threshold(train["conf"].to_numpy(), train["label"].to_numpy(), retain)
        fold = test[["sequence", "site", "label", "conf"]].copy()
        fold["keep_conf"] = fold["conf"].to_numpy() >= conf_thr
        fold["keep_yolo"] = fold["conf"].to_numpy() >= DEFAULT_CONF
        for kind in kinds:
            for fs in SETS:
                s, thr = run_split(train, test, kind, fs)
                fold[f"score_{kind}:{fs}"] = s
                fold[f"keep_{kind}:{fs}"] = s >= thr
        preds.setdefault("all", []).append(fold)
        for name, g in fold.groupby("sequence"):
            row = {"sequence": name, "site": site}
            st = test_seq[test_seq["sequence"] == name].iloc[0]
            row["gt"], row["frames"] = int(st["gt"]), int(st["frames"])
            for col in [c for c in fold.columns if c.startswith("keep_")]:
                y = g["label"].to_numpy()
                row[f"fp|{col[5:]}"] = int(((y == 0) & g[col].to_numpy()).sum())
                row[f"tp|{col[5:]}"] = int(((y == 1) & g[col].to_numpy()).sum())
            per_clip_rows.append(row)
    allp = pd.concat(preds["all"])
    clips = pd.DataFrame(per_clip_rows)
    n_gt, n_fr = int(clips["gt"].sum()), int(clips["frames"].sum())
    y = allp["label"].to_numpy()
    res = {"n_test_frames": n_fr, "n_gt": n_gt, "methods": {}}
    for col in [c for c in allp.columns if c.startswith("keep_")]:
        name = col[5:]
        sm = summ(allp, allp[col].to_numpy(), n_gt, n_fr)
        entry = {**sm}
        if name not in ("yolo", "conf"):
            entry["auroc"] = ranking_metrics(allp[f"score_{name}"].to_numpy(), y)["auroc"]
            lo, hi = bootstrap_ci(clips, "fp|conf", f"fp|{name}")
            entry["fp_change_vs_tuned_conf"] = sm["fp"] / max(int(clips["fp|conf"].sum()), 1) - 1
            entry["fp_change_ci95"] = [lo, hi]
            entry["recall_change_vs_tuned_conf"] = sm["tp"] / max(int(clips["tp|conf"].sum()), 1) - 1
        else:
            entry["auroc"] = ranking_metrics(allp["conf"].to_numpy(), y)["auroc"]
        res["methods"][name] = entry
    # per-site breakdown for the best-by-AUROC gate
    gate_names = [n for n in res["methods"] if n not in ("yolo", "conf")]
    best = max(gate_names, key=lambda n: res["methods"][n]["auroc"])
    res["best_gate"] = best
    site_rows = []
    for site, g in clips.groupby("site"):
        site_rows.append({"site": site, "frames": int(g["frames"].sum()),
                          "fp_conf": int(g["fp|conf"].sum()), "fp_best": int(g[f"fp|{best}"].sum()),
                          "tp_conf": int(g["tp|conf"].sum()), "tp_best": int(g[f"tp|{best}"].sum())})
    res["per_site"] = site_rows
    return res


# ------------------------------------------------------------------ report

def pct(x: float) -> str:
    return f"{100 * x:+.1f}%"


def write_report(path: str, R: Dict) -> None:
    L = ["# Real-footage study: AAU RainSnow (human labels)\n",
         "*Generated by `python -m uaev.real_study`. All numbers are on human-labelled frames, road users "
         "inside each clip's annotated region.*\n"]
    e1 = R["E1"]
    L.append("## E1. What are stock YOLO's false alarms?\n")
    L.append(f"{e1['total_yolo_false_alarms']} false alarms at conf ≥ 0.25. A quality gate can only fix *background* "
             "ones (boxes on nothing); the rest sit on real objects.\n")
    cols = [k for k in next(iter(e1["by_type"].values())) if k.startswith("removed_by_")]
    L.append("| Type | Count | Share | " + " | ".join(c.replace("removed_by_", "removed by ") for c in cols) + " |")
    L.append("|---|---|---|" + "---|" * len(cols))
    for t, r in sorted(e1["by_type"].items(), key=lambda kv: -kv[1]["count"]):
        L.append(f"| {t} | {r['count']} | {100 * r['share']:.1f}% | " + " | ".join(f"{100 * r[c]:.0f}%" for c in cols) + " |")
    L.append("")
    L.append("## E2. Is it the resolution? (deployed v1 gate)\n")
    L.append("| Processing | YOLO FP | Gate FP | FP change | FP change at equal recall | AUROC gate / conf |")
    L.append("|---|---|---|---|---|---|")
    for k, r in R["E2"].items():
        L.append(f"| {k} | {r['yolo']['fp']} | {r['gate']['fp']} | {pct(r['fp_change'])} | "
                 f"{pct(r['fp_change_matched'])} | {r['auroc_gate']:.3f} / {r['auroc_conf']:.3f} |")
    L.append("")
    e3 = R["E3"]
    L.append("## E3. Synthetic VIRAT → real AAU, by evidence set\n")
    L.append(f"Stock YOLO: {e3['yolo']['fp']} false alarms, recall {100 * e3['yolo']['recall']:.1f}%, "
             f"confidence AUROC {e3['auroc_conf']:.3f}.\n")
    L.append("| Gate | Evidence | AUROC | FP change at YOLO's recall | Deployed threshold: FP / recall change |")
    L.append("|---|---|---|---|---|")
    for k, r in e3["gates"].items():
        kind, fs = k.split(":")
        L.append(f"| {kind} | {SET_LABELS[fs]} | {r['auroc']:.3f} | {pct(r['fp_change_at_yolo_recall'])} | "
                 f"{pct(r['fp_change_deployed'])} / {pct(r['recall_change_deployed'])} |")
    L.append("")
    for key, title, desc in [
        ("E4", "E4. Real → real: leave-one-intersection-out", "Train on 6 AAU sites, test on the 7th, all 7 rotations."),
        ("E5", "E5. Mixed: VIRAT synthetic + other AAU sites", "Same folds as E4, with synthetic VIRAT added to training."),
        ("E6", "E6. Site calibration: E4 + first 20% of the new site", "Tested on the remaining 80% of each held-out site."),
    ]:
        r = R[key]
        L.append(f"## {title}\n")
        L.append(f"{desc} {r['n_test_frames']} test frames, {r['n_gt']} labelled road users. The baseline is a confidence "
                 "threshold tuned on the same training data with the same rule. 95% CIs come from a bootstrap over clips.\n")
        L.append("| Method | Recall | Precision | FP / frame | AUROC | FP vs tuned conf (95% CI) | Recall vs tuned conf |")
        L.append("|---|---|---|---|---|---|---|")
        for name, m in sorted(r["methods"].items(), key=lambda kv: (kv[0] not in ("yolo", "conf"), kv[0])):
            label = {"yolo": "stock YOLO (0.25)", "conf": "tuned confidence threshold"}.get(name, name)
            ci = m.get("fp_change_ci95")
            ci_s = f"{pct(m['fp_change_vs_tuned_conf'])} [{pct(ci[0])}, {pct(ci[1])}]" if ci else "-"
            rc = pct(m["recall_change_vs_tuned_conf"]) if "recall_change_vs_tuned_conf" in m else "-"
            L.append(f"| {label} | {100 * m['recall']:.1f}% | {100 * m['precision']:.1f}% | {m['fp_per_frame']:.3f} | "
                     f"{m['auroc']:.3f} | {ci_s} | {rc} |")
        L.append(f"\nBest gate by AUROC: `{r['best_gate']}`. Per held-out site (FP tuned conf → best gate):\n")
        L.append("| Site | Frames | FP conf | FP gate | TP conf | TP gate |")
        L.append("|---|---|---|---|---|---|")
        for s in r["per_site"]:
            L.append(f"| {s['site']} | {s['frames']} | {s['fp_conf']} | {s['fp_best']} | {s['tp_conf']} | {s['tp_best']} |")
        L.append("")
    with open(path, "w") as f:
        f.write("\n".join(L))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aau", default="results/uaev_real/aau_rainsnow_clean")
    ap.add_argument("--aau-1280", default="results/uaev_real/aau_rainsnow_1280")
    ap.add_argument("--virat", default="results/uaev")
    ap.add_argument("--out", default="results/uaev_real")
    ap.add_argument("--kinds", nargs="+", default=["physics_lr", "lr", "physics_gbm"])
    ap.add_argument("--export-gate", default="uaev/assets/gate_real.json",
                    help="fit the recommended real-world gate on ALL AAU data and save it here ('' to skip)")
    a = ap.parse_args(argv)

    aau, seq, meta = load_aau(a.aau)
    virat = pd.read_csv(os.path.join(a.virat, "detections.csv.gz"))
    virat = virat[virat["label"] != -1]
    print(f"AAU candidates {len(aau)}, VIRAT candidates {len(virat)}", flush=True)

    R: Dict = {}
    R["E2"] = e2_resolution({"native 640 px": a.aau, "upscaled 1280 px": a.aau_1280})
    print("E2 done", flush=True)
    R["E3"] = e3_transfer(virat, aau, seq, a.kinds)
    print("E3 done", flush=True)
    R["E4"] = loio(aau, seq, a.kinds)
    print("E4 done", flush=True)
    R["E5"] = loio(aau, seq, ["physics_lr", "physics_gbm"], virat=virat)
    print("E5 done", flush=True)
    R["E6"] = loio(aau, seq, ["physics_lr", "physics_gbm"], calib_frac=0.2)
    print("E6 done", flush=True)

    # E1 uses the deployed v1 trust plus the best LOIO (real->real) scores, attached to the AAU rows
    best = R["E4"]["best_gate"]
    kind, fs = best.split(":")
    d = judged(aau).copy()
    d[f"loio_{best}"] = np.nan
    for site in sorted(d["site"].unique()):
        tr, te = d[d["site"] != site], d[d["site"] == site]
        g = fit_gate(kind, fs, tr)
        d.loc[te.index, f"loio_{best}"] = g.score(te)
        d.loc[te.index, "loio_thr"] = g.threshold
    d["loio_keep"] = d[f"loio_{best}"] >= d["loio_thr"]
    d["loio_margin"] = np.where(d["loio_keep"], 1.0, 0.0)
    R["E1"] = e1_error_anatomy(d, {"v1 gate (synthetic)": ("trust", meta["setup"]["gate_threshold"]),
                                   f"{best} (LOIO)": ("loio_margin", 0.5)})
    print("E1 done", flush=True)

    if a.export_gate:
        g = fit_gate("physics_lr", "invariant", judged(aau))
        g.name = "real_physics_invariant"
        g.save(a.export_gate)
        R["exported_gate"] = {"path": a.export_gate, "features": "invariant", "kind": "physics_lr",
                              "threshold": g.threshold, "trained_on": "all 22 AAU RainSnow clips (human labels)"}
        print(f"exported real-world gate -> {a.export_gate}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "study.json"), "w") as f:
        json.dump(R, f, indent=2)
    write_report(os.path.join(a.out, "STUDY.md"), R)
    print(open(os.path.join(a.out, "STUDY.md")).read())


if __name__ == "__main__":
    main()
