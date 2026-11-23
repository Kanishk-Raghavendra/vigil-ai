"""Evaluate stock YOLO vs the deployed gate on HUMAN-labelled footage.

The gate is used exactly as deployed (trained on the synthetic VIRAT experiment; its
threshold fixed there). Nothing is tuned on this data, so the result is a clean
synthetic -> real transfer test.

Examples:
  python -m uaev.real_eval mot  --root data/MOT17/train --seqs MOT17-02-FRCNN MOT17-04-FRCNN
  python -m uaev.real_eval coco --images data/aau/Egensevej-1 --ann data/aau/Egensevej-1.json --tag weather=rain
  python -m uaev.real_eval yolo --images data/tsbow/images --labels data/tsbow/labels --classes data/tsbow/classes.txt

Optional synthetic degradation on top of real footage: --corruption fog --severity 3
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pandas as pd

from .datasets import FrameGT, Sequence, label_frame, load_coco, load_mot, load_yolo
from .degrade import apply_corruption
from .detector import YoloDetector
from .evaluate import DEFAULT_CONF, ranking_metrics
from .extract import stable_seed
from .gate import LearnedGate
from .matching import iou_matrix
from .quality import to_gray
from .stream import StreamState


# Classes that cannot plausibly appear in road-traffic CCTV. Datasets that only label road users
# can't judge them, so they are reported separately as "obvious hallucinations".
IMPLAUSIBLE = {"boat", "airplane", "train", "elephant", "bear", "zebra", "giraffe", "cow", "sheep", "horse"}


def _resize(img: np.ndarray, width: int):
    h, w = img.shape[:2]
    if not width or w == width:
        return img, 1.0
    s = width / w
    return cv2.resize(img, (width, int(round(h * s))), interpolation=cv2.INTER_AREA), s


def _score(img: np.ndarray, detector: YoloDetector, gate: LearnedGate, state: StreamState):
    dets = detector(img)
    boxes = np.array([d.bbox for d in dets], np.float32).reshape(-1, 4)
    cls = np.array([d.cls for d in dets], int)
    conf = np.array([d.conf for d in dets], np.float32)
    feats, _ = state.step(img, dets)
    trust = gate.score_matrix(np.array([[f[k] for k in gate.features] for f in feats])) if dets else np.zeros(0)
    return dets, boxes, cls, conf, trust, feats


_MERGE = {2: 2, 5: 2, 7: 2, 1: 1, 3: 1}  # COCO car/bus/truck -> 2 (vehicle); bicycle/motorcycle -> 1


def merge_classes(cls) -> np.ndarray:
    cls = np.asarray(cls, int).reshape(-1)
    return np.array([_MERGE.get(int(c), int(c)) for c in cls], int)


def fp_types(labels: np.ndarray, boxes: np.ndarray, cls: np.ndarray, gt_boxes: np.ndarray,
             gt_cls: np.ndarray) -> List[str]:
    """Why is each false positive false?
    duplicate   - overlaps a same-class object that another box already matched
    wrong_class - sits on a real object (IoU >= 0.5) but with the wrong class
    poor_box    - partly on a real object (0.1 <= IoU < 0.5): a localisation error
    background  - on nothing (IoU < 0.1): a genuine hallucination"""
    out = []
    ious = iou_matrix(boxes, gt_boxes) if len(gt_boxes) else np.zeros((len(boxes), 0))
    for i, lab in enumerate(labels):
        if lab != 0:
            out.append("")
            continue
        row = ious[i] if ious.shape[1] else np.zeros(1)
        any_iou = float(row.max())
        same = float(np.where(gt_cls == cls[i], ious[i], 0).max()) if ious.shape[1] else 0.0
        out.append("duplicate" if same >= 0.5 else "wrong_class" if any_iou >= 0.5
                   else "poor_box" if any_iou >= 0.1 else "background")
    return out


def _rows(seq: Sequence, fi: int, fr: FrameGT, scale: float, out, img,
          roi: Optional[np.ndarray] = None) -> List[dict]:
    dets, boxes, cls, conf, trust, feats = out
    gt_scaled = FrameGT(fr.image, fr.boxes * scale, fr.classes, fr.ign_boxes * scale, fr.ign_classes)
    labels = label_frame(gt_scaled, boxes, cls, conf, seq.classes)
    cx = cy = None
    if roi is not None and len(boxes):
        # detections centred outside the dataset's annotated region can't be judged
        H, W = roi.shape
        cx = np.clip(((boxes[:, 0] + boxes[:, 2]) / 2).astype(int), 0, W - 1)
        cy = np.clip(((boxes[:, 1] + boxes[:, 3]) / 2).astype(int), 0, H - 1)
        labels[~roi[cy, cx]] = -1
    # class-merged variant: car/bus/truck -> vehicle, bicycle/motorbike -> two-wheeler. Many CCTV
    # alert rules don't care about car vs truck, so a right-object-wrong-subclass box isn't a false alarm there.
    mcls = merge_classes(cls)
    gt_m = FrameGT(fr.image, gt_scaled.boxes, merge_classes(gt_scaled.classes), gt_scaled.ign_boxes,
                   np.where(gt_scaled.ign_classes < 0, -1, merge_classes(gt_scaled.ign_classes)))
    labels_m = label_frame(gt_m, boxes, mcls, conf, {int(c) for c in merge_classes(np.array(sorted(seq.classes)))})
    if roi is not None and len(boxes):
        labels_m[~roi[cy, cx]] = -1
    kinds = fp_types(labels, boxes, cls, gt_scaled.boxes, gt_scaled.classes)
    bright = float(to_gray(img).mean())
    return [{"sequence": seq.name, "frame": fi, "name": d.name, "cls": d.cls, "trust": float(trust[i]),
             "label": int(labels[i]), "label_merged": int(labels_m[i]), "fp_type": kinds[i],
             "implausible": d.name in IMPLAUSIBLE,
             "brightness": bright, **feats[i], **seq.tags}
            for i, d in enumerate(dets)]


def run_sequence(seq: Sequence, detector: YoloDetector, gate: LearnedGate, stride: int, width: int,
                 corruption: str, severity: int, max_frames: int) -> tuple[pd.DataFrame, int, int]:
    """Image-sequence mode: every (strided) labelled frame is processed in order."""
    state = StreamState(history=4)
    rows, n_gt, n_frames = [], 0, 0
    for fi, fr in enumerate(seq.frames[::stride][:max_frames]):
        img = cv2.imread(fr.image)
        if img is None:
            continue
        img, scale = _resize(img, width)
        img = apply_corruption(img, corruption, severity, seed=stable_seed(seq.name, fi, corruption, severity))
        out = _score(img, detector, gate, state)
        rows += _rows(seq, fi, fr, scale, out, img)
        n_gt += len(fr.boxes)
        n_frames += 1
    return pd.DataFrame(rows), n_gt, n_frames


_FRAME_RE = re.compile(r"^(?P<stem>.+?)-(?P<n>\d+)\.(png|jpg|jpeg)$", re.I)


def video_for_frame(image_path: str, offset: int) -> Optional[Tuple[str, int]]:
    """'<dir>/cam1-00055.png' -> ('<dir>/cam1.mkv', 55 + offset) if that video exists."""
    p = Path(image_path)
    m = _FRAME_RE.match(p.name)
    if not m:
        return None
    for ext in (".mkv", ".mp4", ".avi"):
        v = p.parent / (m.group("stem") + ext)
        if v.exists():
            return str(v), int(m.group("n")) + offset
    return None


def _load_roi(video_path: str) -> Optional[np.ndarray]:
    """Evaluation-region mask '<clip-dir>-mask.png' next to the clip folder (AAU RainSnow layout)."""
    d = Path(video_path).parent
    mp = d.parent / f"{d.name}-mask.png"
    if not mp.exists():
        return None
    m = cv2.imread(str(mp), cv2.IMREAD_UNCHANGED)
    if m is None:
        return None
    return (m[..., 0] if m.ndim == 3 else m) > 0


def run_video_context(seq: Sequence, detector: YoloDetector, gate: LearnedGate, vstride: int, context: int,
                      width: int, corruption: str, severity: int, offset: int) -> tuple[pd.DataFrame, int, int]:
    """Annotated frames are sparse, but the source video exists: decode it once and run the
    full wrapper on the `context` frames (every `vstride`) before each annotated frame, so the
    temporal-persistence cue has real history. Only annotated frames are scored."""
    by_video: Dict[str, List[Tuple[int, FrameGT]]] = {}
    for fr in seq.frames:
        vf = video_for_frame(fr.image, offset)
        if vf:
            by_video.setdefault(vf[0], []).append((vf[1], fr))
    rows, n_gt, n_frames = [], 0, 0
    for vpath, targets in by_video.items():
        targets.sort(key=lambda t: t[0])
        need: Dict[int, Optional[FrameGT]] = {}
        for idx, fr in targets:
            for k in range(context, 0, -1):
                need.setdefault(idx - k * vstride, None)
            need[idx] = fr
        cap = cv2.VideoCapture(vpath)
        state = StreamState(history=4)
        roi = _load_roi(vpath)
        roi_scaled = None
        last_target = None
        pos = 0
        name = Path(vpath).parent.name
        sub = Sequence(name=name, frames=[], classes=seq.classes, tags={**seq.tags, "sequence": name})
        for idx in sorted(i for i in need if i >= 0):
            while pos < idx:  # skip quickly to the next needed frame
                if not cap.grab():
                    break
                pos += 1
            ok, img = cap.read()
            pos += 1
            if not ok:
                break
            # a gap longer than the context window means a new, unrelated clip segment
            if last_target is not None and idx - last_target > context * vstride:
                state.reset_tracks()
            last_target = idx
            img, scale = _resize(img, width)
            img = apply_corruption(img, corruption, severity, seed=stable_seed(name, idx, corruption, severity))
            out = _score(img, detector, gate, state)
            fr = need[idx]
            if fr is not None:
                if roi is not None and (roi_scaled is None or roi_scaled.shape != img.shape[:2]):
                    roi_scaled = cv2.resize(roi.astype(np.uint8), (img.shape[1], img.shape[0]),
                                            interpolation=cv2.INTER_NEAREST).astype(bool)
                rows += _rows(sub, idx, fr, scale, out, img, roi=roi_scaled)
                n_gt += len(fr.boxes)
                n_frames += 1
        cap.release()
        print(f"  [{name}] {len(targets)} annotated frames, ROI mask: {'yes' if roi is not None else 'no'}", flush=True)
    return pd.DataFrame(rows), n_gt, n_frames


def summarize(df: pd.DataFrame, keep: np.ndarray, n_gt: int, n_frames: int) -> Dict[str, float]:
    y = df["label"].to_numpy()
    tp = int(((y == 1) & keep).sum())
    fp = int(((y == 0) & keep).sum())
    return {"tp": tp, "fp": fp, "recall": tp / max(n_gt, 1), "precision": tp / max(tp + fp, 1),
            "fp_per_frame": fp / max(n_frames, 1)}


def _per_sequence(df: pd.DataFrame, stats: Dict[str, Dict[str, int]], thr: float) -> List[dict]:
    out = []
    for name, st in stats.items():
        g = df[df["sequence"] == name]
        if g.empty:
            continue
        yk = (g["conf"] >= DEFAULT_CONF).to_numpy()
        gk = (g["trust"] >= thr).to_numpy()
        out.append({"sequence": name, "frames": st["frames"], "gt": st["gt"],
                    "brightness": round(float(g["brightness"].mean()), 1),
                    **{f"yolo_{k}": v for k, v in summarize(g, yk, st["gt"], st["frames"]).items()},
                    **{f"gate_{k}": v for k, v in summarize(g, gk, st["gt"], st["frames"]).items()}})
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="fmt", required=True)
    m = sub.add_parser("mot")
    m.add_argument("--root", required=True)
    m.add_argument("--seqs", nargs="*")
    y = sub.add_parser("yolo")
    y.add_argument("--images", required=True)
    y.add_argument("--labels", required=True)
    y.add_argument("--classes", required=True)
    c = sub.add_parser("coco")
    c.add_argument("--images", required=True)
    c.add_argument("--ann", required=True)
    c.add_argument("--video-context", action="store_true",
                   help="annotated frames are sparse stills cut from videos next to them (e.g. AAU RainSnow)")
    c.add_argument("--context", type=int, default=4, help="history frames before each annotated frame")
    c.add_argument("--vstride", type=int, default=2, help="video frame step for history (20 fps / 2 = 10 fps)")
    c.add_argument("--frame-offset", type=int, default=-1, help="video index = number in file name + offset")
    for p in (m, y, c):
        p.add_argument("--gate", default="uaev/assets/gate_full.json")
        p.add_argument("--weights", default="weights/yolo11n.pt")
        p.add_argument("--stride", type=int, default=3, help="frame step; 0 = auto (~10 fps from seqinfo)")
        p.add_argument("--width", type=int, default=1280, help="processing width; 0 = native resolution")
        p.add_argument("--max-frames", type=int, default=300, help="per sequence, after stride")
        p.add_argument("--corruption", default="clean")
        p.add_argument("--severity", type=int, default=3)
        p.add_argument("--tag", action="append", default=[], help="key=value added to every row, e.g. weather=rain")
        p.add_argument("--name", default=None, help="output file stem")
        p.add_argument("--out", default="results/uaev_real")
    a = ap.parse_args(argv)

    if a.fmt == "mot":
        seqs = load_mot(a.root, a.seqs)
    elif a.fmt == "yolo":
        seqs = load_yolo(a.images, a.labels, a.classes)
    else:
        seqs = load_coco(a.images, a.ann)
    tags = dict(t.split("=", 1) for t in a.tag)
    for s in seqs:
        s.tags.update(tags)

    gate = LearnedGate.load(a.gate)
    det = YoloDetector(a.weights, conf=0.10)
    parts: List[pd.DataFrame] = []
    stats: Dict[str, Dict[str, int]] = {}
    for s in seqs:
        if a.fmt == "coco" and a.video_context:
            df_s, _, _ = run_video_context(s, det, gate, a.vstride, a.context, a.width, a.corruption,
                                           a.severity, a.frame_offset)
            for name, fr_gts in _gt_counts(s, a.frame_offset).items():
                stats[name] = fr_gts
        else:
            stride = a.stride
            if stride <= 0:  # auto: sample every sequence at ~10 fps, the rate the gates are trained at
                stride = max(1, round(float(s.tags.get("fps", 30)) / 10))
            df_s, n_gt, n_fr = run_sequence(s, det, gate, stride, a.width, a.corruption, a.severity, a.max_frames)
            stats[s.name] = {"gt": n_gt, "frames": n_fr}
        if len(df_s):
            parts.append(df_s)
        print(f"[{s.name}] candidates={len(df_s)}", flush=True)
    if not parts:
        raise SystemExit("no detections were evaluated; check paths / class mapping")

    df_all = pd.concat(parts)
    totals_gt = sum(v["gt"] for v in stats.values())
    totals_frames = sum(v["frames"] for v in stats.values())

    # obvious hallucinations: classes impossible in road scenes (unlabelled by the dataset, so
    # they are excluded from TP/FP below and reported here on their own)
    imp = df_all[df_all["implausible"]]
    implausible = {"stock_yolo_alerts": int((imp["conf"] >= DEFAULT_CONF).sum()),
                   "gate_kept": int((imp["trust"] >= gate.threshold).sum()),
                   "by_class": imp[imp["conf"] >= DEFAULT_CONF]["name"].value_counts().to_dict()}

    df = df_all[df_all["label"] != -1]
    yk = (df["conf"] >= DEFAULT_CONF).to_numpy()
    gk = (df["trust"] >= gate.threshold).to_numpy()
    # matched-recall comparison: confidence threshold that keeps as many TPs as the gate
    tp_scores = np.sort(df.loc[df["label"] == 1, "conf"].to_numpy())[::-1]
    n_tp_gate = int(((df["label"] == 1).to_numpy() & gk).sum())
    conf_thr = float(tp_scores[n_tp_gate - 1]) if 0 < n_tp_gate <= len(tp_scores) else DEFAULT_CONF
    ck = (df["conf"] >= conf_thr).to_numpy()
    y = df["label"].to_numpy()
    out = {
        "setup": {"format": a.fmt, "sequences": sorted(stats), "frames": totals_frames, "gt_boxes": totals_gt,
                  "video_context": bool(getattr(a, "video_context", False)),
                  "corruption": a.corruption, "severity": a.severity if a.corruption != "clean" else 0,
                  "gate": gate.name, "gate_threshold": gate.threshold, "tags": tags,
                  "detector": os.path.basename(a.weights), "stride": a.stride, "width": a.width},
        "stock_yolo_conf_0.25": summarize(df, yk, totals_gt, totals_frames),
        "gate_deployed_threshold": summarize(df, gk, totals_gt, totals_frames),
        "yolo_conf_matched_to_gate_recall": {"threshold": conf_thr, **summarize(df, ck, totals_gt, totals_frames)},
        # AUROC is undefined if every candidate has the same label
        "ranking": ({"yolo_conf": ranking_metrics(df["conf"].to_numpy(), y),
                     "gate_trust": ranking_metrics(df["trust"].to_numpy(), y)}
                    if len(np.unique(y)) == 2 else None),
        "implausible_classes": implausible,
        "per_sequence": _per_sequence(df, stats, gate.threshold),
    }
    os.makedirs(a.out, exist_ok=True)
    stem = a.name or f"{a.fmt}_{a.corruption}{'' if a.corruption == 'clean' else a.severity}"
    with open(os.path.join(a.out, f"{stem}.json"), "w") as f:
        json.dump(out, f, indent=2)
    df_all.to_csv(os.path.join(a.out, f"{stem}_detections.csv.gz"), index=False)
    print(json.dumps({k: v for k, v in out.items() if k != "per_sequence"}, indent=2))


def _gt_counts(seq: Sequence, offset: int) -> Dict[str, Dict[str, int]]:
    """GT box and frame counts per source video (only frames whose video exists)."""
    out: Dict[str, Dict[str, int]] = {}
    for fr in seq.frames:
        vf = video_for_frame(fr.image, offset)
        if not vf:
            continue
        name = Path(vf[0]).parent.name
        d = out.setdefault(name, {"gt": 0, "frames": 0})
        d["gt"] += len(fr.boxes)
        d["frames"] += 1
    return out


if __name__ == "__main__":
    main()
