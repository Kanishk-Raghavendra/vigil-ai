"""Stage 1 of the experiment: build the labelled detection table.

For every sampled frame of every video:
  1. A large reference model (YOLO11x, 1280px) runs on the CLEAN frame -> pseudo ground truth.
     Boxes with conf >= gt_conf are ground truth; gt_low <= conf < gt_conf are "ignore"
     (ambiguous objects that shouldn't count against anyone).
  2. For each condition (clean + corruption x severity) the frame is degraded and the
     edge model (YOLO11n, 640px) runs on it.
  3. Each edge detection is labelled TP / FP / IGNORE against the clean-frame ground truth,
     and its evidence features are recorded.

Usage:
  python -m uaev.extract --videos data/VIRAT_*.mp4 --out results/uaev
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from typing import Iterator, List, Tuple

import cv2
import numpy as np
import pandas as pd

from .degrade import CORRUPTIONS, apply_corruption
from .detector import YoloDetector
from .matching import label_detections
from .stream import StreamState


def sample_segments(path: str, n_segments: int, seg_len: int, stride: int,
                    width: int) -> Iterator[Tuple[int, int, np.ndarray]]:
    """Yields (segment_id, frame_idx, frame) for n evenly spaced contiguous segments."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    span = seg_len * stride
    starts = np.linspace(0, max(0, total - span - 1), n_segments).astype(int)
    for seg, start in enumerate(starts):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        idx = int(start)
        for k in range(seg_len):
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            if w != width:
                frame = cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)
            yield seg, idx, frame
            for _ in range(stride - 1):
                cap.grab()
            idx += stride
    cap.release()


def stable_seed(*parts) -> int:
    return int(hashlib.md5("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def conditions(severities: List[int]) -> List[Tuple[str, int]]:
    out = [("clean", 0)]
    for c in CORRUPTIONS:
        for s in severities:
            out.append((c, s))
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", nargs="+", required=True)
    ap.add_argument("--out", default="results/uaev")
    ap.add_argument("--segments", type=int, default=6)
    ap.add_argument("--seg-len", type=int, default=30)
    ap.add_argument("--stride", type=int, default=3, help="frame stride (30fps / 3 = 10fps)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--severities", type=int, nargs="+", default=[1, 3, 5])
    ap.add_argument("--teacher", default="weights/yolo11x.pt")
    ap.add_argument("--student", default="weights/yolo11n.pt")
    ap.add_argument("--gt-conf", type=float, default=0.40)
    ap.add_argument("--gt-low", type=float, default=0.15)
    ap.add_argument("--cand-conf", type=float, default=0.10)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    teacher = YoloDetector(args.teacher, imgsz=1280, conf=args.gt_low, device=args.device)
    student = YoloDetector(args.student, imgsz=640, conf=args.cand_conf, device=args.device)
    conds = conditions(args.severities)

    det_rows, frame_rows = [], []
    t_start = time.time()
    for vpath in args.videos:
        vname = os.path.splitext(os.path.basename(vpath))[0]
        frames = list(sample_segments(vpath, args.segments, args.seg_len, args.stride, args.width))
        print(f"[{vname}] {len(frames)} frames sampled; running reference model...", flush=True)
        gts = []
        for seg, fidx, frame in frames:
            t = teacher(frame)
            boxes = np.array([d.bbox for d in t], np.float32).reshape(-1, 4)
            cls = np.array([d.cls for d in t], int)
            conf = np.array([d.conf for d in t], np.float32)
            g = conf >= args.gt_conf
            gts.append((boxes[g], cls[g], boxes[~g], cls[~g]))

        for cname, sev in conds:
            state = StreamState(history=4)  # one camera stream per (video, condition)
            last_seg = None
            for (seg, fidx, frame), (gb, gc, ib, ic) in zip(frames, gts):
                if seg != last_seg:
                    state.reset_tracks()  # cut between segments; camera baseline is kept
                    last_seg = seg
                img = apply_corruption(frame, cname, sev, seed=stable_seed(vname, fidx, cname, sev))
                dets = student(img)
                t0 = time.perf_counter()
                feats, _ = state.step(img, dets)
                boxes = np.array([d.bbox for d in dets], np.float32).reshape(-1, 4)
                cls = np.array([d.cls for d in dets], int)
                conf = np.array([d.conf for d in dets], np.float32)
                labels = label_detections(boxes, cls, conf, gb, gc, ib, ic, iou_thr=0.5)
                feat_ms = (time.perf_counter() - t0) * 1000.0
                frame_rows.append({"video": vname, "seg": seg, "frame": fidx, "corruption": cname,
                                   "severity": sev, "num_gt": len(gb), "num_dets": len(dets),
                                   "detector_ms": student.last_latency_ms, "feature_ms": feat_ms})
                for i, d in enumerate(dets):
                    row = {"video": vname, "seg": seg, "frame": fidx, "corruption": cname, "severity": sev,
                           "cls": d.cls, "name": d.name, "x1": d.bbox[0], "y1": d.bbox[1],
                           "x2": d.bbox[2], "y2": d.bbox[3], "label": int(labels[i])}
                    row.update(feats[i])
                    det_rows.append(row)
            print(f"  {vname} {cname:15s} s{sev}  dets so far={len(det_rows):7d}  "
                  f"elapsed={time.time() - t_start:6.0f}s", flush=True)

    dets_df = pd.DataFrame(det_rows)
    frames_df = pd.DataFrame(frame_rows)
    dets_df.to_csv(os.path.join(args.out, "detections.csv.gz"), index=False)
    frames_df.to_csv(os.path.join(args.out, "frames.csv.gz"), index=False)
    with open(os.path.join(args.out, "extract_config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    print(f"done: {len(dets_df)} detections, {len(frames_df)} frame-conditions -> {args.out}")


if __name__ == "__main__":
    main()
