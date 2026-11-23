"""Side-by-side demo video: stock YOLO alerts (left) vs the uncertainty-aware wrapper (right).

Left : every YOLO11n detection with conf >= 0.25, which is what would raise an alert today.
Right: green  = kept by the wrapper (with trust score)
       red    = suppressed, labelled with the main reason (e.g. "noisy object region")

Usage:
  python -m uaev.demo --video data/VIRAT_S_050201_05_000890_000944.mp4 \
      --corruption rain --severity 3 --out results/uaev/demo_rain.mp4
"""

from __future__ import annotations

import argparse
import os

import cv2
import numpy as np

from .degrade import apply_corruption
from .detector import YoloDetector
from .extract import stable_seed
from .gate import LearnedGate
from .wrapper import UncertaintyAwareDetector

GREEN, RED, WHITE, GREY = (60, 200, 60), (40, 40, 230), (255, 255, 255), (170, 170, 170)


def _box(img, b, color, text=None, thick=2):
    x1, y1, x2, y2 = [int(v) for v in b]
    cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
    if text:
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, text, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)


def _hud(img, lines):
    w = max(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0] for ln in lines) + 24
    h = 28 * len(lines) + 14
    roi = img[0:h, 0:w]
    img[0:h, 0:w] = (roi * 0.35).astype(img.dtype)  # dark translucent panel
    y = 30
    for ln in lines:
        cv2.putText(img, ln, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, WHITE, 2, cv2.LINE_AA)
        y += 28


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--corruption", default="clean")
    ap.add_argument("--severity", type=int, default=3)
    ap.add_argument("--gate", default="uaev/assets/gate_full.json")
    ap.add_argument("--weights", default="weights/yolo11n.pt")
    ap.add_argument("--out", default="results/uaev/demo.mp4")
    ap.add_argument("--start", type=int, default=0, help="first frame index")
    ap.add_argument("--frames", type=int, default=150, help="number of output frames")
    ap.add_argument("--stride", type=int, default=3, help="must match training stride (3 -> 10 fps)")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    gate = LearnedGate.load(args.gate)
    uaev = UncertaintyAwareDetector(gate, YoloDetector(args.weights, conf=0.10, device=args.device))
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise FileNotFoundError(args.video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
    vname = os.path.splitext(os.path.basename(args.video))[0]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    writer = None
    totals = {"yolo": 0, "uaev": 0}
    idx = args.start
    for n in range(args.frames):
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frame = cv2.resize(frame, (args.width, int(round(h * args.width / w))), interpolation=cv2.INTER_AREA)
        img = apply_corruption(frame, args.corruption, args.severity, seed=stable_seed(vname, idx, args.corruption, args.severity))
        res = uaev.process(img)

        left, right = img.copy(), img.copy()
        yolo_alerts = [g for g in res.detections if g.det.conf >= 0.25]
        for g in yolo_alerts:
            _box(left, g.det.bbox, RED, f"{g.det.name} {g.det.conf:.2f}")
        for g in res.detections:
            if g.kept:
                _box(right, g.det.bbox, GREEN, f"{g.det.name} {g.trust:.2f}")
            elif g.det.conf >= 0.25:  # only show suppressions of would-be alerts
                _box(right, g.det.bbox, RED, f"x {g.det.name}: {g.reasons[0] if g.reasons else 'low trust'}", 1)
        totals["yolo"] += len(yolo_alerts)
        totals["uaev"] += len(res.kept)
        cond = "clean" if args.corruption == "clean" else f"{args.corruption} sev {args.severity}"
        _hud(left, [f"STOCK YOLO11n  |  {cond}", f"alerts this frame: {len(yolo_alerts)}",
                    f"detector: {res.detector_ms:.0f} ms"])
        q = res.frame_quality
        _hud(right, [f"UNCERTAINTY-AWARE WRAPPER", f"alerts this frame: {len(res.kept)}",
                     f"wrapper overhead: {res.wrapper_ms:.1f} ms",
                     f"sharp {q['lap_var']:.0f}  noise {q['noise']:.1f}  bright {q['brightness']:.0f}"])
        panel = np.hstack([left, right])
        scale = 0.75  # keep output a manageable size; dims must be even for mp4
        panel = cv2.resize(panel, (int(panel.shape[1] * scale) // 2 * 2, int(panel.shape[0] * scale) // 2 * 2))
        if writer is None:
            writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), 10, (panel.shape[1], panel.shape[0]))
        writer.write(panel)
        for _ in range(args.stride - 1):
            cap.grab()
        idx += args.stride
    if writer is not None:
        writer.release()
    cap.release()
    print(f"wrote {args.out}  |  total alerts: stock YOLO {totals['yolo']}  vs  wrapper {totals['uaev']}")


if __name__ == "__main__":
    main()
