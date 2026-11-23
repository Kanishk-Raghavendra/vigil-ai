"""Per-camera stream state: everything the gate's evidence needs from past frames.

One `StreamState` per camera stream. It is shared by the experiment extractors, the
real-footage evaluator and the live wrapper, so features are computed identically
everywhere.

  * PersistenceTracker - same-class box at this place in recent frames?
  * TrackFeaturizer    - IoU tracks: age, hit rate, confidence mean/std
  * CameraBaseline     - frame quality relative to THIS camera's recent median, so
                         features mean "worse than usual for this camera" rather than
                         absolute values that differ between camera models
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Tuple

import numpy as np

from .detector import Detection
from .features import detection_features
from .matching import iou_matrix
from .quality import FrameQuality, frame_quality, to_gray
from .temporal import PersistenceTracker
from .tracking import TrackFeaturizer


class CameraBaseline:
    """Rolling median of frame-quality statistics (default: last 300 frames = 30 s at 10 fps)."""

    KEYS = ("lap", "noise", "bright", "contrast", "block")

    def __init__(self, window: int = 300):
        self.hist: Dict[str, Deque[float]] = {k: deque(maxlen=window) for k in self.KEYS}

    @staticmethod
    def _values(fq: FrameQuality) -> Dict[str, float]:
        return {"lap": float(np.log1p(fq.lap_var)), "noise": fq.noise / 50.0, "bright": fq.brightness / 255.0,
                "contrast": fq.contrast / 255.0, "block": fq.blockiness}

    def step(self, fq: FrameQuality) -> Dict[str, float]:
        v = self._values(fq)
        out = {}
        for k in self.KEYS:
            self.hist[k].append(v[k])
            out[f"cam_{k}"] = v[k] - float(np.median(self.hist[k]))
        return out


class StreamState:
    def __init__(self, history: int = 4, baseline_window: int = 300):
        self.persist = PersistenceTracker(history=history)
        self.tracks = TrackFeaturizer()
        self.cam = CameraBaseline(baseline_window)

    def reset_tracks(self) -> None:
        """Call at a cut in the footage. The camera baseline is kept (same camera)."""
        self.persist.reset()
        self.tracks.reset()

    def step(self, img: np.ndarray, dets: List[Detection]) -> Tuple[List[Dict[str, float]], FrameQuality]:
        fq = frame_quality(img)
        gray = to_gray(img)
        boxes = np.array([d.bbox for d in dets], np.float32).reshape(-1, 4)
        cls = np.array([d.cls for d in dets], int)
        conf = np.array([d.conf for d in dets], np.float32)
        persist, piou = self.persist.step(boxes, cls)
        trk = self.tracks.step(boxes, cls, conf)
        cam = self.cam.step(fq)
        md = metadetect_features(boxes, img.shape[1], img.shape[0])
        rows = [detection_features(gray, d, fq, persist[i], piou[i], extra={**trk[i], **cam, **md[i]})
                for i, d in enumerate(dets)]
        return rows, fq


def metadetect_features(boxes: np.ndarray, W: int, H: int) -> List[Dict[str, float]]:
    """Post-NMS analogue of MetaDetect's box-level metrics (Schubert et al., 2021): position, size,
    and how crowded each box is by other detections. (MetaDetect also uses the pre-NMS candidate
    cluster, which Ultralytics doesn't expose; overlap with surviving neighbours is the stand-in.)"""
    n = len(boxes)
    if n == 0:
        return []
    ious = iou_matrix(boxes, boxes)
    np.fill_diagonal(ious, 0.0)
    out = []
    for i, b in enumerate(boxes):
        out.append({
            "md_cx": float((b[0] + b[2]) / 2 / W), "md_cy": float((b[1] + b[3]) / 2 / H),
            "md_w": float((b[2] - b[0]) / W), "md_h": float((b[3] - b[1]) / H),
            "md_max_iou": float(ious[i].max()) if n > 1 else 0.0,
            "md_n_overlap": float((ious[i] > 0.1).sum()),
        })
    return out
