"""The deployable wrapper: YOLO -> evidence features -> learned gate -> alerts."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .detector import Detection, YoloDetector
from .features import FEATURE_LABELS
from .gate import LearnedGate
from .stream import StreamState


@dataclass
class GatedDetection:
    det: Detection
    trust: float
    kept: bool
    reasons: List[str]


@dataclass
class FrameResult:
    detections: List[GatedDetection]
    frame_quality: dict
    detector_ms: float
    wrapper_ms: float

    @property
    def kept(self) -> List[GatedDetection]:
        return [d for d in self.detections if d.kept]


class UncertaintyAwareDetector:
    def __init__(self, gate: LearnedGate, detector: Optional[YoloDetector] = None,
                 base_conf: float = 0.10, history: int = 4):
        self.gate = gate
        self.detector = detector or YoloDetector(conf=base_conf)
        self.state = StreamState(history=history)

    def reset(self) -> None:
        self.state.reset_tracks()

    def process(self, frame: np.ndarray) -> FrameResult:
        dets = self.detector(frame)
        t0 = time.perf_counter()
        rows, fq = self.state.step(frame, dets)
        out: List[GatedDetection] = []
        if dets:
            X = np.array([[r[f] for f in self.gate.features] for r in rows])
            scores = self.gate.score_matrix(X)
            for i, d in enumerate(dets):
                kept = bool(scores[i] >= self.gate.threshold)
                reasons = [] if kept else [FEATURE_LABELS.get(f, f) for f in self.gate.explain(X[i])]
                out.append(GatedDetection(det=d, trust=float(scores[i]), kept=kept, reasons=reasons))
        wrapper_ms = (time.perf_counter() - t0) * 1000.0
        return FrameResult(detections=out, frame_quality=fq.__dict__, detector_ms=self.detector.last_latency_ms,
                           wrapper_ms=wrapper_ms)
