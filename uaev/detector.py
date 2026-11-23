"""Thin YOLO wrapper. No synthetic fallback: if the model can't load, it raises."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


@dataclass
class Detection:
    bbox: np.ndarray  # [x1, y1, x2, y2] in pixels
    conf: float
    cls: int
    name: str
    extra: dict = field(default_factory=dict)


def pick_device(device: Optional[str] = None) -> str:
    if device:
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class YoloDetector:
    def __init__(self, weights: str = "weights/yolo11n.pt", imgsz: int = 640,
                 conf: float = 0.10, iou: float = 0.5, device: Optional[str] = None):
        try:
            from ultralytics import YOLO
        except ImportError as e:  # pragma: no cover
            raise ImportError("ultralytics is required: pip install ultralytics") from e
        self.model = YOLO(weights)
        self.names = self.model.names
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.device = pick_device(device)
        self.last_latency_ms = 0.0

    def __call__(self, frame_bgr: np.ndarray) -> List[Detection]:
        t0 = time.perf_counter()
        res = self.model.predict(frame_bgr, imgsz=self.imgsz, conf=self.conf, iou=self.iou,
                                 device=self.device, verbose=False)[0]
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        boxes = res.boxes
        if boxes is None or len(boxes) == 0:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        return [Detection(bbox=xyxy[i].astype(np.float32), conf=float(confs[i]), cls=int(clss[i]),
                          name=self.names[int(clss[i])]) for i in range(len(confs))]
