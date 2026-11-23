"""Temporal persistence: a real object tends to be detected in neighbouring
frames at nearly the same place; noise-induced hallucinations flicker."""

from __future__ import annotations

from collections import deque
from typing import Deque, List, Tuple

import numpy as np

from .matching import iou_matrix


class PersistenceTracker:
    def __init__(self, history: int = 4, iou_thr: float = 0.3):
        self.history = history
        self.iou_thr = iou_thr
        self._frames: Deque[Tuple[np.ndarray, np.ndarray]] = deque(maxlen=history)

    def reset(self) -> None:
        self._frames.clear()

    def score(self, boxes: np.ndarray, classes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Returns (persistence, mean_best_iou) per box using the frames seen so far.

        persistence = fraction of the last `history` frames that contain a same-class
        box with IoU >= iou_thr. With no history yet, it returns 0.5 (unknown).
        """
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        classes = np.asarray(classes).reshape(-1)
        n = len(boxes)
        if not self._frames:
            return np.full(n, 0.5, np.float32), np.full(n, 0.5, np.float32)
        hits = np.zeros(n, np.float32)
        best = np.zeros(n, np.float32)
        for pb, pc in self._frames:
            if len(pb) == 0 or n == 0:
                continue
            m = iou_matrix(boxes, pb)
            m = np.where(classes[:, None] == pc[None, :], m, 0.0)
            mx = m.max(axis=1)
            hits += (mx >= self.iou_thr).astype(np.float32)
            best += mx
        k = float(len(self._frames))
        return hits / k, best / k

    def update(self, boxes: np.ndarray, classes: np.ndarray) -> None:
        self._frames.append((np.asarray(boxes, np.float32).reshape(-1, 4).copy(),
                             np.asarray(classes).reshape(-1).copy()))

    def step(self, boxes, classes) -> Tuple[np.ndarray, np.ndarray]:
        out = self.score(boxes, classes)
        self.update(boxes, classes)
        return out


def batch_persistence(frames: List[Tuple[np.ndarray, np.ndarray]], history: int = 4) -> List[Tuple[np.ndarray, np.ndarray]]:
    tr = PersistenceTracker(history=history)
    return [tr.step(b, c) for b, c in frames]
