"""Lightweight IoU tracker that turns each detection's recent history into evidence.

Real objects form tracks that persist with stable confidence; weather/glare
hallucinations tend to appear briefly with erratic confidence. No dependencies
beyond NumPy; a few microseconds per frame.

Features per detection (all bounded, comparable across cameras and frame rates
as long as the stream is sampled at ~10 fps):
  trk_age        frames the track has existed, capped at MAX_AGE, divided by MAX_AGE
  trk_hit_rate   fraction of the track's frames in which it was actually detected
  trk_conf_mean  mean detector confidence over the track (including now)
  trk_conf_std   std of that confidence (flicker in confidence)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from .matching import iou_matrix

MAX_AGE = 8


@dataclass
class _Track:
    box: np.ndarray
    cls: int
    age: int = 1
    hits: int = 1
    misses: int = 0
    confs: List[float] = field(default_factory=list)


class TrackFeaturizer:
    def __init__(self, iou_thr: float = 0.3, max_misses: int = 2):
        self.iou_thr = iou_thr
        self.max_misses = max_misses
        self.tracks: List[_Track] = []

    def reset(self) -> None:
        self.tracks = []

    def step(self, boxes, classes, confs) -> List[Dict[str, float]]:
        boxes = np.asarray(boxes, np.float32).reshape(-1, 4)
        classes = np.asarray(classes).reshape(-1)
        confs = np.asarray(confs, np.float32).reshape(-1)
        n = len(boxes)
        assigned = [-1] * n
        if self.tracks and n:
            tb = np.stack([t.box for t in self.tracks])
            tc = np.array([t.cls for t in self.tracks])
            m = iou_matrix(boxes, tb)
            m = np.where(classes[:, None] == tc[None, :], m, 0.0)
            # greedy one-to-one, highest IoU first
            used_d, used_t = set(), set()
            for flat in np.argsort(-m, axis=None):
                i, j = divmod(int(flat), m.shape[1])
                if m[i, j] < self.iou_thr:
                    break
                if i in used_d or j in used_t:
                    continue
                used_d.add(i)
                used_t.add(j)
                assigned[i] = j
        matched_tracks = {j for j in assigned if j >= 0}
        for j, t in enumerate(self.tracks):  # age every live track; count misses
            t.age += 1
            if j not in matched_tracks:
                t.misses += 1
        feats = []
        for i in range(n):
            j = assigned[i]
            if j >= 0:
                t = self.tracks[j]
                t.box, t.hits, t.misses = boxes[i], t.hits + 1, 0
                t.confs.append(float(confs[i]))
            else:
                t = _Track(box=boxes[i], cls=int(classes[i]), confs=[float(confs[i])])
                self.tracks.append(t)
            c = np.array(t.confs[-MAX_AGE:])
            feats.append({
                "trk_age": min(t.age, MAX_AGE) / MAX_AGE,
                "trk_hit_rate": min(t.hits, MAX_AGE) / min(t.age, MAX_AGE),
                "trk_conf_mean": float(c.mean()),
                "trk_conf_std": float(c.std()),
            })
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]
        return feats
