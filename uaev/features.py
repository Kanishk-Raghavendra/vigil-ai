"""Per-detection evidence features shared by the experiment and the live wrapper."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .detector import Detection
from .quality import FrameQuality, crop_quality

VEHICLE_CLASSES = {1, 2, 3, 5, 7}  # bicycle, car, motorcycle, bus, truck (COCO ids)
PERSON_CLASS = 0


def detection_features(frame: np.ndarray, det: Detection, fq: FrameQuality,
                       persistence: float, persist_iou: float,
                       extra: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    """`frame` can be BGR or grayscale; pass grayscale when scoring many boxes.
    `extra` adds stream-level evidence (tracker, camera baseline) from `uaev.stream`."""
    H, W = frame.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in det.bbox]
    bw, bh = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    cq = crop_quality(frame, det.bbox)
    f_lap = np.log1p(fq.lap_var)
    c_lap = np.log1p(cq["c_lap"])
    return {
        "conf": det.conf,
        "log_area": float(np.log(bw * bh / (W * H))),
        "log_aspect": float(np.log(bw / bh)),
        "is_person": float(det.cls == PERSON_CLASS),
        "is_vehicle": float(det.cls in VEHICLE_CLASSES),
        # crop quality
        "c_lap": float(c_lap),
        "c_noise": cq["c_noise"] / 50.0,
        "c_bright": cq["c_bright"] / 255.0,
        "c_contrast": cq["c_contrast"] / 255.0,
        "c_edges": cq["c_edges"],
        "c_dark": cq["c_dark"],
        "c_sat": cq["c_sat"],
        # frame quality
        "f_lap": float(f_lap),
        "f_noise": fq.noise / 50.0,
        "f_bright": fq.brightness / 255.0,
        "f_contrast": fq.contrast / 255.0,
        "f_block": fq.blockiness,
        "rel_lap": float(c_lap - f_lap),
        # object relative to its own frame (camera-independent)
        "rel_noise": cq["c_noise"] / 50.0 - fq.noise / 50.0,
        "rel_contrast": cq["c_contrast"] / 255.0 - fq.contrast / 255.0,
        "rel_bright": cq["c_bright"] / 255.0 - fq.brightness / 255.0,
        # temporal
        "persist": float(persistence),
        "persist_iou": float(persist_iou),
        **(extra or {}),
    }


BASE = ["conf"]
GEOMETRY = ["log_area", "log_aspect", "is_person", "is_vehicle"]
QUALITY = ["c_lap", "c_noise", "c_bright", "c_contrast", "c_edges", "c_dark", "c_sat",
           "f_lap", "f_noise", "f_bright", "f_contrast", "f_block", "rel_lap"]
TEMPORAL = ["persist", "persist_iou"]
# v2: evidence designed to transfer across cameras / scenes
TRACK = ["trk_age", "trk_hit_rate", "trk_conf_mean", "trk_conf_std"]
WITHIN_FRAME = ["c_lap", "c_edges", "c_dark", "c_sat", "rel_lap", "rel_noise", "rel_contrast", "rel_bright"]
CAMERA_REL = ["cam_lap", "cam_noise", "cam_bright", "cam_contrast", "cam_block"]
METADETECT = ["md_cx", "md_cy", "md_w", "md_h", "md_max_iou", "md_n_overlap"]

FEATURE_SETS: Dict[str, List[str]] = {
    "conf_geom": BASE + GEOMETRY,
    "quality": BASE + GEOMETRY + QUALITY,
    "temporal": BASE + GEOMETRY + TEMPORAL,
    "full": BASE + GEOMETRY + QUALITY + TEMPORAL,
    # same evidence but without the class prior, to show how much comes from
    # image quality / temporal cues rather than "this class is unlikely here"
    "full_no_class": BASE + ["log_area", "log_aspect"] + QUALITY + TEMPORAL,
    # v2 sets (need the stream features from uaev.stream)
    "track": BASE + TEMPORAL + TRACK,
    "invariant": BASE + ["log_aspect"] + WITHIN_FRAME + CAMERA_REL + TEMPORAL + TRACK,
    "invariant_class": BASE + ["log_aspect", "is_person", "is_vehicle"] + WITHIN_FRAME + CAMERA_REL + TEMPORAL + TRACK,
    "v2_all": BASE + GEOMETRY + QUALITY + ["rel_noise", "rel_contrast", "rel_bright"] + CAMERA_REL + TEMPORAL + TRACK,
    # ablation: camera-relative image evidence WITHOUT any temporal / tracking cue
    "quality_rel": BASE + ["log_aspect"] + WITHIN_FRAME + CAMERA_REL,
    # baseline: MetaDetect-style box metrics + time-dynamic confidence statistics (no image quality)
    "metadetect": BASE + METADETECT + ["log_area", "log_aspect", "is_person", "is_vehicle",
                                       "trk_conf_mean", "trk_conf_std", "trk_age"],
}
# ours + MetaDetect box/context cues
FEATURE_SETS["combo"] = list(dict.fromkeys(FEATURE_SETS["invariant"] + FEATURE_SETS["metadetect"]))

# Human-readable labels used when explaining why a detection was suppressed.
FEATURE_LABELS = {
    "conf": "low detector confidence", "log_area": "unusual box size", "log_aspect": "unusual box shape",
    "is_person": "class rarely real in this scene", "is_vehicle": "class rarely real in this scene",
    "c_lap": "blurry object region", "c_noise": "noisy object region", "c_bright": "dark object region",
    "c_contrast": "low-contrast object region", "c_edges": "weak object edges", "c_dark": "underexposed object",
    "c_sat": "overexposed object", "f_lap": "blurry frame", "f_noise": "noisy frame",
    "f_bright": "dark frame", "f_contrast": "hazy / low-contrast frame", "f_block": "compression artefacts",
    "rel_lap": "object blurrier than scene", "persist": "not seen in recent frames",
    "persist_iou": "unstable position across frames",
    "rel_noise": "object noisier than scene", "rel_contrast": "object flatter than scene",
    "rel_bright": "object darker than scene", "trk_age": "newly appeared object",
    "trk_hit_rate": "flickering detection", "trk_conf_mean": "low confidence over time",
    "trk_conf_std": "unstable confidence over time", "cam_lap": "blurrier than usual for this camera",
    "cam_noise": "noisier than usual for this camera", "cam_bright": "darker than usual for this camera",
    "cam_contrast": "hazier than usual for this camera", "cam_block": "more compression than usual",
    "md_cx": "unusual position", "md_cy": "unusual position", "md_w": "unusual width", "md_h": "unusual height",
    "md_max_iou": "overlaps another detection", "md_n_overlap": "crowded by other detections",
}


def to_matrix(rows: Sequence[Dict[str, float]], names: Sequence[str]) -> np.ndarray:
    return np.array([[r[n] for n in names] for r in rows], dtype=np.float64).reshape(-1, len(names))
