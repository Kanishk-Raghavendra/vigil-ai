"""Loaders for HUMAN-labelled detection data, mapped to COCO class ids.

Supported formats (covering the datasets suggested for real-world evaluation):
  * mot   - MOTChallenge (MOT17 / MOT20): <seq>/img1/*.jpg + <seq>/gt/gt.txt
  * yolo  - one .txt per image, normalized boxes (TSBOW, many Roboflow exports)
  * coco  - COCO JSON with 'images', 'annotations', 'categories' (AAU RainSnow, many others)

Every loader returns a list of `Sequence`s. A sequence is an ordered list of frames with
ground-truth boxes. Detections whose class the dataset never annotates (e.g. YOLO's
'bench' on a pedestrian-only dataset) can't be judged, so they are marked IGNORE by
`label_frame`, never counted as false alarms.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

from .matching import IGNORE, label_detections

# COCO class ids used by YOLO (only the ones these datasets annotate)
COCO = {"person": 0, "bicycle": 1, "car": 2, "motorcycle": 3, "bus": 5, "truck": 7}

ALIASES = {
    "person": "person", "pedestrian": "person", "people": "person", "ped": "person", "rider": "person",
    "bicycle": "bicycle", "bike": "bicycle", "cyclist": "bicycle",
    "car": "car", "van": "car", "suv": "car", "taxi": "car", "vehicle": "car",
    "motorcycle": "motorcycle", "motorbike": "motorcycle", "motor": "motorcycle", "scooter": "motorcycle",
    "bus": "bus", "minibus": "bus",
    "truck": "truck", "lorry": "truck", "trailer": "truck",
}


def coco_id(name: str) -> Optional[int]:
    """Map a dataset class name to a COCO id, or None if it has no COCO equivalent."""
    key = name.strip().lower().replace("-", " ").replace("_", " ")
    for token in (key, key.split()[-1] if key else key):
        if token in ALIASES:
            return COCO[ALIASES[token]]
    return None


@dataclass
class FrameGT:
    image: str
    boxes: np.ndarray        # (N,4) xyxy pixels: objects that must be detected
    classes: np.ndarray      # (N,) COCO ids
    ign_boxes: np.ndarray    # (M,4) regions where a detection is neither TP nor FP
    ign_classes: np.ndarray  # (M,) COCO ids, or -1 for "any class"


@dataclass
class Sequence:
    name: str
    frames: List[FrameGT]
    classes: Set[int]                      # COCO ids this dataset annotates
    tags: Dict[str, str] = field(default_factory=dict)  # e.g. {"weather": "rain"}


def _arr(boxes, n=4):
    return np.asarray(boxes, np.float32).reshape(-1, n)


def label_frame(gt: FrameGT, pred_boxes, pred_cls, pred_conf, annotated: Set[int], iou_thr: float = 0.5) -> np.ndarray:
    """TP/FP/IGNORE per prediction against human labels."""
    pred_cls = np.asarray(pred_cls).reshape(-1)
    ign_any = gt.ign_classes == -1
    labels = label_detections(pred_boxes, pred_cls, pred_conf, gt.boxes, gt.classes,
                              gt.ign_boxes[~ign_any], gt.ign_classes[~ign_any], iou_thr)
    if ign_any.any() and len(pred_cls):
        from .matching import iou_matrix
        # class-agnostic ignore regions (e.g. MOT "occluder" / crowd areas): any overlap >= 0.5
        hit = iou_matrix(_arr(pred_boxes), gt.ign_boxes[ign_any]).max(axis=1) >= iou_thr
        labels[(labels == 0) & hit] = IGNORE
    unjudgeable = ~np.isin(pred_cls, list(annotated))
    labels[unjudgeable] = IGNORE
    return labels


# ----------------------------------------------------------------------------- MOT

# MOT17 classes: 1 pedestrian, 2 person on vehicle, 3 car, 4 bicycle, 5 motorbike, 6 non-motorized
# vehicle, 7 static person, 8 distractor, 9-11 occluders, 12 reflection.
_MOT_CLASS = {1: 0, 2: 0, 7: 0, 3: 2, 4: 1, 5: 3}
_MOT_IGNORE_CLASSES = {2, 6, 7, 8, 12}


def load_mot(root: str, seqs: Optional[Iterable[str]] = None, min_visibility: float = 0.25) -> List[Sequence]:
    """MOT17/MOT20 train split. Pedestrians (class 1, flag 1, visible enough) are ground truth.
    Static people, people on vehicles, distractors, reflections and heavily occluded
    pedestrians become ignore regions, as in the official MOT evaluation."""
    root_p = Path(root)
    names = list(seqs) if seqs else sorted(p.name for p in root_p.iterdir() if (p / "gt" / "gt.txt").exists())
    out = []
    for name in names:
        sdir = root_p / name
        rows = np.loadtxt(sdir / "gt" / "gt.txt", delimiter=",", ndmin=2)
        imgs = sorted((sdir / "img1").glob("*.jpg"))
        by_frame: Dict[int, List[np.ndarray]] = {}
        for r in rows:
            by_frame.setdefault(int(r[0]), []).append(r)
        frames = []
        for i, img in enumerate(imgs, start=1):
            gb, gc, ib, ic = [], [], [], []
            for r in by_frame.get(i, []):
                x, y, w, h, flag, cls = r[2], r[3], r[4], r[5], int(r[6]), int(r[7])
                vis = r[8] if len(r) > 8 else 1.0
                box = [x, y, x + w, y + h]
                cid = _MOT_CLASS.get(cls)
                if cls == 1 and flag == 1 and vis >= min_visibility:
                    gb.append(box)
                    gc.append(0)
                elif cid is not None or cls in _MOT_IGNORE_CLASSES:
                    ib.append(box)
                    ic.append(cid if cid is not None else -1)
            frames.append(FrameGT(str(img), _arr(gb), np.array(gc, int), _arr(ib), np.array(ic, int)))
        tags = {}
        ini = sdir / "seqinfo.ini"
        if ini.exists():
            for line in ini.read_text().splitlines():
                if line.lower().startswith("framerate="):
                    tags["fps"] = line.split("=", 1)[1].strip()
        out.append(Sequence(name=name, frames=frames, classes={0}, tags=tags))
    return out


# ----------------------------------------------------------------------------- YOLO txt

def load_yolo(images: str, labels: str, classes_file: str, name: Optional[str] = None,
              image_ext: Tuple[str, ...] = (".jpg", ".jpeg", ".png")) -> List[Sequence]:
    """Normalized 'cls cx cy w h' per line. Classes without a COCO equivalent become
    class-agnostic ignore regions. Images are grouped into sequences by filename prefix
    before the last '_' (TSBOW style '<video_id>_<frame>.jpg'), else one sequence."""
    import cv2

    names = [l.strip() for l in open(classes_file) if l.strip()]
    if names and ":" in names[0]:  # 'id: name' style
        names = [l.split(":", 1)[1].strip() for l in names]
    mapping = {i: coco_id(n) for i, n in enumerate(names)}
    annotated = {c for c in mapping.values() if c is not None}
    groups: Dict[str, List[Path]] = {}
    for p in sorted(Path(images).iterdir()):
        if p.suffix.lower() in image_ext:
            key = p.stem.rsplit("_", 1)[0] if "_" in p.stem else (name or "images")
            groups.setdefault(key, []).append(p)
    out = []
    for key, imgs in groups.items():
        frames = []
        for img in imgs:
            im = cv2.imread(str(img))
            if im is None:
                continue
            H, W = im.shape[:2]
            gb, gc, ib, ic = [], [], [], []
            lp = Path(labels) / (img.stem + ".txt")
            if lp.exists():
                for line in open(lp):
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    k, cx, cy, w, h = int(parts[0]), *map(float, parts[1:5])
                    box = [(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H]
                    cid = mapping.get(k)
                    if cid is None:
                        ib.append(box)
                        ic.append(-1)
                    else:
                        gb.append(box)
                        gc.append(cid)
            frames.append(FrameGT(str(img), _arr(gb), np.array(gc, int), _arr(ib), np.array(ic, int)))
        out.append(Sequence(name=key, frames=frames, classes=annotated))
    return out


# ----------------------------------------------------------------------------- COCO json

def load_coco(images_root: str, ann_file: str, name: Optional[str] = None) -> List[Sequence]:
    """COCO-style JSON. Frames are ordered by file name. Crowd boxes and categories with no
    COCO-detector equivalent become ignore regions."""
    d = json.load(open(ann_file))
    cats = {c["id"]: coco_id(c["name"]) for c in d.get("categories", [])}
    annotated = {c for c in cats.values() if c is not None}
    anns: Dict[int, List[dict]] = {}
    for a in d.get("annotations", []):
        anns.setdefault(a["image_id"], []).append(a)
    frames = []
    for im in sorted(d.get("images", []), key=lambda x: x["file_name"]):
        gb, gc, ib, ic = [], [], [], []
        for a in anns.get(im["id"], []):
            x, y, w, h = a["bbox"]
            if w <= 1 or h <= 1:  # placeholder / empty boxes (e.g. AAU's [1000, 1000, -1000, -1000])
                continue
            box = [x, y, x + w, y + h]
            cid = cats.get(a["category_id"])
            if cid is None or a.get("iscrowd", 0):
                ib.append(box)
                ic.append(-1 if cid is None else cid)
            else:
                gb.append(box)
                gc.append(cid)
        frames.append(FrameGT(os.path.join(images_root, im["file_name"]), _arr(gb), np.array(gc, int),
                              _arr(ib), np.array(ic, int)))
    return [Sequence(name=name or Path(ann_file).stem, frames=frames, classes=annotated)]
