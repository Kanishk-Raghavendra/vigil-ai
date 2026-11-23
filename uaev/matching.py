"""Box IoU and detection-to-ground-truth labelling."""

from __future__ import annotations

import numpy as np

TP, FP, IGNORE = 1, 0, -1


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between boxes a (N,4) and b (M,4) in xyxy format."""
    a = np.asarray(a, dtype=np.float32).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float32).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0).astype(np.float32)


def label_detections(pred_boxes, pred_cls, pred_conf, gt_boxes, gt_cls,
                     ign_boxes=None, ign_cls=None, iou_thr: float = 0.5) -> np.ndarray:
    """COCO-style greedy matching (highest confidence first, class must match).

    Returns one label per prediction: TP (1), FP (0) or IGNORE (-1). A prediction
    that does not match a ground-truth box but does overlap an *ignore* box (an
    object the reference model was unsure about) is IGNORE, so ambiguous objects
    don't get counted as hallucinations.
    """
    pred_boxes = np.asarray(pred_boxes, np.float32).reshape(-1, 4)
    pred_cls = np.asarray(pred_cls).reshape(-1)
    pred_conf = np.asarray(pred_conf, np.float32).reshape(-1)
    gt_boxes = np.asarray(gt_boxes, np.float32).reshape(-1, 4)
    gt_cls = np.asarray(gt_cls).reshape(-1)
    labels = np.full(len(pred_boxes), FP, dtype=np.int8)
    if len(pred_boxes) == 0:
        return labels

    ious = iou_matrix(pred_boxes, gt_boxes)
    if ious.size:
        ious = np.where(pred_cls[:, None] == gt_cls[None, :], ious, 0.0)
    used = np.zeros(len(gt_boxes), bool)
    for i in np.argsort(-pred_conf, kind="stable"):
        if len(gt_boxes):
            cand = np.where(~used, ious[i], 0.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                used[j] = True
                labels[i] = TP
                continue

    if ign_boxes is not None and len(ign_boxes):
        ign_boxes = np.asarray(ign_boxes, np.float32).reshape(-1, 4)
        ign_cls = np.asarray(ign_cls).reshape(-1)
        iou_ign = iou_matrix(pred_boxes, ign_boxes)
        iou_ign = np.where(pred_cls[:, None] == ign_cls[None, :], iou_ign, 0.0)
        hit = iou_ign.max(axis=1) >= iou_thr
        labels[(labels == FP) & hit] = IGNORE
    return labels
