"""Cheap, no-reference image-quality measurements (OpenCV + NumPy only).

All measurements are classical signal statistics so they cost well under a
millisecond per detection and need no GPU:

* sharpness   - variance of the Laplacian (low => blurred / defocused)
* noise       - Immerkaer (1996) fast noise-sigma estimate
* brightness  - mean intensity, dark / saturated pixel fractions
* contrast    - intensity standard deviation (low => fog / haze)
* blockiness  - 8x8 boundary discontinuity ratio (high => codec artefacts)
* edge density
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import cv2
import numpy as np

_IMMERKAER = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def laplacian_variance(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def noise_sigma(gray: np.ndarray) -> float:
    """Immerkaer fast noise variance estimation. Returns sigma in grey levels."""
    h, w = gray.shape[:2]
    if h < 3 or w < 3:
        return 0.0
    conv = cv2.filter2D(gray.astype(np.float32), -1, _IMMERKAER, borderType=cv2.BORDER_REFLECT)
    conv = conv[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2.0) * np.abs(conv).sum() / (6.0 * (w - 2) * (h - 2)))


def blockiness(gray: np.ndarray, block: int = 8) -> float:
    """Ratio of mean |diff| across 8px block boundaries vs inside blocks (1.0 = none)."""
    g = gray.astype(np.float32)
    h, w = g.shape
    if h < 2 * block or w < 2 * block:
        return 1.0
    dx = np.abs(np.diff(g, axis=1))  # (h, w-1); column j is diff between j and j+1
    dy = np.abs(np.diff(g, axis=0))
    bx = np.arange(block - 1, w - 1, block)
    by = np.arange(block - 1, h - 1, block)
    mask_x = np.ones(dx.shape[1], bool)
    mask_x[bx] = False
    mask_y = np.ones(dy.shape[0], bool)
    mask_y[by] = False
    boundary = dx[:, bx].mean() + dy[by, :].mean()
    inner = dx[:, mask_x].mean() + dy[mask_y, :].mean()
    return float(boundary / (inner + 1e-6))


def edge_density(gray: np.ndarray) -> float:
    if gray.size == 0:
        return 0.0
    return float((cv2.Canny(gray, 50, 150) > 0).mean())


@dataclass
class FrameQuality:
    lap_var: float
    noise: float
    brightness: float
    contrast: float
    blockiness: float


def _center_window(gray: np.ndarray, w: int = 512, h: int = 288) -> np.ndarray:
    """Full-resolution centre window aligned to the 8x8 codec grid."""
    H, W = gray.shape
    x0 = max(0, ((W - w) // 2) // 8 * 8)
    y0 = max(0, ((H - h) // 2) // 8 * 8)
    return gray[y0:y0 + h, x0:x0 + w]


def frame_quality(img: np.ndarray, work_width: int = 640) -> FrameQuality:
    """Whole-frame quality. Sharpness/contrast/brightness use a downscaled copy;
    noise and blockiness use a full-resolution centre window, because downscaling
    would average the noise and codec blocks away."""
    gray = to_gray(img)
    h, w = gray.shape
    small = cv2.resize(gray, (work_width, int(h * work_width / w)), interpolation=cv2.INTER_AREA) if w > work_width else gray
    win = _center_window(gray)
    return FrameQuality(
        lap_var=laplacian_variance(small),
        noise=noise_sigma(win),
        brightness=float(small.mean()),
        contrast=float(small.std()),
        blockiness=blockiness(win),
    )


CROP_SIZE = 64


def crop_quality(img: np.ndarray, bbox: Sequence[float], pad: float = 0.1) -> Dict[str, float]:
    """Quality inside a (slightly padded) detection box. `img` may be BGR or,
    faster, an already-converted grayscale frame.

    Sharpness and edge density are measured on the crop resized to 64x64 so the
    values are comparable across object sizes; noise is measured at native scale
    on at most a 96x96 central patch.
    """
    gray = to_gray(img)
    H, W = gray.shape
    x1, y1, x2, y2 = [float(v) for v in bbox]
    bw, bh = x2 - x1, y2 - y1
    x1 = int(max(0, np.floor(x1 - pad * bw)))
    y1 = int(max(0, np.floor(y1 - pad * bh)))
    x2 = int(min(W, np.ceil(x2 + pad * bw)))
    y2 = int(min(H, np.ceil(y2 + pad * bh)))
    crop = gray[y1:y2, x1:x2]
    if crop.size < 9:
        return {"c_lap": 0.0, "c_noise": 0.0, "c_bright": 0.0, "c_contrast": 0.0,
                "c_edges": 0.0, "c_dark": 1.0, "c_sat": 0.0}
    norm = cv2.resize(crop, (CROP_SIZE, CROP_SIZE), interpolation=cv2.INTER_AREA)
    return {
        "c_lap": laplacian_variance(norm),
        "c_noise": noise_sigma(_center_window(crop, 96, 96)),
        "c_bright": float(crop.mean()),
        "c_contrast": float(crop.std()),
        "c_edges": edge_density(norm),
        "c_dark": float((crop < 25).mean()),
        "c_sat": float((crop > 235).mean()),
    }
