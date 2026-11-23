"""Synthetic, reproducible CCTV degradations with 5 severity tiers.

Each corruption takes a BGR uint8 frame and returns a new BGR uint8 frame.
Randomness comes only from the `seed` argument, so every experiment is
repeatable bit-for-bit.
"""

from __future__ import annotations

from typing import Callable, Dict

import cv2
import numpy as np

SEVERITIES = (1, 2, 3, 4, 5)


def _check(severity: int) -> int:
    if severity not in SEVERITIES:
        raise ValueError(f"severity must be in {SEVERITIES}, got {severity}")
    return severity - 1


def _add_noise(img: np.ndarray, sigma: float, rng: np.random.Generator) -> np.ndarray:
    noise = rng.normal(0.0, sigma, img.shape).astype(np.float32)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def low_light(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Night-time sensor: lower exposure, gamma crush, then amplified sensor noise."""
    i = _check(severity)
    gain = (0.55, 0.40, 0.28, 0.18, 0.11)[i]
    gamma = (1.2, 1.4, 1.6, 1.8, 2.0)[i]
    sigma = (3, 5, 7, 10, 13)[i]
    x = img.astype(np.float32) / 255.0
    x = np.power(x, gamma) * gain
    # shot noise (signal dependent) + read noise
    shot = rng.normal(0.0, 1.0, x.shape).astype(np.float32) * np.sqrt(np.maximum(x, 1e-6)) * 0.04
    x = x + shot
    out = np.clip(x * 255.0, 0, 255).astype(np.uint8)
    return _add_noise(out, sigma, rng)


def gaussian_noise(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    sigma = (8, 16, 26, 38, 52)[_check(severity)]
    return _add_noise(img, sigma, rng)


def motion_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    length = (7, 11, 17, 25, 35)[_check(severity)]
    angle = float(rng.uniform(0, 180))
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    rot = cv2.getRotationMatrix2D((length / 2 - 0.5, length / 2 - 0.5), angle, 1.0)
    k = cv2.warpAffine(k, rot, (length, length))
    k /= max(k.sum(), 1e-6)
    return cv2.filter2D(img, -1, k)


def defocus_blur(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    radius = (2, 3, 5, 7, 9)[_check(severity)]
    size = 2 * radius + 1
    k = np.zeros((size, size), np.float32)
    cv2.circle(k, (radius, radius), radius, 1.0, -1)
    k /= k.sum()
    return cv2.filter2D(img, -1, k)


def jpeg(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    """Heavy codec compression (stand-in for low-bitrate CCTV streams)."""
    quality = (30, 18, 12, 8, 5)[_check(severity)]
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("JPEG encode failed")
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def rain(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    i = _check(severity)
    h, w = img.shape[:2]
    density = (0.0008, 0.0016, 0.0028, 0.0042, 0.006)[i]
    length = (10, 15, 20, 26, 32)[i]
    darken = (0.95, 0.9, 0.85, 0.8, 0.75)[i]
    n = int(density * h * w)
    layer = np.zeros((h, w), np.uint8)
    xs = rng.integers(0, w, n)
    ys = rng.integers(0, h, n)
    slant = rng.uniform(-0.3, 0.3)
    for x, y in zip(xs, ys):
        x2 = int(x + slant * length)
        y2 = int(y + length)
        cv2.line(layer, (int(x), int(y)), (x2, y2), 200, 1)
    layer = cv2.GaussianBlur(layer, (3, 3), 0)
    base = img.astype(np.float32) * darken
    base = cv2.GaussianBlur(base, (3, 3), 0)  # wet-lens softening
    out = base + layer[..., None].astype(np.float32) * 0.6
    return np.clip(out, 0, 255).astype(np.uint8)


def fog(img: np.ndarray, severity: int, rng: np.random.Generator) -> np.ndarray:
    i = _check(severity)
    t_mean = (0.75, 0.6, 0.47, 0.36, 0.26)[i]  # transmission (lower = denser fog)
    h, w = img.shape[:2]
    # low-frequency spatial variation so fog is not perfectly uniform
    small = rng.uniform(-1, 1, (max(2, h // 120), max(2, w // 120))).astype(np.float32)
    var = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC) * 0.08
    t = np.clip(t_mean + var, 0.05, 1.0)[..., None]
    airlight = 215.0
    out = img.astype(np.float32) * t + airlight * (1.0 - t)
    return np.clip(out, 0, 255).astype(np.uint8)


CORRUPTIONS: Dict[str, Callable[[np.ndarray, int, np.random.Generator], np.ndarray]] = {
    "low_light": low_light,
    "gaussian_noise": gaussian_noise,
    "motion_blur": motion_blur,
    "defocus_blur": defocus_blur,
    "jpeg": jpeg,
    "rain": rain,
    "fog": fog,
}


def apply_corruption(img: np.ndarray, name: str, severity: int, seed: int = 0) -> np.ndarray:
    """Apply a named corruption. name='clean' returns a copy of the input."""
    if name == "clean":
        return img.copy()
    if name not in CORRUPTIONS:
        raise KeyError(f"unknown corruption '{name}'. options: clean, {', '.join(CORRUPTIONS)}")
    rng = np.random.default_rng(seed)
    return CORRUPTIONS[name](img, severity, rng)
