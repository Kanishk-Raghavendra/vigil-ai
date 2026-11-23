try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
import torch
from typing import List, Tuple
from .decoder import FramePacket

class MotionAwareSampler:
    """Computes optical energy and frame structural similarity (SSIM) to select keyframes."""
    
    def __init__(self, energy_threshold: float = 35.0, ssim_min_diff: float = 0.15):
        self.energy_threshold = energy_threshold
        self.ssim_min_diff = ssim_min_diff

    def compute_motion_energy(self, frame_a: np.ndarray, frame_b: np.ndarray) -> float:
        """Calculates optical energy between two frames via absolute difference."""
        if cv2 is not None:
            gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY) if len(frame_a.shape) == 3 else frame_a
            gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY) if len(frame_b.shape) == 3 else frame_b
            diff = cv2.absdiff(gray_a, gray_b)
        else:
            gray_a = np.mean(frame_a, axis=2) if len(frame_a.shape) == 3 else frame_a
            gray_b = np.mean(frame_b, axis=2) if len(frame_b.shape) == 3 else frame_b
            diff = np.abs(gray_a.astype(np.float32) - gray_b.astype(np.float32))
        return float(np.mean(diff))

    def select_keyframes(self, window: List[FramePacket]) -> List[FramePacket]:
        """Filters window packets to identify high-motion keyframes."""
        keyframes = [p for p in window if p.is_keyframe]
        if not keyframes:
            # Fallback to keyframe with maximum motion energy
            max_packet = max(window, key=lambda p: p.motion_energy)
            keyframes = [max_packet]
        return keyframes
