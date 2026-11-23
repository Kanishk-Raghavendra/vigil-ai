"""Uncertainty-Aware Edge Vision (UAEV).

A lightweight wrapper that sits after an edge object detector (YOLO) and
re-scores / suppresses detections using cheap image-quality, geometry and
temporal-persistence evidence, to cut false alerts on degraded CCTV frames.
"""

__version__ = "0.1.0"
