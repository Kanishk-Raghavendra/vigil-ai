"""Edge-device profiles and an emulation benchmark for the VLM + checker pipeline.

Each profile lists the published specs of a real edge board and how we emulate its compute class
on the development machine (CPU with the board's core count, or the GPU in fp16). Emulated
latencies are NOT device measurements: the same command run on the board itself with
--profile native gives the real numbers. Memory footprints (weights + runtime) do carry over.

  python -m uaev.lvlm.edge --out docs/uaev_results/lvlm
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

PROFILES: Dict[str, dict] = {
    "rpi5-8gb": {
        "board": "Raspberry Pi 5 (8 GB)",
        "specs": "Broadcom BCM2712, 4x Arm Cortex-A76 @ 2.4 GHz, 8 GB LPDDR4X, no CUDA/NPU for PyTorch",
        "ram_gb": 8, "backend": "cpu", "threads": 4, "precision": "fp32", "power_w": "5-12",
    },
    "rpi5-8gb-int8": {
        "board": "Raspberry Pi 5 (8 GB), int8 weights",
        "specs": "as above, VLM linear layers quantised to int8 (dynamic)",
        "ram_gb": 8, "backend": "cpu", "threads": 4, "precision": "int8", "power_w": "5-12",
    },
    "jetson-orin-nano-8gb": {
        "board": "NVIDIA Jetson Orin Nano (8 GB)",
        "specs": "6x Arm Cortex-A78AE, 1024-core Ampere GPU (32 Tensor Cores), 8 GB LPDDR5 shared, 40 TOPS",
        "ram_gb": 8, "backend": "gpu", "threads": 6, "precision": "fp16", "power_w": "7-15",
    },
    "jetson-nano-4gb": {
        "board": "NVIDIA Jetson Nano (4 GB)",
        "specs": "4x Arm Cortex-A57 @ 1.43 GHz, 128-core Maxwell GPU, 4 GB LPDDR4 shared, 0.47 TFLOPS",
        "ram_gb": 4, "backend": "gpu", "threads": 4, "precision": "fp16", "power_w": "5-10",
    },
}
OS_RESERVE_GB = 1.5      # OS, camera capture and networking
CAMERA_FPS = 10.0


def _rss_mb() -> float:
    import psutil

    return psutil.Process(os.getpid()).memory_info().rss / 2**20


def _sample_frames(n: int) -> List[np.ndarray]:
    """Real AAU RainSnow frames (masked to the labelled region) if present, else VIRAT frames."""
    from .bench import aau_frames

    frames = [f.image for f in aau_frames(per_clip=1)[:n]]
    if not frames:
        raise FileNotFoundError("no benchmark frames found under data/")
    return frames


def run_profile(profile: str, model: str, frames: List[np.ndarray]) -> dict:
    import torch

    from ..detector import YoloDetector
    from .checker import ASSETS, ClaimVerifier, HallucinationChecker
    from .claims import IMPOSSIBLE, ROAD, asserted_objects
    from .vlm import EdgeVLM

    p = PROFILES[profile]
    gpu = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else None
    if p["backend"] == "gpu" and gpu is None:
        return {"profile": profile, "model": model, "skipped": "no GPU on this machine"}
    device = gpu if p["backend"] == "gpu" else "cpu"
    gc.collect()
    rss0 = _rss_mb()
    vlm = EdgeVLM(model, device=device, threads=p["threads"], int8=p["precision"] == "int8")
    det = YoloDetector(device=device)
    chk = HallucinationChecker(ClaimVerifier.load(ASSETS / f"claim_verifier_{model}.json"))
    weights_mb = vlm.param_bytes() / 2**20
    objs = list(ROAD) + list(IMPOSSIBLE)[:2]
    t = {"caption": [], "probe": [], "yolo": [], "check": []}
    vlm.probe(frames[0], objs[:2])  # warm-up
    det(frames[0])
    peak = _rss_mb()
    for f in frames:
        c = vlm.caption(f)
        t["caption"].append(c.ms)
        probs = vlm.probe(f, objs)
        t["probe"].append(vlm.last_ms["probe"])
        dets = det(f)
        t["yolo"].append(det.last_latency_ms)
        t0 = time.perf_counter()
        claims = {**probs, **{o: 1.0 for o in asserted_objects(c.text)}}
        chk.check(f, dets, claims)
        t["check"].append((time.perf_counter() - t0) * 1000)
        peak = max(peak, _rss_mb())
    if device == "mps":
        peak_gpu = torch.mps.driver_allocated_memory() / 2**20
    else:
        peak_gpu = 0.0
    footprint_mb = max(peak - rss0, 0) + peak_gpu
    med = {k: float(np.median(v)) for k, v in t.items()}
    budget_mb = (p["ram_gb"] - OS_RESERVE_GB) * 1024
    frame_ms = 1000 / CAMERA_FPS
    per_frame = med["yolo"] + med["check"]
    every = max(1, math.ceil(med["caption"] / frame_ms))
    res = {
        "profile": profile, "board": p["board"], "specs": p["specs"], "model": model, "device_used": device,
        "threads": p["threads"], "precision": p["precision"], "weights_mb": round(weights_mb, 1),
        "footprint_mb": round(footprint_mb, 0), "ram_budget_mb": round(budget_mb, 0),
        "fits_memory": bool(footprint_mb < budget_mb),
        "median_ms": {k: round(v, 1) for k, v in med.items()},
        "detector_plus_checker_ms": round(per_frame, 1),
        "keeps_up_at_10fps": bool(per_frame < frame_ms),
        "vlm_caption_every_n_frames": every,
        "claim_latency_s": round(med["caption"] / 1000 + med["probe"] / 1000, 2),
        "emulated": True,
    }
    del vlm, det
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["smolvlm-256m", "smolvlm-500m"])
    ap.add_argument("--profiles", nargs="+", default=list(PROFILES))
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--out", default="docs/uaev_results/lvlm")
    a = ap.parse_args(argv)
    frames = _sample_frames(a.frames)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "edge_profiles.json"
    rows = [r for r in (json.loads(path.read_text()) if path.exists() else []) if "error" not in r]
    done = {(r["profile"], r["model"]) for r in rows}
    for prof in a.profiles:
        for m in a.models:
            if (prof, m) in done:
                continue
            print(f"[edge] {prof} / {m}", flush=True)
            try:
                r = run_profile(prof, m, frames)
            except Exception as e:  # keep the other profiles
                r = {"profile": prof, "model": m, "error": f"{type(e).__name__}: {e}"}
            print("   ", r.get("median_ms", r), flush=True)
            rows.append(r)
            path.write_text(json.dumps(rows, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
