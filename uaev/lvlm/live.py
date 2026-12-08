"""Live endpoints: the edge VLM describes the stream, and every claim is checked in real time.

Real-time design (what runs on the edge board):
  * every frame  : YOLO detector + evidence window (fast, keeps up with the camera)
  * in background: the VLM captions + probes the latest frame whenever it is free (slow)
  * on each VLM result: the checker verifies every claimed object against the detector evidence
    from the last few frames, and raises a hallucination alert with a reason.
"""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import StreamingResponse

from .checker import ASSETS, ClaimVerifier, HallucinationChecker, detector_evidence, quality_evidence
from .claims import COCO_ID, IMPOSSIBLE, ROAD, asserted_objects, extract_claims
from .edge import PROFILES
from .vlm import MODELS, EdgeVLM

router = APIRouter(prefix="/api/lvlm")
ROOT = Path(__file__).resolve().parents[2]
RESULTS = [ROOT / "results" / "lvlm_report", ROOT / "docs" / "uaev_results" / "lvlm"]
WINDOW = 5                     # frames of detector evidence a claim may use
_vlm_lock = threading.Lock()   # one VLM forward pass at a time on the shared GPU


@lru_cache(maxsize=2)
def _vlm(name: str) -> EdgeVLM:
    return EdgeVLM(name)


def _verifier_path(model: str) -> Path:
    return ASSETS / f"claim_verifier_{model}.json"


@lru_cache(maxsize=2)
def _checker(model: str) -> HallucinationChecker:
    p = _verifier_path(model)
    if not p.exists():
        raise HTTPException(503, f"checker weights missing ({p.name}); run `python -m uaev.lvlm.bench report`")
    return HallucinationChecker(ClaimVerifier.load(p))


def window_evidence(window: List[list], obj: str) -> Dict[str, float]:
    """Element-wise max over the last frames: an object counts as seen if it was seen recently."""
    ev = [detector_evidence(d, obj) for d in window] or [detector_evidence([], obj)]
    return {k: max(e[k] for e in ev) for k in ev[0]}


def analyse(model: str, frame: np.ndarray, window: List[list]) -> dict:
    """Caption + probes on one frame, then check every claim."""
    vlm = _vlm(model)
    with _vlm_lock:
        cap = vlm.caption(frame)
        probs = vlm.probe(frame, list(ROAD) + list(IMPOSSIBLE))
        probe_ms = vlm.last_ms["probe"]
    chk = _checker(model)
    qual = quality_evidence(frame)
    t0 = time.perf_counter()
    claims = {o: p for o, p in probs.items() if p >= 0.5}
    for o in asserted_objects(cap.text):
        if o in COCO_ID or o == "vehicle":
            claims.setdefault(o, probs.get(o, max(probs.get(v, 0.0) for v in ("car", "truck", "bus")) if o == "vehicle" else 1.0))
    verdicts = []
    v = chk.verifier
    for obj, p in claims.items():
        from .checker import claim_features

        f = claim_features(p, window_evidence(window, obj), qual)
        s = float(v.score(v.row(f))[0])
        bad = s < v.threshold
        src = "caption+probe" if obj in asserted_objects(cap.text) and probs.get(obj, 0) >= 0.5 else \
            "caption" if obj in asserted_objects(cap.text) else "probe"
        verdicts.append({"obj": obj, "source": src, "p_yes": round(p, 3), "p_real": round(s, 3),
                         "hallucination": bad,
                         "reason": v.explain(f, obj) if bad else (f"confirmed by the detector (conf {f['det_max']:.2f})"
                                                                  if f["det_max"] >= 0.10 else "no detector support yet (not contradicted)"),
                         "det_max": round(f["det_max"], 3)})
    check_ms = (time.perf_counter() - t0) * 1000
    spans = [{"start": c.span[0], "end": c.span[1], "obj": c.obj, "negated": c.negated} for c in extract_claims(cap.text)]
    return {"caption": cap.text, "spans": spans, "probes": {k: round(x, 3) for k, x in probs.items()},
            "verdicts": sorted(verdicts, key=lambda d: (not d["hallucination"], d["obj"])),
            "caption_ms": round(cap.ms, 1), "probe_ms": round(probe_ms, 1), "check_ms": round(check_ms, 2),
            "threshold": round(v.threshold, 3)}


@router.get("/models")
def models():
    return {"models": [{"id": k, "hf": v, "checker": _verifier_path(k).exists()} for k, v in MODELS.items()],
            "profiles": PROFILES}


@router.get("/results")
def results():
    out = {}
    for d in RESULTS:
        for name in ("lvlm_results.json", "edge_profiles.json"):
            p = d / name
            if p.exists() and name not in out:
                out[name] = json.loads(p.read_text())
    return {"results": out.get("lvlm_results.json"), "edge": out.get("edge_profiles.json")}


def register(app, safe_video, resize, jpeg, norm_box, detector, proc_width: int, preview_width: int, corruptions,
             apply_corruption, stable_seed):
    """Adds /api/lvlm/stream, reusing the main app's video, detector and corruption helpers."""

    @router.get("/stream")
    def stream(video: str, model: str = "smolvlm-500m", corruption: str = "clean",
               severity: int = Query(3, ge=1, le=5), start: int = Query(0, ge=0),
               frames: int = Query(300, ge=1, le=3000), stride: int = Query(3, ge=1, le=30), realtime: bool = True):
        import cv2

        if model not in MODELS:
            raise HTTPException(400, f"unknown model; use one of {list(MODELS)}")
        if corruption != "clean" and corruption not in corruptions:
            raise HTTPException(400, "unknown corruption")
        path = safe_video(video)
        _checker(model)  # fail early if the checker is not trained yet
        det = detector()

        def events():
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            cap.set(cv2.CAP_PROP_POS_FRAMES, start)
            pool = ThreadPoolExecutor(max_workers=1)
            fut: Optional[Future] = None
            fut_frame = -1
            latest: Optional[dict] = None
            window: List[list] = []
            stats = {"frames": 0, "vlm_runs": 0, "claims": 0, "hallucinations": 0}
            idx = start
            period = stride / fps
            try:
                for _ in range(frames):
                    t0 = time.perf_counter()
                    ok, frame = cap.read()
                    if not ok:
                        break
                    img = resize(frame, proc_width)
                    if corruption != "clean":
                        img = apply_corruption(img, corruption, severity, seed=stable_seed(path.stem, idx, corruption, severity))
                    dets = det(img)
                    window = (window + [dets])[-WINDOW:]
                    if fut is not None and fut.done():
                        latest = {**fut.result(), "frame": fut_frame}
                        stats["vlm_runs"] += 1
                        stats["claims"] += len(latest["verdicts"])
                        stats["hallucinations"] += sum(v["hallucination"] for v in latest["verdicts"])
                        fut = None
                    if fut is None:
                        fut, fut_frame = pool.submit(analyse, model, img.copy(), list(window)), idx
                    h, w = img.shape[:2]
                    stats["frames"] += 1
                    payload = {
                        "frame": idx, "time": round(idx / fps, 2), "image": jpeg(resize(img, preview_width)),
                        "dets": [{"box": norm_box(d.bbox, w, h), "name": d.name, "conf": round(d.conf, 3)}
                                 for d in dets if d.conf >= 0.25],
                        "detector_ms": round(det.last_latency_ms, 1),
                        "vlm": latest, "vlm_busy": fut is not None,
                        "vlm_age_frames": (idx - latest["frame"]) // stride if latest else None,
                        "stats": dict(stats), "model": model,
                    }
                    yield f"data: {json.dumps(payload)}\n\n"
                    for _ in range(stride - 1):
                        cap.grab()
                    idx += stride
                    if realtime:
                        time.sleep(max(0.0, period - (time.perf_counter() - t0)))
                yield f"event: end\ndata: {json.dumps({'stats': stats})}\n\n"
            finally:
                cap.release()
                pool.shutdown(wait=False, cancel_futures=True)

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    app.include_router(router)
