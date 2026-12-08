"""UAEV web backend: live side-by-side streaming, experiment results, and the built UI.

Run:
  python -m uaev.api            # then open http://localhost:8000
  (UI dev mode: `cd ui && npm run dev` -> http://localhost:3000, proxies /api here)
"""

from __future__ import annotations

import base64
import csv
import json
import os
import re
import threading
import time
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

from .degrade import CORRUPTIONS, SEVERITIES, apply_corruption
from .detector import YoloDetector
from .extract import stable_seed
from .features import FEATURE_LABELS
from .gate import LearnedGate
from .wrapper import UncertaintyAwareDetector

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("UAEV_DATA", ROOT / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
ASSETS = ROOT / "uaev" / "assets"
GATES = {
    "synthetic": {"path": ASSETS / "gate_synthetic.json", "label": "Trained on synthetic degradations (VIRAT)",
                  "use": "Best on the synthetic rain/fog/noise/blur demo conditions it was trained on."},
    "real": {"path": ASSETS / "gate_real.json", "label": "Trained on real footage (AAU RainSnow + MOT17)",
             "use": "Physics-constrained, camera-invariant + box cues, human labels. Use for real footage. Never worse "
                    "than the confidence baseline across datasets; calibrate its threshold on a few labelled frames per site."},
}
GATE_PATH = Path(os.environ.get("UAEV_GATE", GATES["synthetic"]["path"]))  # legacy default
WEIGHTS = os.environ.get("UAEV_WEIGHTS", str(ROOT / "weights" / "yolo11n.pt"))
RESULT_DIRS = [ROOT / "results" / "uaev", ROOT / "docs" / "uaev_results"]
UI_DIST = ROOT / "ui" / "dist"
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
PROC_WIDTH = 1280      # frames are processed at this width (matches training)
PREVIEW_WIDTH = 960    # streamed preview width
DEFAULT_CONF = 0.25    # stock YOLO alert threshold

app = FastAPI(title="UAEV - Uncertainty-Aware Edge Vision", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
                   allow_methods=["*"], allow_headers=["*"])

_model_lock = threading.Lock()


@lru_cache(maxsize=8)
def _load_gate(path: str) -> LearnedGate:
    if not Path(path).exists():
        raise HTTPException(503, f"gate weights not found at {path}; run `python -m uaev.evaluate` / `uaev.real_study`")
    return LearnedGate.load(path)


def _resolve_gate(choice: str, corruption: str) -> str:
    """'auto' runs each gate in the domain it was trained on: the synthetic gate when a synthetic
    degradation is applied, the real-weather gate on clean / real footage."""
    if choice == "auto":
        choice = "synthetic" if corruption != "clean" else "real"
        if not GATES[choice]["path"].exists():
            choice = "synthetic"
    if choice not in GATES:
        raise HTTPException(400, f"unknown gate '{choice}'; use auto, {', '.join(GATES)}")
    return choice


def _gate(choice: str = "synthetic") -> LearnedGate:
    return _load_gate(str(GATES[choice]["path"]))


@lru_cache(maxsize=1)
def _detector() -> YoloDetector:
    det = YoloDetector(WEIGHTS, conf=0.10)
    det(np.zeros((720, PROC_WIDTH, 3), np.uint8))  # warm-up: first MPS/CUDA call compiles kernels
    return det


class _LockedDetector:
    """Shares one YOLO model between concurrent streams."""

    def __init__(self, det: YoloDetector):
        self.det = det
        self.last_latency_ms = 0.0

    def __call__(self, frame):
        with _model_lock:
            out = self.det(frame)
            self.last_latency_ms = self.det.last_latency_ms
        return out


# ------------------------------------------------------------------ helpers

def _safe_video(video_id: str) -> Path:
    """Resolve a video id (relative path under data/) without allowing traversal."""
    p = (DATA_DIR / video_id).resolve()
    if DATA_DIR.resolve() not in p.parents or not p.is_file() or p.suffix.lower() not in VIDEO_EXT:
        raise HTTPException(404, "video not found")
    return p


def _resize(frame: np.ndarray, width: int) -> np.ndarray:
    h, w = frame.shape[:2]
    if w == width:
        return frame
    return cv2.resize(frame, (width, int(round(h * width / w))), interpolation=cv2.INTER_AREA)


def _jpeg_data_url(frame: np.ndarray, quality: int = 78) -> str:
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _norm_box(b, w: int, h: int) -> List[float]:
    return [round(float(b[0]) / w, 5), round(float(b[1]) / h, 5), round(float(b[2]) / w, 5), round(float(b[3]) / h, 5)]


def _frame_payload(img: np.ndarray, res, idx: int, fps: float, totals: Dict[str, int]) -> Dict:
    h, w = img.shape[:2]
    yolo = [{"box": _norm_box(g.det.bbox, w, h), "name": g.det.name, "conf": round(g.det.conf, 3)}
            for g in res.detections if g.det.conf >= DEFAULT_CONF]
    uaev = [{"box": _norm_box(g.det.bbox, w, h), "name": g.det.name, "conf": round(g.det.conf, 3),
             "trust": round(g.trust, 3), "kept": g.kept, "reasons": g.reasons}
            for g in res.detections if g.kept or g.det.conf >= DEFAULT_CONF]
    kept = sum(1 for d in uaev if d["kept"])
    totals["yolo"] += len(yolo)
    totals["uaev"] += kept
    totals["frames"] += 1
    return {
        "frame": idx, "time": round(idx / fps, 2) if fps else 0.0,
        "image": _jpeg_data_url(_resize(img, PREVIEW_WIDTH)),
        "yolo": yolo, "uaev": uaev,
        "quality": {k: round(float(v), 3) for k, v in res.frame_quality.items()},
        "detector_ms": round(res.detector_ms, 2), "wrapper_ms": round(res.wrapper_ms, 2),
        "totals": dict(totals),
    }


def _read_csv(path: Path) -> List[Dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v) if "." in v or "e" in v.lower() else int(v)
            except (ValueError, AttributeError):
                d[k] = v
        out.append(d)
    return out


# ------------------------------------------------------------------ API

@app.get("/api/health")
def health():
    gate_ok = GATES["synthetic"]["path"].exists()
    return {"status": "ok", "weights": os.path.basename(WEIGHTS), "weights_present": os.path.exists(WEIGHTS),
            "gate_present": gate_ok,
            "gate_name": "+".join(k for k, g in GATES.items() if g["path"].exists()) or None,
            "device": _detector().device if os.path.exists(WEIGHTS) else None}


@app.get("/api/corruptions")
def corruptions():
    return {"corruptions": ["clean"] + list(CORRUPTIONS), "severities": list(SEVERITIES)}


@app.get("/api/videos")
def list_videos():
    vids = []
    if DATA_DIR.exists():
        for p in sorted(DATA_DIR.rglob("*")):
            if p.suffix.lower() not in VIDEO_EXT or not p.is_file():
                continue
            cap = cv2.VideoCapture(str(p))
            frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS) or 0.0
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            rel = p.relative_to(DATA_DIR).as_posix()
            # datasets often name every clip 'cam1' etc.: show the clip folder instead
            name = f"{p.parent.name} ({p.stem})" if len(p.stem) <= 5 or p.stem.lower().startswith("cam") else p.stem
            vids.append({"id": rel, "name": name, "frames": frames, "fps": round(fps, 2),
                         "width": w, "height": h, "duration_s": round(frames / fps, 1) if fps else None,
                         "size_mb": round(p.stat().st_size / 1e6, 1), "uploaded": rel.startswith("uploads/")})
    return {"videos": vids}


@app.get("/api/videos/thumbnail")
def thumbnail(video: str, frame: int = 0):
    cap = cv2.VideoCapture(str(_safe_video(video)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame))
    ok, img = cap.read()
    cap.release()
    if not ok:
        raise HTTPException(404, "frame not readable")
    ok, buf = cv2.imencode(".jpg", _resize(img, 320), [int(cv2.IMWRITE_JPEG_QUALITY), 70])
    return Response(buf.tobytes(), media_type="image/jpeg")


@app.post("/api/videos")
async def upload_video(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"unsupported file type '{ext}'; use one of {sorted(VIDEO_EXT)}")
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(file.filename).stem)[:40] or "video"
    dest = UPLOAD_DIR / f"{stem}_{uuid.uuid4().hex[:6]}{ext}"
    with open(dest, "wb") as f:
        while chunk := await file.read(1 << 20):
            f.write(chunk)
    cap = cv2.VideoCapture(str(dest))
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    if not ok:
        dest.unlink(missing_ok=True)
        raise HTTPException(400, "could not decode video")
    return {"id": dest.relative_to(DATA_DIR).as_posix()}


@app.get("/api/stream")
def stream(video: str, corruption: str = "clean", severity: int = Query(3, ge=1, le=5),
           start: int = Query(0, ge=0), frames: int = Query(200, ge=1, le=3000),
           stride: int = Query(3, ge=1, le=30), realtime: bool = True, gate: str = "auto"):
    """Server-sent events: one JSON message per processed frame."""
    path = _safe_video(video)
    if corruption != "clean" and corruption not in CORRUPTIONS:
        raise HTTPException(400, "unknown corruption")
    gate_key = _resolve_gate(gate, corruption)
    runner = UncertaintyAwareDetector(_gate(gate_key), detector=_LockedDetector(_detector()))

    def events():
        cap = cv2.VideoCapture(str(path))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        totals = {"yolo": 0, "uaev": 0, "frames": 0}
        period = stride / fps
        idx = start
        try:
            for _ in range(frames):
                t0 = time.perf_counter()
                ok, frame = cap.read()
                if not ok:
                    break
                img = apply_corruption(_resize(frame, PROC_WIDTH), corruption, severity,
                                       seed=stable_seed(path.stem, idx, corruption, severity))
                res = runner.process(img)
                payload = _frame_payload(img, res, idx, fps, totals)
                payload["gate"] = gate_key
                yield f"data: {json.dumps(payload)}\n\n"
                for _ in range(stride - 1):
                    cap.grab()
                idx += stride
                if realtime:
                    time.sleep(max(0.0, period - (time.perf_counter() - t0)))
            yield f"event: end\ndata: {json.dumps({'totals': totals})}\n\n"
        finally:
            cap.release()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/analyze-image")
async def analyze_image(file: UploadFile = File(...), corruption: str = Form("clean"), severity: int = Form(3),
                        gate: str = Form("auto")):
    if Path(file.filename or "").suffix.lower() not in IMAGE_EXT:
        raise HTTPException(400, "upload a .jpg/.png image")
    data = np.frombuffer(await file.read(), np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "could not decode image")
    if corruption != "clean" and corruption not in CORRUPTIONS:
        raise HTTPException(400, "unknown corruption")
    img = apply_corruption(_resize(img, PROC_WIDTH), corruption, severity, seed=0)
    runner = UncertaintyAwareDetector(_gate(_resolve_gate(gate, corruption)), detector=_LockedDetector(_detector()))
    res = runner.process(img)  # single image: no temporal history (persistence = unknown)
    return _frame_payload(img, res, 0, 0, {"yolo": 0, "uaev": 0, "frames": 0})


@app.get("/api/results")
def results():
    for d in RESULT_DIRS:
        if (d / "metrics.json").exists():
            out = json.loads((d / "metrics.json").read_text())
            out["per_condition"] = _read_csv(d / "per_condition.csv") if (d / "per_condition.csv").exists() else []
            out["unseen"] = _read_csv(d / "unseen_corruption.csv") if (d / "unseen_corruption.csv").exists() else []
            out["source"] = str(d.relative_to(ROOT))
            return out
    raise HTTPException(404, "no results yet; run `python -m uaev.evaluate`")


REAL_DIRS = [ROOT / "results" / "uaev_real", ROOT / "docs" / "uaev_results" / "real"]


@app.get("/api/results/real")
def results_real():
    """Evaluations on human-labelled real footage (written by `python -m uaev.real_eval`)."""
    for d in REAL_DIRS:
        files = sorted(f for f in d.glob("*.json") if f.name != "study.json") if d.exists() else []
        if files:
            return {"source": str(d.relative_to(ROOT)),
                    "runs": [{"name": f.stem, **json.loads(f.read_text())} for f in files]}
    return {"source": None, "runs": []}


@app.get("/api/results/study")
def results_study():
    """Real-footage study (written by `python -m uaev.real_study`)."""
    for d in REAL_DIRS:
        if (d / "study.json").exists():
            return {"source": str(d.relative_to(ROOT)), **json.loads((d / "study.json").read_text())}
    return {"source": None}


PAPER_DIRS = [ROOT / "results" / "paper", ROOT / "docs" / "uaev_results" / "paper"]


@app.get("/api/results/paper")
def results_paper():
    """Publication study (written by `python -m uaev.paper_study`)."""
    for d in PAPER_DIRS:
        if (d / "paper_study.json").exists():
            return {"source": str(d.relative_to(ROOT)), **json.loads((d / "paper_study.json").read_text())}
    return {"source": None, "runs": {}}


@app.get("/api/results/figure/{name}")
def figure(name: str):
    if name not in {"fp_recall_by_severity.png", "precision_recall.png", "gate_coefficients.png"}:
        raise HTTPException(404)
    for d in RESULT_DIRS:
        if (d / name).exists():
            return FileResponse(d / name)
    raise HTTPException(404)


@app.get("/api/gates")
def gates():
    out = []
    for k, meta in GATES.items():
        if meta["path"].exists():
            g = _gate(k)
            out.append({"id": k, "label": meta["label"], "use": meta["use"], "name": g.name,
                        "features": len(g.features), "physics": g.physics})
    return {"gates": out, "auto": "synthetic gate with a synthetic degradation, real gate on clean/real footage"}


@app.get("/api/gate")
def gate_info(gate: str = "synthetic"):
    g = _gate(_resolve_gate(gate, "clean") if gate == "auto" else gate)
    rows = [{"feature": f, "label": FEATURE_LABELS.get(f, f), "weight": float(w)} for f, w in zip(g.features, g.coef)]
    return {"name": g.name, "threshold": g.threshold, "physics": g.physics, "z_clip": g.z_clip,
            "weights": sorted(rows, key=lambda r: r["weight"])}


# ------------------------------------------------------------------ edge VLM hallucination checker

try:
    from .lvlm import live as _lvlm_live

    _lvlm_live.register(app, _safe_video, _resize, _jpeg_data_url, _norm_box,
                        lambda: _LockedDetector(_detector()), PROC_WIDTH, PREVIEW_WIDTH, CORRUPTIONS,
                        apply_corruption, stable_seed)
except ImportError as _e:  # transformers missing: the detector demo still works
    print(f"[api] LVLM checker disabled: {_e}")


# ------------------------------------------------------------------ UI (built)

if UI_DIST.exists():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = (UI_DIST / path).resolve()
        if path and UI_DIST.resolve() in f.parents and f.is_file():
            return FileResponse(f)
        return FileResponse(UI_DIST / "index.html")


def main() -> None:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="UAEV web app")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args()
    uvicorn.run("uaev.api:app", host=a.host, port=a.port)


if __name__ == "__main__":
    main()
