import asyncio
import json
import os
import shutil
import tempfile
import uvicorn
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None

from typing import Optional
from fastapi import FastAPI, Request, Query, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse

from src.capture.decoder import StreamingVideoDecoder
from src.pipeline.spatial_pipeline import SpatialPipeline
from src.pipeline.video_stream import VideoStreamProcessor
from src.api.schemas import SystemHealthSchema, FrameAuditResult

try:
    import multipart
    from fastapi import UploadFile, File, Form
    HAS_MULTIPART = True
except ImportError:
    HAS_MULTIPART = False

app = FastAPI(title="VIGIL-Spatial Edge Hallucination Verifier API", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

STREAM_PROCESSORS = {
    "balanced": VideoStreamProcessor(mode="balanced"),
    "safe": VideoStreamProcessor(mode="safe")
}
SPATIAL_PIPELINES = {
    "balanced": SpatialPipeline(mode="balanced"),
    "safe": SpatialPipeline(mode="safe")
}

def extract_file_from_multipart(body: bytes, content_type: str) -> bytes:
    """Extracts pure binary file content from raw multipart form-data payload."""
    if not content_type or 'boundary=' not in content_type:
        return body
        
    boundary_str = content_type.split('boundary=')[-1].split(';')[0].strip().strip('"').encode()
    parts = body.split(b'--' + boundary_str)
    
    for part in parts:
        if b'filename=' in part:
            header_end = part.find(b'\r\n\r\n')
            if header_end != -1:
                content = part[header_end + 4:]
                if content.endswith(b'\r\n'):
                    content = content[:-2]
                if content.endswith(b'--'):
                    content = content[:-2]
                return content
    return body

@app.get("/api/v1/health", response_model=SystemHealthSchema)
async def health_check():
    """Returns backend system status and compute device."""
    return {
        "status": "healthy",
        "version": "2.0.0",
        "device": str(STREAM_PROCESSORS["balanced"].decision_engine.mode),
        "mode": "balanced"
    }

if HAS_MULTIPART:
    @app.post("/api/v1/verify/video")
    async def verify_video_endpoint(
        file: Optional[UploadFile] = File(None),
        mode: str = Form("balanced"),
        fps: int = Form(24)
    ):
        """Streams multi-part spatial audit payload JSON for every 24 fps window over SSE."""
        processor = STREAM_PROCESSORS.get(mode.lower(), STREAM_PROCESSORS["balanced"])
        
        if file is not None and file.filename:
            temp_dir = tempfile.mkdtemp()
            temp_path = os.path.join(temp_dir, file.filename)
            with open(temp_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            decoder = StreamingVideoDecoder(video_path=temp_path, target_fps=fps)
        else:
            temp_path = None
            decoder = StreamingVideoDecoder(video_path=None, target_fps=fps)
            
        async def event_stream():
            try:
                for window in decoder.stream_windows(window_size=fps):
                    audit_res = processor.process_window(window)
                    yield f"data: {audit_res.model_dump_json()}\n\n"
                    await asyncio.sleep(0.04)
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/v1/verify/frame")
    async def verify_frame_endpoint(
        file: Optional[UploadFile] = File(None),
        mode: str = Form("balanced")
    ):
        """Single-frame synchronous verification for edge camera snapshots."""
        pipeline = SPATIAL_PIPELINES.get(mode.lower(), SPATIAL_PIPELINES["balanced"])
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        
        if file is not None and file.filename:
            contents = await file.read()
            nparr = np.frombuffer(contents, np.uint8)
            if cv2 is not None:
                decoded = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if decoded is not None:
                    image = decoded
                    
        audit_res = pipeline.process_frame(image)
        return JSONResponse(content=audit_res.model_dump())

else:
    @app.post("/api/v1/verify/video")
    async def verify_video_endpoint(
        request: Request,
        video_path: Optional[str] = Query(None),
        mode: str = Query("balanced"),
        fps: int = Query(24)
    ):
        """Streams multi-part spatial audit payload JSON for every 24 fps window over SSE."""
        processor = STREAM_PROCESSORS.get(mode.lower(), STREAM_PROCESSORS["balanced"])
        temp_path = None
        
        content_type = request.headers.get("content-type", "")
        body_bytes = await request.body()
        
        if body_bytes and len(body_bytes) > 0:
            clean_video_bytes = extract_file_from_multipart(body_bytes, content_type)
            temp_dir = tempfile.mkdtemp()
            temp_path = os.path.join(temp_dir, "uploaded_video.mp4")
            with open(temp_path, "wb") as buffer:
                buffer.write(clean_video_bytes)
            decoder = StreamingVideoDecoder(video_path=temp_path, target_fps=fps)
        elif video_path and os.path.exists(video_path):
            decoder = StreamingVideoDecoder(video_path=video_path, target_fps=fps)
        else:
            decoder = StreamingVideoDecoder(video_path=None, target_fps=fps)

        async def event_stream():
            try:
                for window in decoder.stream_windows(window_size=fps):
                    audit_res = processor.process_window(window)
                    yield f"data: {audit_res.model_dump_json()}\n\n"
                    await asyncio.sleep(0.04)
            finally:
                if temp_path and os.path.exists(temp_path):
                    try:
                        os.remove(temp_path)
                    except Exception:
                        pass

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.post("/api/v1/verify/frame")
    async def verify_frame_endpoint(
        request: Request,
        mode: str = Query("balanced")
    ):
        """Single-frame synchronous verification for edge camera snapshots."""
        pipeline = SPATIAL_PIPELINES.get(mode.lower(), SPATIAL_PIPELINES["balanced"])
        image = np.zeros((224, 224, 3), dtype=np.uint8)
        body_bytes = await request.body()
        
        if body_bytes and len(body_bytes) > 0:
            nparr = np.frombuffer(body_bytes, np.uint8)
            if cv2 is not None:
                decoded = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if decoded is not None:
                    image = decoded
                    
        audit_res = pipeline.process_frame(image)
        return JSONResponse(content=audit_res.model_dump())

@app.get("/api/v1/stream")
async def stream_demo(mode: str = "balanced", fps: int = 24):
    """Synthetic SSE stream endpoint for real-time dashboard visualization."""
    processor = STREAM_PROCESSORS.get(mode.lower(), STREAM_PROCESSORS["balanced"])
    decoder = StreamingVideoDecoder(video_path=None, target_fps=fps)
    
    async def event_stream():
        for window in decoder.stream_windows(window_size=fps):
            audit_res = processor.process_window(window)
            yield f"data: {audit_res.model_dump_json()}\n\n"
            await asyncio.sleep(0.06)

    return StreamingResponse(event_stream(), media_type="text/event-stream")

def start_server():
    uvicorn.run("src.api.routes:app", host="0.0.0.0", port=8000, reload=True)

if __name__ == "__main__":
    start_server()
