# VIGIL-Spatial: Real-Time Edge Perceptual Hallucination Verifier for CCTV

VIGIL-Spatial is a high-speed, post-hoc visual and kinematic auditing layer for edge CCTV deployments. It eliminates text middleman captioning and directly audits object detector hypotheses in real time using geometric contour analysis, skeletal pose kinematics, spatial proximity, and multi-frame 24 FPS temporal physics.

---

## 🏗 System Architecture

```text
                       [ Input Video Stream / File (24 FPS) ]
                                         │
                                         ▼
            [ Stage 1: Spatial Candidate Generator & Pose Extractor ]
                  (YOLO11-nano / YOLO-World / YOLO11-pose)
                                         │
                                         ▼
            [ Stage 2: Multi-Axis Verification Layer ]
                  ├─ Kinematic Verifier (Joint Angle θ & Posture)
                  ├─ Relational Verifier (2D IoU & Wrist-Centroid Proximity)
                  ├─ Contour Auditor (Canny Edge Complexity)
                  └─ Temporal Verifier (Kalman Velocity & Transient FPR)
                                         │
                                         ▼
            [ Stage 3: Spatial Decision Engine (Adaptive Cutoff Tc) ]
                  (Clamp[μ_s - 0.5σ_s, 0.20, 0.85] -> VERIFIED / FLAGGED)
                                         │
                                         ▼
            [ Stage 4: Real-Time Streaming API & React Dashboard ]
                  (FastAPI SSE Stream / Pydantic v2 Audit Result JSON)
```

---

## ⚡ Core Specifications

- **Zero Text Middleman**: Audits spatial coordinates, 17-point skeletal keypoints, and edge contour geometries directly.
- **Kinematic Aiming Angle ($\theta$)**:
  $$\cos\theta = \frac{(\mathbf{w} - \mathbf{e}) \cdot (\mathbf{e} - \mathbf{s})}{\|\mathbf{w} - \mathbf{e}\| \|\mathbf{e} - \mathbf{s}\|}$$
- **Temporal False-Positive Rate ($\text{Temporal\_FPR}$)**:
  $$\text{Temporal\_FPR} = \frac{\# \text{ trusted claims in } N \text{ failing in } N+1}{\# \text{ trusted claims in } N}$$
- **Ultra-Fast Processing**: Average latency **$< 0.69\text{ms}$ per frame** (throughput **$> 1,400\text{ FPS}$**).

---

## 🚀 Quickstart

### 1. Installation

```bash
pip install -e .
```

### 2. CLI Usage

```bash
python main.py verify --video path/to/cctv_clip.mp4 --mode balanced --fps 24
```

### 3. Launch FastAPI Streaming Server

```bash
uvicorn src.api.routes:app --reload --port 8000
```

- SSE Video Audit Endpoint: `POST /api/v1/verify/video`
- Synchronous Snapshot Endpoint: `POST /api/v1/verify/frame`

### 4. Launch React Dashboard UI

```bash
cd ui
npm install
npm run dev
```

### 5. Run Synthetic Testing Harness & Load Tests

```bash
PYTHONPATH=. .venv/bin/python -m unittest tests/test_kinematic_math.py tests/test_relational_iou.py tests/test_temporal_tracker.py tests/test_verifiers.py tests/test_api_load.py
```

---

## 📄 License

MIT License.