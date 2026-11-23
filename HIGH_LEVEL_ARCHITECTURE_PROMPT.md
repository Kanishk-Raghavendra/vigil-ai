# VIGIL-Spatial: High-Level Architectural Design Prompt for Claude

> **Instructions:** Copy and paste the prompt below into **Claude** (e.g., Claude 3.5 Sonnet or Opus) to generate a comprehensive high-level architectural design specification, interactive Mermaid diagrams, component interactions, and data flow models for **VIGIL-Spatial**.

---

### 📋 COPY-PASTE PROMPT FOR CLAUDE

```text
You are an expert Principal Computer Vision Architect and Systems Engineer specializing in real-time edge AI, post-hoc auditing layers, and computer vision pipelines for security CCTV deployments.

I need you to design a comprehensive, high-level architectural specification document (including detailed ASCII and Mermaid diagrams) for a project called "VIGIL-Spatial (VIGIL v2)".

Below are the complete details, goals, mathematical models, and operational specifications of the system:

================================================================================
1. SYSTEM OVERVIEW & CORE PROBLEM
================================================================================
System Name: VIGIL-Spatial (Real-Time Edge Perceptual Hallucination Verifier for CCTV)
Domain: Edge Computer Vision, Post-Hoc Auditing Layer, Threat Detection Verification

Problem:
1. Perceptual Hallucinations: Edge object detectors and Vision-Language Models (VLMs) frequently generate false positive threat claims (misidentifying smartphones, wallets, shadows, or straps as handguns/knives).
2. Text Middleman Latency: Traditional verifiers convert image frames to text captions using multi-billion parameter VLMs, introducing >200ms latency, making real-time 24 FPS CCTV streaming impossible.
3. Lack of Physical Constraints: Existing systems evaluate static bounding box snapshots without considering human skeletal biomechanics, edge contour geometry, or frame-to-frame velocity constraints.

Solution:
VIGIL-Spatial is a zero text-middleman, post-hoc auditing layer operating directly at the edge. It evaluates spatial hypotheses using a 4-stage pipeline operating at <0.69ms latency per frame (>1,400 FPS throughput).

================================================================================
2. 4-STAGE PIPELINE ARCHITECTURE & MATHEMATICAL FORMULATIONS
================================================================================

STAGE 1: SPATIAL CANDIDATE GENERATOR & POSE EXTRACTOR
- Ingests 24 FPS video streams or frame snapshots.
- Candidate Bounding Box Detector (YOLO11-nano / YOLO-World).
- 17-Point COCO Skeletal Pose Extractor (YOLO11-pose).

STAGE 2: MULTI-AXIS VERIFICATION LAYER
1. Kinematic Verifier (Biomechanical Aiming Vector):
   - Computes forearm vector v1 = Wrist - Elbow and upper arm vector v2 = Elbow - Shoulder.
   - Aiming angle theta: cos(theta) = (v1 . v2) / (||v1|| * ||v2||).
   - Arm elevation constraint: |y_wrist - y_shoulder| <= 35.0 pixels.
   - Threat Aiming Posture: 0° <= theta <= 45° with raised arm produces kinematic support S_kinematic in [0.70, 1.0]. Non-threat postures produce posture mismatch warnings.

2. Relational Interaction Verifier:
   - Computes 2D Intersection over Union (IoU) between person box and object box.
   - Computes wrist-to-object centroid Euclidean distance d_wrist.
   - Physical Proximity Score: S_prox = clip(1.0 - d_wrist / 60.0, 0.0, 1.0).
   - Relational Support: S_relational = 0.5 * IoU + 0.5 * S_prox.

3. Contour Geometry Auditor:
   - Runs Canny dual-threshold edge detection on bounding box crop.
   - Computes Isoperimetric Complexity Quotient: C_contour = (Perimeter^2) / (4 * pi * Area).
   - Distinguishes rigid complex threat profiles (C_contour > 2.0) from uniform/cylindrical clutter (C_contour < 1.8).

4. Multi-Frame Temporal Persistence Verifier:
   - Tracks objects across a 24-frame sliding window (1-second horizon at 24 FPS).
   - Centroid Velocity Guard: d_vel <= 60.0 px/frame.
   - Computes temporal persistence ratio S_temporal across 24 frames.
   - Calculates Transient Decay Metric (Temporal_FPR = (# trusted claims in frame N failing in N+1) / (# trusted claims in N)).

STAGE 3: SPATIAL DECISION ENGINE & ADAPTIVE CUTOFF
- Dynamic Adaptive Threshold Calibration:
  Tc = clamp(mu_s - alpha * sigma_s, 0.20, 0.85)
  (alpha = 0.50 in Balanced Mode; alpha = 0.20 in Safe Mode; mu_s and sigma_s are confidence mean and std dev).
- Composite Static Score:
  StaticScore_i = 0.50 * conf_i + 0.30 * S_kinematic,i + 0.20 * min(1.0, C_contour,i / 2.0).
- Global Frame Trust Score G(I_t):
  G(I_t) = 0.35 * mu_s + 0.35 * (Grounded Claim Ratio) + 0.30 * (1.0 - Temporal_FPR).
- Decision:
  Frame Status = VERIFIED if G(I_t) >= TrustCutoff (0.60 Balanced / 0.72 Safe) else FLAGGED.

STAGE 4: REAL-TIME STREAMING API & DASHBOARD
- FastAPI backend serving SSE (Server-Sent Events) streaming payloads and REST endpoints (POST /api/v1/verify/video).
- Pydantic v2 data contracts (SpatialClaim, FrameAuditResult).
- React dashboard with live video canvas overlay, real-time trust score telemetry charts, and claim flags.

================================================================================
3. WHAT I WANT YOU TO GENERATE
================================================================================
Please write a comprehensive, highly technical High-Level Architectural Design (HLD) document structured as follows:

1. System Architecture Overview & Architectural Principles
   - High-level design goals (edge deployment, non-intrusive post-hoc auditing, zero text middleman, multi-axis verification).
   - Overall System Component Diagram (using clean ASCII and Mermaid syntax).

2. Component & Subsystem Deep-Dive
   - Detailed breakdown of each module (Candidate Generator, Kinematic Verifier, Relational Verifier, Contour Auditor, Temporal Tracker, Decision Engine, API Gateway, Dashboard).
   - Module interfaces, input/output data contracts, and control flow.

3. Detailed Data Flow & Sequence Diagram
   - End-to-end frame processing lifecycle from 24 FPS Video Ingestion -> Keyframe Batching -> Multi-Axis Auditing -> Decision Engine -> SSE Streaming API -> Dashboard UI.
   - Include a comprehensive Mermaid sequence diagram (sequenceDiagram).

4. Data Models & Interface Contracts
   - Provide exact Pydantic/JSON schemas for SpatialClaim and FrameAuditResult.

5. Edge Deployment & Hardware Topology
   - Hardware target execution (CPU, CUDA GPU, Apple Silicon MPS / Neural Engine, ONNX Runtime).
   - Latency budget breakdown (<0.69ms per frame) and memory profile (~680 MB).

6. Reliability, Error Handling & Fallbacks
   - Strategy for missing pose keypoints, zero-area bounding boxes, edge-case frame drops, and stream reconnects.

Please format the response in clean, professional GitHub-flavored Markdown with clear headings, callouts, and Mermaid diagrams.
```
