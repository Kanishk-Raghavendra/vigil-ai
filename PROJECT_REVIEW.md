# VIGIL — Honest Project Review & Rebuild Plan

*Review of the working tree on `main` (uncommitted changes included), 2026-11-17.*

---

## TL;DR

1. **Most of the current "VIGIL-Spatial" results are not real.** The detector, pose model, captioner and CLIP verifier all silently fall back to synthetic/mock outputs. `ultralytics` isn't installed in `.venv`, so every VIRAT run so far measured fake boxes. Several scripts hardcode or force their numbers. If a reviewer opens the code, this is an academic-integrity problem, not just a quality problem. **Fix this first.**
2. **The research question drifted.** The committed version (BLIP caption → claims → CLIP verification, real POPE eval) was about **VLM hallucination**. The working tree turned it into **weapon false-positive filtering with hand-made rules**. That's standard detection post-processing, not hallucination detection, and COCO YOLO can't even detect guns.
3. **You don't need someone else's private video-hallucination dataset.** Build one: take *public, densely annotated* surveillance video (VIRAT, which you already have, plus MEVA and UCA/UCF-Crime), run open Video-LLMs on it, and label their claims against the ground-truth annotations. That gives you a dataset contribution, a benchmark, and a demo.
4. **A defensible novelty claim:** *temporal* hallucinations in Video-LLM descriptions (claims that look right on a keyframe but are false for the clip, such as wrong order, wrong count over time, or an action that never happens), checked by cheap perception evidence (detector + tracker + pose + video-text model) instead of another big VLM, with calibrated abstention.

---

## Part 1 — Flaws found

### 1A. Fabricated or simulated results (critical, fix before any review)

| Where | What it does | Why it matters |
|---|---|---|
| `src/models/detector.py:58-89` | If YOLO is missing, **or returns zero detections**, it invents a `person` + `backpack` with confidences from `sin/cos(mean pixel intensity)` | Every frame always has 2 "detections". I ran it on `VIRAT_S_050201…mp4`: same fake boxes at `[43,45,123,185]` in every window |
| `src/models/pose.py:145-160` | Without YOLO it returns one hardcoded skeleton with the right arm "aiming" | Kinematic results are fake |
| `.venv` | `ultralytics` is **not installed**, and there are no `.pt` weights | So *all* VIRAT numbers (20,655 frames, 55 FPS, "0 false alarms") came from the fake detector |
| `src/models/captioner_engine.py` | "MobileVLM-3B" is an if/else on mean RGB that returns fixed sentences ("planet earth rotating in dark space…") | Not a model |
| `src/models/verifier_engine.py` | "MobileCLIP-S2" is a random `nn.Linear` on pixels, and text embeddings are `randn` seeded by a character hash, plus a keyword bias | Similarity scores are meaningless |
| `scripts/run_ablation.py` | The whole ablation table is a **hardcoded DataFrame** | This is the "FPR 100% → 14.1%, precision 81.2%" quoted in the slides |
| `scripts/create_hallucinated_video.py:56-63` | Injection loops are `pass`, then windows 2–3 are **forced** to `FLAGGED`, trust is set to `0.42`, and it prints "SUCCESSFULLY DETECTED ALL INJECTED HALLUCINATIONS" | A staged demo |
| `scripts/run_pope_eval.py:39`, `evaluation/benchmark_runner.py:30` | Ground truth is `idx % 3 == 0` on synthetic frames | Not POPE, and not a benchmark |
| `src/utils/profiler.py:20-22` | Memory is hardcoded as `320.0` (MPS) / `180.0` (CPU) | The "~680 MB" figures aren't measured |
| `README`: "<0.69 ms/frame, >1,400 FPS" | Measures numpy rules on fake detections and excludes YOLO and pose inference | Real YOLO11n + pose on 1080p is roughly 20–80 ms/frame depending on hardware |
| "0 false alarms on VIRAT" | There are no hallucination labels, so "false alarm" can't be computed | This claim can't be supported |

The one result I'd call real is the **old** POPE run in git (`8921d86`, `results/pope_adversarial_comparison.json`: Safe mode acc 0.689, FPR 0.185 on 500 images / 3,000 claims). Even there, the baseline "CLIP fixed 0.5 → FPR 1.0" is a strawman. A fair baseline is CLIP with a threshold tuned on a dev split.

### 1B. Logic and design flaws in the spatial verifier

- **Posture ≠ existence.** `decision_engine.py:320` marks a knife as a *hallucination* whenever the person isn't in an "aiming" pose. A knife on a kitchen counter, or a held phone mislabeled as a gun, are different questions. This mixes up "is the object there?" with "is this threat behaviour?"
- **The kinematic verifier ignores the claim's box.** `kinematic_verifier.py:424` takes the best arm over *all* people in the frame. Someone across the scene raising an arm "verifies" a gun anywhere.
- **The pixel thresholds don't depend on scale.** `|Δy| ≤ 35 px` and `d_wrist ≤ 60 px` break on VIRAT (1080p, far-field people about 60–120 px tall). Normalize by torso length or person-box height.
- **The configs contradict the code.** `configs/default.yaml` says the aiming angle is 120–180°, while the code uses 0–45°. The YAML configs are never loaded anyway: thresholds are hardcoded in the classes.
- **The contour metric is always constant.** `P²/(4πA)` on Canny edge contours: edge contours are thin, open curves, so area ≈ 0, `max(1, A)` = 1, C is huge, and `min(1, C/2)` = 1 always. The "contour auditor" adds a constant 0.20. There's also a bug at `geometry.py:16`: `y2 = min(h, x2)` should be `min(h, y2)`.
- **The adaptive threshold is compared on the wrong scale.** `T_c` is computed from raw detector confidences, but it's compared against `static_score = 0.5·conf + 0.3·k + 0.2·c`, which is ≥ 0.3 + 0.5·conf for non-threat classes. So it almost never fires. And `μ − 0.5σ` is relative by construction: it always "finds" the lowest-scoring claims, even in a scene with zero hallucinations.
- **Global trust is almost always VERIFIED.** With no flagged claims, `G ≥ 0.35·0.25 + 0.35 + 0.30 ≈ 0.74`, which passes both cutoffs. The weights 0.35/0.35/0.30 and 0.5/0.3/0.2 are hand-picked and not learned or validated.
- **The temporal checker:**
  - It matches by class with greedy nearest-centroid and no one-to-one assignment, so two people can both match one box.
  - The anchor frame counts as its own match.
  - `temporal_supports` is indexed on `window[0]` detections, but the claims come from the *keyframe* (which can differ when motion > 35). The indices then misalign.
  - "Kalman" is mentioned everywhere, but there's no Kalman filter.
  - "Temporal_FPR" only compares frames 0 and 1. It measures detector flicker, not a false-positive rate (no labels exist), so the name is misleading.
- **`RelationalVerifier` is never called** by either pipeline.
- **Detection runs on all 24 frames, but only one result per second is emitted.** That's 24× the compute for one output.

### 1C. Engineering and hygiene

- `src/pipeline/frame_pipeline.py` and `video_pipeline.py` import `src.extractor`, `src.temporal` and `src.utils.calibration`, which were deleted. Three test modules fail to import, and `scripts/run_pope_eval.py` crashes.
- `pytest` isn't installed. The unittest suite gives 15 tests with 3 import errors (the slides say "11/11").
- **API:** `os.path.join(temp_dir, file.filename)` allows path traversal. There's CORS `*` with credentials, and the temp dirs never get removed. The `/health` "device" field returns the *mode*.
- **The good code was deleted, but it's recoverable.** The real BLIP/CLIP pipeline, claim extractor, POPE evaluator and video pipeline exist in `HEAD`. The deletions are uncommitted: `git restore <path>` brings them back.
- The repo holds ~1.7 GB of videos in `data/` plus `node_modules`, and has three .pptx variants and five overlapping "prompt/slide" markdown files. Keep `data/` and `ui/node_modules` git-ignored.

---

## Part 2 — Is it novel? Where it stands

| Claim in the slides | Status |
|---|---|
| "Zero text middleman" | Fine as engineering, but it means you're no longer detecting **VLM hallucination**, just detector false positives. That's been studied for decades (tracking-based FP suppression, temporal smoothing). |
| Kinematic aiming angle | Hand-coded rule. Pose-based weapon or threat cues already exist in the literature (pose + gun detection papers 2019–2023). |
| Adaptive threshold `μ − ασ` | Simple heuristic, and it carries over from old VIGIL. Not a contribution by itself. |
| Temporal persistence | Standard tracking-by-detection idea. |

**What would be novel and defensible:** the *combination* of (a) Video-LLM outputs as the thing being audited, (b) temporal / clip-level hallucination types that keyframe or image verifiers miss, (c) verification from cheap perception evidence, giving an accuracy-vs-latency trade-off against "VLM-as-judge", and (d) a surveillance-domain benchmark built from public annotations. Video-LLM hallucination benchmarks exist (VideoHallucer, EventHallusion, VidHal, among others), but they mostly use *yes/no probing* on generic video. Free-form description auditing on **surveillance** footage with **grounded evidence and abstention** is a much less crowded corner.

---

## Part 3 — Recommended direction

### Problem statement

> Given a surveillance clip and a free-form description from a Video-LLM (e.g., an auto-generated incident summary), detect which atomic claims are hallucinated (object, attribute, count, action, spatial relation, temporal order), with evidence, in near real time on edge hardware.

Why this framing works:
- It **links the domain**. Video-LLMs are being pitched for auto-generated CCTV incident reports, and a wrong report ("man with a gun entered at 14:02") has real consequences. That's your motivation slide.
- It **keeps your existing work useful**. Detector + tracker give evidence for object, count and persistence claims. Pose and kinematics give evidence for action claims ("raises arm", "runs", "falls"). The temporal checker becomes evidence for "X happens before Y" claims.
- **It can actually be evaluated**, which the current version can't.

### Architecture

```
clip ──► Video-LLM (Qwen2.5-VL-3B / LLaVA-OneVision-0.5B / InternVL-2B) ──► description
                                                                               │
                                        claim extractor (LLM prompt or spaCy rules, typed)
                                                                               │
          ┌──────────────┬───────────────┬───────────────┬──────────────────────┤
     object/count    attribute       action           spatial/temporal
   open-vocab det    CLIP/SigLIP     pose features +   track geometry +
   (YOLO-World /     on tracked      video-text model  segment ordering
   GroundingDINO)    crops           (X-CLIP/ViCLIP)
   + ByteTrack
          └──────────────┴───────┬───────┴───────────────┘
                     evidence features per claim
                                 │
         calibrated classifier (logistic regression / small GBM, trained on dev split)
                                 │
          SUPPORTED / HALLUCINATED / INSUFFICIENT-EVIDENCE (abstain) + evidence pointers
```

Replace the hand-picked weights with a model trained on your labeled dev split. Report calibration (ECE) and risk–coverage curves for abstention.

### Baselines (they make or break the evaluation)

1. **Image-level VIGIL**: your old BLIP/CLIP keyframe verifier (already in git).
2. **CLIP on the keyframe with a tuned threshold**, not a fixed 0.5.
3. **VLM self-check**: ask the same Video-LLM "Is it true that …?"
4. **Bigger VLM as judge**: a 7B model given the clip and the claim. This is the accuracy ceiling, with latency to compare.
5. **Ablations**: remove each evidence source, keyframe-only vs full clip, with and without abstention.

The headline plot is **accuracy vs latency (Pareto)**, plus a per-claim-type breakdown showing that keyframe methods fail on temporal claims.

---

## Part 4 — Getting a video hallucination dataset without private data

### Option A (recommended): build "CCTV-Hal" from public annotated surveillance video

You need *densely annotated* video, not a ready-made hallucination dataset. The hallucinations come from running real models.

| Source | What its annotations give you | Notes |
|---|---|---|
| **VIRAT Video Dataset (Ground)** | Per-frame object tracks (person, car, bike, bags…) + activity events with time spans | You already have 3 clips. Download the matching annotation files from viratdata.org |
| **MEVA** (mevadata.org) | Large multi-camera surveillance, 37 activity types, KPF annotations | Public. Pick a subset |
| **UCA (UCF-Crime Annotation, CVPR 2024)** | Human-written timestamped sentence descriptions of surveillance videos | Gives you *reference captions* |
| **UCF-Crime / XD-Violence** | Anomaly and violence labels | Good for "threat" claims |

Steps:
1. Cut 300–1,000 clips of 8–15 s.
2. Run 2–3 open Video-LLMs, with a prompt like "Describe what happens in this surveillance clip."
3. Extract atomic, typed claims.
4. **Auto-label** against the ground truth:
   - Object presence and count come from the tracks.
   - Actions come from event annotations.
   - Order comes from event timestamps.
   - Claims that the ground truth can't decide ("wearing a red shirt") get labeled `unverifiable`, or go to manual labeling.
5. **Human-verify** a stratified sample (for example 300–500 claims), with two team members labeling independently. Report Cohen's κ. That makes it a real dataset contribution.
6. Use a fixed train/dev/test split by *video*, not by claim, to avoid leakage.

### Option B: controlled injection (labels for free; use alongside A, not instead)

- **Text side:** take ground-truth-true claims or UCA reference captions and create hallucinated versions: object swap (bag→gun), count change, action swap (walks→runs), inserted non-existent object, reversed temporal order.
- **Video side:** reverse or shuffle segments so originally-true order claims become false. Trim out the event so "X happens" becomes false.
- These are cheap, precise, and let you report per-type detection rates.

### Option C: existing public benchmarks, for generalization

VideoHallucer, EventHallusion and VidHal are video-LLM hallucination benchmarks. FactVC has human-judged factuality of video captions. ActivityNet-Entities has box-grounded noun phrases in captions. Use one or two as an *out-of-domain* test to show you're not overfitting to CCTV. Check each one's license and download access before you commit to it.

---

## Part 5 — Demo that will convince a panel

Upload a clip (or pick a VIRAT clip), and the screen shows:
- the Video-LLM's description, with each claim highlighted **green / red / grey**;
- clicking a claim shows its evidence: the track thumbnail, the time span on a timeline, the pose skeleton for action claims, and the score;
- a latency breakdown per stage, actually measured.

Your React UI (`ui/`) already has `VideoPlayer`, `ClaimInspector` and `TemporalWaveform`, which fit this well. They just need real data behind them.

---

## Part 6 — Action plan

**Week 1: make it honest and runnable**
- [ ] `pip install ultralytics pytest`. Make the detector and pose model **raise** when weights are missing. Delete the synthetic fallbacks (keep fakes only inside `tests/`).
- [ ] Delete `run_ablation.py`'s hardcoded table, the forced flags in `create_hallucinated_video.py`, the `idx % 3` ground truth, and the mock `captioner_engine.py` / `verifier_engine.py`.
- [ ] `git restore` the real BLIP/CLIP pipeline, claim extractor, POPE eval and video modules from `HEAD`.
- [ ] Fix the bugs: `geometry.py` y2, keyframe/temporal index mismatch, pixel thresholds normalized by person height, kinematic search limited to the person nearest the claim.
- [ ] Fix the broken imports and get the test suite green.
- [ ] Correct the README and slides: remove every number that wasn't measured.

**Weeks 2–3: dataset**
- [ ] Get the VIRAT annotations for your clips, plus a MEVA or UCA subset.
- [ ] Write the clip cutter, the Video-LLM captioning script, the claim extractor, and the ground-truth auto-labeler.
- [ ] Do the double-annotation of a subset and compute κ.
- [ ] Add a text/video perturbation generator (Option B).

**Weeks 4–5: verifier + baselines**
- [ ] Evidence extractors (detector + tracker, CLIP crops, pose/action, video-text), then the feature table, then the calibrated classifier with abstention.
- [ ] Baselines 1–4 and the ablations. Measure real latency on your hardware.

**Week 6: demo + write-up**
- [ ] Hook the UI to the real API.
- [ ] Results: per-type F1, Pareto plot, risk–coverage curve, failure cases.

---

## Part 7 — What you *can* honestly present right now

- The old image-level VIGIL POPE result (real, 3,000 claims), with the caveat about the baseline.
- That the spatial-rule prototype exists, together with a clear statement that it was validated only on synthetic inputs.
- The new problem framing, the dataset construction plan, and early numbers from even 50 labeled clips. These are worth far more than polished fabricated tables.
