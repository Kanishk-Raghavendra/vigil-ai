# Uncertainty-Aware Edge Vision (UAEV)

A lightweight wrapper that sits **after** an edge object detector (YOLO11n) and decides, per detection,
whether it is trustworthy enough to raise a CCTV alert. It uses cheap evidence:

- **image quality inside the box and across the frame**: sharpness, sensor noise, contrast, exposure, codec blockiness;
- **temporal persistence**: is the object seen in the same place in recent frames?
- **detector confidence and box geometry**.

These go into a **physics-constrained logistic gate**. "Physics-constrained" means more noise, blur or
compression can never *increase* trust. No retraining of YOLO, no GPU needed for the wrapper, and
inference is a single dot product per box.

Everything runs on a laptop. Real CCTV footage (VIRAT) is degraded with 7 reproducible synthetic
corruptions at 3 severity levels, and stock YOLO is compared with the wrapper on videos the wrapper
never trained on.

---

## Quick start

```bash
pip install -r requirements.txt                 # needs ultralytics, scikit-learn, opencv, torch
mkdir -p weights && cd weights && python -c "from ultralytics import YOLO; YOLO('yolo11n.pt'); YOLO('yolo11x.pt')" && cd ..
```

```bash
# 1. Build the labelled detection table (~18 min on an M3, 3 VIRAT videos x 180 frames x 22 conditions)
python -m uaev.extract --videos data/VIRAT_S_000001.mp4 data/VIRAT_S_050201_05_000890_000944.mp4 \
    data/VIRAT_S_050202_01_000150_000280.mp4 --out results/uaev
```

```bash
# 2. Train/evaluate all gates (leave-one-video-out) and write results/uaev/REPORT.md + plots (~15 s)
python -m uaev.evaluate --data results/uaev
```

```bash
# 3. Side-by-side demo video: stock YOLO alerts vs wrapper
python -m uaev.demo --video data/VIRAT_S_050202_01_000150_000280.mp4 --corruption rain --severity 3 \
    --start 300 --frames 100 --out results/uaev/demo_rain_s3.mp4
```

```bash
# 4. Unit tests (no weights or videos needed)
python -m pytest -q tests/test_uaev.py tests/test_uaev_datasets.py
```

Corruptions: `clean, low_light, gaussian_noise, motion_blur, defocus_blur, jpeg, rain, fog`, severity 1–5.

### Web app (live demo + results dashboard)

```bash
cd ui && npm install && npm run build && cd ..   # once, or after UI changes
```

```bash
python -m uaev.api                                # open http://localhost:8000
```

- **Live demo:**
  - Pick a clip from `data/` or upload your own, choose a degradation and severity, and press Start.
  - The left panel shows every stock-YOLO alert. The right panel shows what the wrapper keeps (green) and suppresses (red, with the reason).
  - Below the video: live alert counts, alert reduction, latency, frame-quality meters, a breakdown of suppression reasons, and a table of every decision.
- **Results:** every number from `metrics.json`, with the operating-point toggle, per-corruption severity curves, unseen-corruption generalisation and the gate's weights.
- **How it works:** pipeline, evaluation protocol, findings, related work to cite.
- UI development with hot reload: run `python -m uaev.api` plus `cd ui && npm run dev`, then open http://localhost:3000.

### Real footage with human labels (synthetic → real test)

`uaev/datasets.py` loads three human-label formats and maps classes to COCO. Detections of classes the
dataset never labels count as *ignored*, not as false alarms. `uaev/real_eval.py` runs stock YOLO and the
deployed gate exactly as trained (nothing is tuned on the new data):

```bash
# MOTChallenge (MOT17Det / MOT17 / MOT20 train split)
python -m uaev.real_eval mot --root data/MOT17Det/train
```

```bash
# COCO-JSON (e.g. AAU RainSnow), with a tag so results can be grouped by weather
python -m uaev.real_eval coco --images <frames_dir> --ann <annotations.json> --tag weather=rain
```

```bash
# YOLO-txt (e.g. TSBOW)
python -m uaev.real_eval yolo --images <images_dir> --labels <labels_dir> --classes classes.txt
```

Add `--corruption fog --severity 3` to degrade real footage synthetically as well. Output goes to `results/uaev_real/`.

### Using the wrapper in code

```python
from uaev.gate import LearnedGate
from uaev.wrapper import UncertaintyAwareDetector

# real cameras: gate_real.json · synthetic-degradation demo: gate_synthetic.json
det = UncertaintyAwareDetector(LearnedGate.load("uaev/assets/gate_real.json"))
result = det.process(frame_bgr)          # call once per frame, in order (10 fps)
for g in result.detections:
    print(g.det.name, g.det.conf, g.trust, "ALERT" if g.kept else f"suppressed: {g.reasons}")
```

---

## How it is evaluated (and why the numbers can be trusted)

| Question | Answer |
|---|---|
| Ground truth? | YOLO11x at 1280 px on the **clean** frame. Conf ≥ 0.40 counts as an object; 0.15–0.40 is "ignore" (ambiguous, counted neither way). An edge detection on the degraded frame is a **false alarm** if no clean-frame object of the same class overlaps it (IoU ≥ 0.5). |
| Train/test split? | **Leave-one-video-out.** Every test number comes from a video the gate never saw. |
| Fair comparison? | **Matched recall.** Each gate's threshold is set on the training videos so it keeps the same share of real detections as stock YOLO at conf ≥ 0.25. Fewer false alarms can't come from simply dropping real objects. |
| Generalisation? | **Unseen-corruption test.** The gate is trained without one corruption type and the test video, then tested only on that type. |

## Results (snapshot in `docs/uaev_results/REPORT.md`; rerun step 2 to regenerate)

3 VIRAT videos × 180 frames × 22 conditions = 11,880 frame-conditions, 224k candidate detections.

**Main result: same recall as stock YOLO, held-out videos, all conditions pooled**

| Method | Recall | Precision | False alarms / frame | vs YOLO |
|---|---|---|---|---|
| Stock YOLO11n (conf ≥ 0.25) | 45.8% | 80.7% | 1.92 | — |
| Rule gate ("suppress if degraded") | 45.8% | 80.7% | 1.92 | **0%** |
| Learned gate, unconstrained | 45.4% | 87.6% | 1.12 | −41.6% |
| **Physics-constrained gate (deployed)** | 45.5% | 86.9% | 1.20 | **−37.5%** |
| Learned gate without class prior *(ablation)* | 45.8% | 85.8% | 1.33 | −30.8% |

**Unseen corruption: FP change / share of YOLO's true detections kept**

| Held-out | Unconstrained gate | Physics-constrained gate |
|---|---|---|
| gaussian noise | **+93% FPs** / 120% | +1% / 105% |
| jpeg | +14% / 108% | **−16%** / 98% |
| fog | −93% / **46%** | −38% / **95%** |
| rain | −48% / 94% | −47% / 97% |
| motion blur | −34% / 92% | −26% / 91% |
| defocus blur | −37% / 92% | −31% / 92% |
| low light | −73% / 49% | −92% / 45% |

**Latency (MacBook M3):**
- YOLO11n inference: 22.9 ms/frame (MPS).
- Wrapper features: 6.5 ms/frame at about 19 boxes/frame (CPU, OpenCV).
- Gate scoring: about 5 µs.
- The trust probability is well calibrated (ECE ≈ 0.02).

![FP and recall vs severity](../docs/uaev_results/fp_recall_by_severity.png)

---

### Real bad-weather footage: the AAU RainSnow study (human labels)

[AAU RainSnow](https://www.kaggle.com/datasets/aalborguniversity/aau-rainsnow) (CC BY 4.0): 22 real traffic-CCTV clips
from **7 intersections** in rain and snow, 2,198 human-labelled frames, 11,794 road users. Every labelled frame is scored
after running the wrapper on the preceding video frames, so the temporal and tracker cues have real history. The
full report is in [`docs/uaev_results/real/STUDY.md`](../docs/uaev_results/real/STUDY.md).

```bash
python -m uaev.real_eval coco --images data/aau_rainsnow --ann data/aau_rainsnow/aauRainSnow-rgb.json \
    --video-context --width 0 --tag dataset=aau_rainsnow --name aau_rainsnow_clean
```

```bash
python -m uaev.real_study      # E1-E6 below; also exports uaev/assets/gate_real.json
```

**Headline: trained on real footage from 6 intersections and tested on the 7th (all 7 rotations), the
physics-constrained, camera-invariant gate cuts false alarms by 25.5% (95% CI −42.1% to −13.4%) at the same recall
(−0.8%) as a confidence threshold tuned on the same data.** AUROC: 0.877 vs 0.854 for YOLO's own confidence.

| Trained on | Evidence | AUROC | False alarms | Recall |
|---|---|---|---|---|
| Synthetic VIRAT only | v1 cues (deployed synthetic gate) | 0.824 | +11.7% vs YOLO | −5.1% |
| Synthetic VIRAT only | v2 camera-invariant cues | 0.835 | +4.6% vs YOLO | −6.2% |
| Real, other 6 intersections | v1 cues | 0.866 | −2.0% [−17.6, +13.8] | +0.5% |
| **Real, other 6 intersections** | **v2 camera-invariant cues** | **0.877** | **−25.5% [−42.1, −13.4]** | **−0.8%** |
| + first 20% of the new site | v2 camera-invariant + class | 0.885 | −27.8% [−44.2, −16.2] | −0.4% |

The real rows are relative to a confidence threshold tuned on the same training data. Brackets are 95% bootstrap CIs over clips.

What the study shows:
- **E1, error anatomy.** Of stock YOLO's 1,247 false alarms:
  - 45% are a **wrong class on a real object** (for example car ↔ truck);
  - 21% are **badly placed boxes** on real objects;
  - only 34% are **boxes on nothing** (true hallucinations).

  The real-trained gate removes 62% of the true hallucinations; the synthetic gate removes 26%. Most of the remaining false alarms can't be fixed by any quality filter: they need a better detector or class merging.
- **E2, resolution.** The synthetic gate scores AUROC 0.824 at native 640 px and 0.825 upscaled to 1280 px. Resolution was not the cause.
- **E3, synthetic → real.** Every gate trained only on synthetic corruptions ranks real detections *worse* than YOLO's confidence (best: 0.836 vs 0.854). Synthetic corruptions don't teach real weather.
- **E4, real → real.** The v1 cues (absolute quality, box size, class prior) barely transfer across intersections (−2%). Camera-invariant cues transfer (−25.5%): quality *relative to the frame and to the camera's own recent median*, plus IoU-tracker history.
- **E5, mixing in synthetic data** lowers false alarms but costs 8–10% recall. It doesn't help at equal recall.
- **E6, per-site calibration.** 20% of a new site's footage adds a little (−27.8%). Gradient-boosted gates cut more false alarms (−60%) but lose 10–14% recall, so they are not used.

The reverse direction is neutral: the real-trained gate on synthetic VIRAT gives AUROC 0.813 vs 0.805, and −0.4% false alarms at YOLO's recall. So the app ships **two gates**, each for its own domain:

| Gate file | Trained on | Use for |
|---|---|---|
| `uaev/assets/gate_real.json` | AAU + MOT17, human labels, camera-invariant + box cues (UAEV) | real camera footage |
| `uaev/assets/gate_synthetic.json` (= `gate_full.json`) | VIRAT + synthetic corruptions | the synthetic-degradation demo |

In the web app, the **Auto** gate uses the synthetic gate when a synthetic degradation is applied, and the real gate otherwise.

Two ground-truth details the evaluator handles (both would otherwise distort the numbers):
- 1,503 placeholder boxes (`[1000, 1000, −1000, −1000]`) are dropped.
- Each clip's region mask is applied. Parked cars outside the labelled road area are real, so they are ignored rather than counted as false alarms.

### Publication study: baselines, ablations, 2 real datasets × 2 detectors

Full tables: [`docs/uaev_results/paper/PAPER_RESULTS.md`](../docs/uaev_results/paper/PAPER_RESULTS.md). Paper plan:
[`docs/paper/OUTLINE.md`](../docs/paper/OUTLINE.md).

```bash
# per (dataset, detector): AAU RainSnow and MOT17Det (train split, human labels), YOLO11n and YOLOv8n
python -m uaev.real_eval coco --images data/aau_rainsnow --ann data/aau_rainsnow/aauRainSnow-rgb.json \
    --video-context --width 0 --weights weights/yolo11n.pt --tag dataset=aau --out results/paper --name aau_yolo11n
python -m uaev.real_eval mot --root data/MOT17Det/train --stride 0 --width 0 --max-frames 400 \
    --weights weights/yolo11n.pt --tag dataset=mot17 --out results/paper --name mot17_yolo11n
python -m uaev.paper_study --runs results/paper     # leave-one-site-out + cross-dataset, ~4 min
```

The protocol:
- Leave-one-group-out (AAU: intersection, MOT17: sequence).
- Thresholds set only on training groups, from out-of-fold scores, at stock-YOLO recall.
- Threshold-free comparisons made *inside* each held-out group (scores from different folds are never pooled).
- 95% bootstrap CIs.

The baselines:
- tuned confidence;
- per-class calibrated confidence;
- k-hit track confirmation;
- a MetaDetect-style meta-classifier (post-NMS analogue).

![Within vs across datasets](../docs/uaev_results/paper/fig_robustness.png)

False alarms at equal true positives vs a tuned confidence threshold:

| | AAU, unseen sites (4 runs) | MOT17, unseen sequences (2 runs) | **Across datasets (4 directions)** |
|---|---|---|---|
| Per-class calibrated confidence | −4% to −20% | about 0 | about 0 |
| MetaDetect-style | **−35% to −59%** | +3% / −14% | **+85% to +199%** (collapses) |
| UAEV, invariant cues only | −21% to −30% | +19% / +25% | +18% to +56% |
| **UAEV (proposed): physics LR, invariant + box cues** | −25% to −45% | +9% / +15% | **−7% to −22%, all 4 directions** |

What this shows:
- **Inside one dataset**, a flexible meta-classifier wins by learning scene geometry.
- **Across datasets** that geometry is wrong, and it fails badly. The physics-constrained, camera-invariant gate is the only method that never gets worse. Its gain is significant in 1 of 4 directions (−22%, CI −38% to −7%), and the other three CIs touch zero.
- **Thresholds of every learned filter break across datasets**, with recall swings of up to −94%. Recalibrate the operating point per site.
- Within MOT17, the learned filters except MetaDetect and the boosted UAEV variant are worse than confidence. Six heterogeneous training sequences (moving cameras, 640–1920 px) are too few. UAEV trained on AAU transfers to MOT17 better than UAEV trained on MOT17 itself.

The deployed real-world gate (`uaev/assets/gate_real.json`) is UAEV trained on AAU + MOT17 (YOLO11n, 35k labelled detections).

## What the results actually say (use this in the defense)

1. **"Suppress the alert when the image is degraded" does not work on its own.** The rule gate's best
   fitted strength was zero. Degradation hurts real detections and hallucinations alike, so image
   quality alone can't tell them apart. It is only useful **in combination** with confidence, geometry
   and persistence, which is what the learned gate does.
2. **The learned gate cuts false alarms by about 40% at equal recall** on unseen videos.
3. **Unconstrained learning finds shortcuts.** On the training mix, the unconstrained gate learned that
   "noisy frame ⇒ trust more". On unseen gaussian noise it then *doubled* false alarms. Sign-constraining
   the degradation cues (the physics prior) fixes this and costs about 4 points in-distribution. That's the
   right trade for a safety system, so the physics gate is the deployed one. **This is your main
   methodological contribution.**
4. **A real hallucination mode:** under rain, YOLO11n relabels parked cars as **"boat"**, giving up to 6 false
   alarms per frame. The wrapper removes about 85% of them (`demo_rain_s3.mp4`: 800 → 24 alerts over 100 frames).
5. **The wrapper cannot recover detections YOLO never made.** At low-light severity 5, recall is about 0% for every
   method. That's the boundary where you need a better sensor or model, not a filter. Say this out loud; it
   shows you understand the limits.
6. **Synthetic results overstate real-world benefit.** The synthetic-trained gate looked great on synthetic data (−37.5%)
   and was *worse* than stock YOLO on real rain and snow (+11.7% false alarms). Say it plainly; it's a finding.
7. **What does generalise: camera-invariant evidence trained on real footage.** On intersections it never saw, it gives −25.5%
   false alarms (95% CI −42% to −13%) at equal recall, with human labels. **This is the strongest result to lead with.**
8. **Most real false alarms are on real objects** (wrong class 45%, bad box 21%). A trust gate can only fully fix the
   34% that are hallucinations, and it removes 62% of those.

## Limitations (state them before the panel does)

- **Pseudo ground truth.** YOLO11x on clean frames isn't human annotation. A fix with more time: VIRAT's
  official object annotations (viratdata.org), or hand-labelling about 100 frames to measure the
  pseudo-label error.
- **Scene diversity.** Two of the three videos share a camera, and part of the gain (about 11 points) comes
  from a scene-specific class prior ("boats/cows don't appear in this parking lot"). Report the
  no-class-prior ablation alongside the main number.
- **Synthetic corruptions don't transfer** (see the AAU study). The real-weather gate is trained on one dataset
  (7 intersections in Denmark, one camera model). More real datasets (TSBOW, MOT17 night) would make the real-world claim broader.
- **AAU labels only road users**, and the boat/train hallucinations fall outside them. They are reported separately (15 → 0).
- **Demo clip.** The deployed gate is trained on all three videos, so the demo clip was seen in training.
  The leave-one-video-out tables are the honest generalisation numbers; the demo is for illustration.
- **Latency** is measured on an M3 laptop, not on an edge board. The wrapper is pure OpenCV/NumPy on CPU,
  but a Jetson or Raspberry Pi measurement would make the "edge" claim concrete.

## Code map

| File | Purpose |
|---|---|
| `degrade.py` | 7 reproducible corruptions × 5 severities |
| `quality.py` | Laplacian sharpness, Immerkær noise, blockiness, contrast, exposure |
| `temporal.py` | Persistence of a box across recent frames |
| `tracking.py` | Lightweight IoU tracker → track age, hit rate, confidence mean/std |
| `stream.py` | `StreamState`: per-camera evidence (persistence, tracker, camera-relative quality baseline) |
| `features.py` | Per-detection feature vector + human-readable reasons |
| `gate.py` | Rule gate, unconstrained and physics-constrained logistic gates |
| `matching.py` | IoU, TP/FP/ignore labelling |
| `wrapper.py` | `UncertaintyAwareDetector`, the deployable API |
| `extract.py` / `evaluate.py` | Experiment pipeline and report generator |
| `demo.py` | Side-by-side demo video |
| `api.py` | FastAPI backend: live SSE stream, results, uploads; serves the built UI |
| `datasets.py` / `real_eval.py` | Human-labelled loaders (MOT, YOLO-txt, COCO), ROI masks, false-alarm typing |
| `real_study.py` | AAU study E1–E6 (error anatomy, resolution, transfer, LOIO, mixed, site calibration) |
| `paper_study.py` | Publication study: baselines, ablations, datasets × detectors, cross-dataset, figures |
| `assets/gate_real.json` / `gate_synthetic.json` | Deployed gates, about 2 KB each (`gate_full.json` = synthetic, kept for compatibility) |
| `../ui/` | React + Tailwind + Recharts web app (old VIGIL dashboard kept in `ui/legacy/`) |
