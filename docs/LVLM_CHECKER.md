# VIGIL edge-VLM hallucination checker

This module is VIGIL's real-time hallucination checker. A small vision-language model runs on an edge
device, and every object it claims to see is checked against independent evidence from the same camera.

The earlier Phase 1/2 "captioner" and "verifier" (`src/models/captioner_engine.py`,
`src/models/verifier_engine.py`) were placeholders and contained no real model. This module replaces them
with:

- a real LVLM: SmolVLM-256M or SmolVLM-500M (HuggingFaceTB, Apache-2.0);
- real human labels: AAU RainSnow;
- a real detector: YOLO11n.

Everything here is measured, not simulated.

## What counts as a hallucination

The VLM makes claims about the frame in two ways:

| Claim type | How we get it | Example |
|---|---|---|
| Caption mention | Object words parsed from its one-sentence caption ([claims.py](../uaev/lvlm/claims.py)), with negation handled | "A **bus** waits at the light" → claim `bus` |
| Probe answer | POPE-style questions "Is there a {obj} in the image? Answer yes or no." P(yes) is read from the first answer token | P(yes \| `truck`) = 0.83 → claim `truck` |

A claim is a **hallucination** when the object is not in the frame according to the AAU human labels.

- Frames are masked to each clip's labelled region, so "absent" really means absent.
- Classes with ignore regions in the frame are not scored.
- We also ask about four objects that never occur at these intersections (boat, train, airplane, horse). Any "yes" to those is a hallucination by construction.

## Pipeline (real time)

```
camera ──► YOLO11n on every frame ──► 5-frame evidence window (max per class)
   │                                            │
   └──► SmolVLM on the latest frame (async) ──► claims ──► checker ──► verdict + reason
```

- **Detector (every frame):** YOLO11n is fast and keeps up with the camera. The last 5 processed frames form an evidence window.
- **VLM (asynchronous):** a worker thread captions the newest frame and answers the probes. It is slow (about a second on a Jetson-class GPU), so it lags the camera. The UI shows how many frames old each VLM result is.
- **Checker ([checker.py](../uaev/lvlm/checker.py)):** when a VLM result arrives, each claim gets a feature vector. Features:
  - the VLM's own log-odds;
  - the detector's best confidence, count and total confidence for that class in the window;
  - the best confidence for a confusable vehicle class.

  A sign-constrained logistic model maps these features to P(object really present). Detector and VLM evidence may only *raise* trust. Claims below the threshold are flagged, with a reason such as "no bus found by the detector in this frame" or "the detector sees a different vehicle class here, not a truck". The threshold is set to keep 95% of true claims.
- **Cost:** the check itself takes about 1 ms per claim on a CPU, so it adds nothing to the edge budget.

## Edge devices

[edge.py](../uaev/lvlm/edge.py) describes three boards from their published specs:

- Raspberry Pi 5 8 GB, in fp32 and int8;
- Jetson Orin Nano 8 GB;
- Jetson Nano 4 GB.

For each board it checks two things: whether the VLM, YOLO and checker together fit in RAM after an OS reserve of 1.5 GB, and whether YOLO keeps up with a 10 fps camera. It also reports how often the VLM can refresh.

**Limitation:** the dev machine is an Apple M3, so latencies are **emulated**:

- CPU boards are emulated with the board's thread count;
- GPU boards are emulated with the M3 GPU in fp16.

Every row is marked `emulated`. Memory footprints do carry over. To get real numbers, run the same command on the board:

```bash
python -m uaev.lvlm.edge --out docs/uaev_results/lvlm
```

## How to run

```bash
# benchmark: VLM captions + probes on AAU frames under 7 conditions (resumable)
python -m uaev.lvlm.bench run --models smolvlm-256m smolvlm-500m --per-clip 5
# detector evidence over the same 5-frame window the live system uses
python -m uaev.lvlm.bench window
# metrics, leave-one-intersection-out checker evaluation, deployable checker weights
python -m uaev.lvlm.bench report
# edge-device profiles
python -m uaev.lvlm.edge --out docs/uaev_results/lvlm
# live demo: API + UI, then open the "VLM checker" tab
uvicorn uaev.api:app --port 8000
```

Results are written to [uaev_results/lvlm/LVLM_RESULTS.md](uaev_results/lvlm/LVLM_RESULTS.md) and
`edge_profiles.json`.

## Evaluation protocol

- **Data:** 110 AAU RainSnow frames (5 per clip, 22 clips, 7 intersections), real rain and snow at night and in daytime. Each frame is tested in 7 conditions: clean, and synthetic rain 1/3/5, fog 3, low light 3 and noise 3, added on top.
- **Probe metrics:**
  - hallucination rate = "yes" on absent road objects;
  - "yes" on impossible objects;
  - recall;
  - yes-ratio.
- **Caption metrics:** CHAIR_i (share of object mentions that are hallucinated) and CHAIR_s (share of captions with at least one hallucination).
- **Checker evaluation:**
  - Trained and tested **leave-one-intersection-out**, so it is never tested on an intersection it saw in training.
  - Compared against the VLM's own confidence and against the detector alone.
  - 95% confidence intervals are bootstrapped over clips.
  - The deployed feature set (evidence only, no image-quality cues) was fixed on a 30-frame pilot before the full run.

## Results (110 AAU frames × 7 conditions, human labels)

Full tables: [LVLM_RESULTS.md](uaev_results/lvlm/LVLM_RESULTS.md).

**1. Edge VLMs hallucinate a lot on traffic cameras.**

| | SmolVLM-256M | SmolVLM-500M |
|---|---|---|
| Object claims that are false | 36.6% | 52.6% |
| Captions with ≥1 invented object (CHAIR_s) | 42.0% (61.5% in low light) | 47.6% (61.4% in fog) |
| "Yes" to an absent road object (POPE) | 5.1% (recall 19%) | 26.9% (recall 57%) |
| Median caption / 10 probes (M3 GPU) | 620 ms / 2.5 s | 1.2 s / 2.6 s |

- The 256M model mostly *under*-claims: it rarely says yes, so it misses most objects.
- The 500M model sees more objects, but it also invents far more.
- Typical errors:
  - a person added next to a lone car;
  - trucks added to a scene with a bus;
  - "a bicycle on the road" where there is only a car.

**2. The VLM cannot tell when it is hallucinating.** Its own confidence separates real claims from false ones *worse than chance*: AUROC 0.33 (256M) and 0.45 (500M). It is most confident when it is wrong. A VLM's own score therefore cannot serve as the safety check.

**3. Grounding in the detector restores a usable signal.** AUROC, tested leave-one-intersection-out:

| Score | 256M | 500M |
|---|---|---|
| Checker, 5-frame window (deployed) | 0.688 | 0.664 |
| Checker, single frame | 0.635 | 0.610 |
| Detector alone | 0.705 | 0.625 |
| VLM confidence alone | 0.326 | 0.450 |

- The temporal window adds about 0.05 AUROC over a single frame for both models.

**4. Effect at the deployed threshold (keep 95% of true claims).**

- **500M:**
  - The checker catches 19% of false claims (95% CI 14–24%) and flags 6% of true ones.
  - The false share falls from 52.6% to 48.8%.
  - POPE hallucination on absent road objects falls from 26.9% to 21.1%, while recall falls from 57.1% to 52.5%.
- **256M:** it makes few probe claims, and the checker removes almost nothing at 95%. At a 70% target it catches 61% of false claims, cutting the false share from 36.6% to 23.1%, but it also drops 26% of true claims.

## Edge profiles (emulated on an Apple M3, 12 AAU frames each)

[edge_profiles.json](uaev_results/lvlm/edge_profiles.json). Times are medians. "Claim latency" is the caption plus 10 probes, i.e. how stale a full VLM verdict is.

| Board (emulation) | Model | Caption | 10 probes | YOLO / frame | Check | Claim latency | Memory (approx.) | Fits RAM | YOLO+check at 10 fps |
|---|---|---|---|---|---|---|---|---|---|
| Raspberry Pi 5 8 GB (CPU, 4 thr, fp32) | 256M | 0.54 s | 2.6 s | 33 ms | 2.0 ms | 3.2 s | ~1.5 GB | yes | yes |
| | 500M | 1.5 s | 3.2 s | 40 ms | 2.5 ms | 4.7 s | ~1.9 GB weights | yes | yes |
| Raspberry Pi 5 8 GB (CPU, int8) | 256M | 1.7 s | 7.6 s | 42 ms | 2.7 ms | 9.3 s | ~0.5 GB | yes | yes |
| | 500M | 2.1 s | 7.9 s | 40 ms | 2.5 ms | 10.0 s | ~0.7 GB | yes | yes |
| Jetson Orin Nano 8 GB (GPU, fp16) | 256M | 0.50 s | 1.6 s | 42 ms | 2.7 ms | 2.1 s | ~2.7 GB | yes | yes |
| | 500M | 1.15 s | 1.9 s | 30 ms | 2.7 ms | 3.0 s | ~3.7 GB | yes | yes |
| Jetson Nano 4 GB (GPU, fp16) | 256M | 0.49 s | 1.6 s | 20 ms | 2.4 ms | 2.1 s | ~3.0 GB | **no** (2.5 GB budget) | yes |
| | 500M | 1.16 s | 1.8 s | 28 ms | 2.7 ms | 3.0 s | ~3.7 GB | **no** | yes |

**Reading this:**

- **Every board keeps up with a 10 fps camera.** YOLO plus the checker takes 20–45 ms per frame.
- **The VLM is the bottleneck.** A full set of verdicts takes 2–10 s, so the VLM must run asynchronously, as it does in the live system. The checker itself is about 2–3 ms.
- **int8 on the Pi:** int8 cuts memory roughly 3× but was **slower** in our emulation, because PyTorch's Arm int8 (qnnpack) kernels are not well optimised for these layers. On a real Pi, an int8 ONNX or llama.cpp build would be the next thing to try.
- **Jetson Nano 4 GB:** neither model fits once the OS reserve is counted. The GPU memory figure is the M3 driver's allocation, which overestimates, so this needs confirming on the board.
- **Emulation caveat:** an M3 core is faster than a Pi 5 Cortex-A76, so real Pi latencies will be higher. The M3 GPU is also not an Orin GPU.

## Honest limitations

- **What the checker can and can't do:** it is a *detector-grounded* filter. It only catches hallucinations of objects the detector could have seen.
  - At night and in heavy rain YOLO also misses real objects, so true and false claims look alike. That caps how many hallucinations can be removed without discarding real detections.
  - At rain-5 it catches nothing.
- **Coarse operating points:** many claims have zero detector evidence, so thresholds move in steps. That is why several targets in the trade-off table give the same result.
- **Quality cues:** adding image-quality cues gave slightly higher AUROC on the full data (0.720 / 0.689). We kept the evidence-only model that was chosen before the full run, so the reported numbers are not tuned on the test data.
- **Emulated edge numbers:** see above. Run `python -m uaev.lvlm.edge` on a real board for device latencies.
