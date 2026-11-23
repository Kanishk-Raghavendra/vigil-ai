# Paper outline (draft)

**Working title:** *What transfers? Robust false-alarm filtering for edge object detectors in real bad weather*

**Target venues (realistic):** IEEE AVSS; a CVPR/ICCV/WACV workshop on adverse weather or edge vision; ICIP; *Pattern
Recognition Letters* or *IEEE Access*. Main-track CVPR/ICCV is out of scope for this study size.

All numbers below come from `docs/uaev_results/paper/` and `docs/uaev_results/` (regenerate with the commands in
`uaev/README.md`).

---

## Abstract (draft)

Edge detectors on CCTV raise false alarms in bad weather, and learned post-hoc filters are a cheap fix. We test how
well such filters actually transfer, using two human-labelled real datasets (AAU RainSnow: rain and snow, 7
intersections; MOT17: 7 street scenes including night and moving cameras) and two detectors (YOLO11n, YOLOv8n).

Training on synthetic corruptions looks strong on synthetic tests (−37.5% false alarms), but on real rain and snow it is
*worse* than the detector's own confidence. A MetaDetect-style meta-classifier is the strongest filter within a
dataset, cutting false alarms at equal true positives by 35–59% on unseen AAU intersections, but it collapses across
datasets (+85% to +199%).

We propose UAEV: a physics-constrained logistic gate. Each degradation cue can only lower trust. It combines
camera-invariant image evidence (quality relative to the frame and to the camera's own rolling baseline), IoU-track
statistics and box cues.

UAEV is the only method that improves in every cross-dataset direction: −7% to −22% false alarms at equal true
positives, significant in 1 of 4. Within AAU it cuts false alarms by 25–45%. Thresholds of every learned filter fail to
transfer across datasets, so operating points must be recalibrated per site. An error analysis shows that most
real-world false alarms sit on real objects (wrong class or poor localisation), which no trust filter can fix.

## Contributions
1. **A transfer-focused evaluation protocol for false-alarm filters.** It uses leave-one-site-out and
   cross-dataset splits on human-labelled bad-weather footage, matched-recall thresholds set only on training data,
   and per-fold threshold-free comparisons (scores from different folds are never pooled) with bootstrap CIs. It also
   handles dataset-specific label semantics: region masks, placeholder boxes, unlabelled classes.
2. **Negative results that matter for practice.**
   - (a) Synthetic-corruption training doesn't transfer to real weather.
   - (b) Strong meta-classifiers learn scene geometry and collapse across datasets.
   - (c) Learned thresholds don't transfer across datasets.
   - (d) A quality-only "suppress when degraded" rule gives zero gain.
3. **UAEV**, a physics-constrained, camera-invariant gate with the best worst-case behaviour across datasets.
   Inference is one dot product per box, and its features add about 6.5 ms per frame on CPU.
4. **Error anatomy of real false alarms.**
   - AAU: wrong class 45%, background 34%, poor box 21%.
   - MOT17: poor box about 63%, background about 35%.

   This bounds what any post-hoc filter can achieve.

## Sections and what goes in them

### 1. Introduction
Alert fatigue in CCTV, and edge constraints. Post-hoc filters are attractive because there's no retraining. Then the
question: do they work on real bad weather and new cameras?

### 2. Related work
Cite at least:
- **Learned false-positive and meta classification:** MetaDetect (Schubert et al., 2021); time-dynamic MetaDetect.
- **Detection robustness benchmarks:** COCO-C (Michaelis et al., 2019); ImageNet-C (Hendrycks & Dietterich, 2019).
- **Uncertainty in detection:** MC-dropout; deep ensembles; calibration and temperature scaling (Guo et al., 2017; Kuppers et al., 2020).
- **Tracking-based confirmation:** SORT and ByteTrack.
- **Adverse-weather detection datasets:** AAU RainSnow (Bahnsen & Moeslund, 2018); DAWN; ACDC; TSBOW.
- **Monotone / shape-constrained learning.**
- **No-reference image quality:** Laplacian variance; Immerkær noise estimation.

### 3. Method (UAEV)
- **Evidence.**
  - Within-frame relative quality: sharpness, noise, contrast, brightness of the box relative to its frame.
  - Camera-relative quality: the frame against a 30-second rolling median per camera.
  - IoU-tracker statistics: age, hit rate, confidence mean and standard deviation.
  - Persistence.
  - Box cues: geometry and neighbour overlap.
- **Gate.** L2 logistic regression with sign bounds (L-BFGS-B) and z-clipping. The sign table is in `uaev/gate.py:PHYSICS_SIGNS`.
- **Deployment.** A threshold calibrated to stock recall; a per-site recalibration recommendation.

### 4. Experimental setup
- **Data.** AAU RainSnow (2,198 frames, 11,794 objects, 22 clips, 7 sites). MOT17Det train (7 sequences, 2,018 frames at about 10 fps, 30,921 pedestrians).
- **Detectors.** YOLO11n and YOLOv8n at 640 px.
- **Baselines.** Tuned confidence; per-class Platt calibration; k-hit track confirmation; MetaDetect-style gradient boosting (post-NMS analogue: say so explicitly).
- **Protocol.** Leave-one-group-out; out-of-fold threshold calibration; metrics; bootstrap units (AAU: clips; MOT17: 3-second blocks).
- **Synthetic study** (motivation): VIRAT with 7 corruptions × 3 severities, leave-one-video-out.

### 5. Results
- **Table 1.** Synthetic study: −37.5% false alarms, and the unseen-corruption shortcut finding (+93% → +1%). Source: `docs/uaev_results/REPORT.md`.
- **Table 2.** Synthetic → real (AAU): every synthetic-trained gate is worse than confidence. Source: `docs/uaev_results/real/STUDY.md` (E3).
- **Figure 1** (`fig_robustness.png`). Within vs across datasets, equal-TP false-alarm change: **the headline figure**.
- **Table 3.** Full leave-one-group-out results per (dataset, detector, label set), with deployed-threshold CIs. Source: `PAPER_RESULTS.md`.
- **Table 4.** Cross-dataset results, including threshold collapse (learned methods' recall swings by up to −94% when thresholds are carried across datasets).
- **Table 5.** Ablations: tracker only, image only, no sign constraint, class prior, boosted trees.
- **Figure 2.** Error anatomy (wrong class / poor box / background) and the share each method removes.
- **Latency.** YOLO11n at 22.9 ms vs wrapper at 6.5 ms per frame on an Apple M3. **An edge board is still needed.**

### 6. Discussion and limitations (write these honestly)
- Within MOT17 leave-one-sequence-out, every learned method except MetaDetect and boosted UAEV is worse than
  confidence (UAEV: +9% to +15%). The likely cause is 6 very heterogeneous training sequences (moving cameras, 640 to
  1920 px). Notably, UAEV trained on AAU transfers to MOT17 *better* (−7% to −13%) than UAEV trained on MOT17 itself.
- 3 of the 4 cross-dataset improvements have CIs touching zero. The claim is robustness (never catastrophic), not a large gain.
- The MetaDetect re-implementation is post-NMS only.
- There are two datasets and two detectors from one family (YOLO).
- No measurement yet on a Jetson or Raspberry Pi.

### 7. Conclusion

## Still to do before submission
- [ ] Third real dataset: TSBOW (rain/snow/haze/night CCTV; access by form), or BDD100K weather splits.
- [ ] Third detector from a different family: RT-DETR or SSD-MobileNet.
- [ ] Faithful MetaDetect with pre-NMS candidate statistics, or an explicit note in the paper.
- [ ] Edge-device latency and power (Jetson Orin Nano or Raspberry Pi 5).
- [ ] Equal-TP bootstrap CIs for the leave-one-group-out tables. Currently they exist for cross-dataset only, and the deployed-threshold CIs exist everywhere.
- [ ] Figure 2 (error anatomy) as a stand-alone plot.
