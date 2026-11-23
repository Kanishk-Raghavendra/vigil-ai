"""Unit tests for the UAEV wrapper. No model weights or videos needed."""

import numpy as np
import pandas as pd
import pytest

from uaev.degrade import CORRUPTIONS, apply_corruption
from uaev.detector import Detection
from uaev.evaluate import ece, leave_one_video_out, summarize
from uaev.features import FEATURE_SETS, detection_features
from uaev.gate import LearnedGate, RuleGate, retain_threshold
from uaev.matching import FP, IGNORE, TP, iou_matrix, label_detections
from uaev.quality import blockiness, crop_quality, frame_quality, laplacian_variance, noise_sigma
from uaev.temporal import PersistenceTracker


@pytest.fixture(scope="module")
def scene():
    """Textured synthetic 'CCTV' frame: gradient background plus rectangles."""
    rng = np.random.default_rng(0)
    h, w = 360, 640
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = np.linspace(60, 180, w, dtype=np.uint8)[None, :, None]
    for _ in range(25):
        x, y = rng.integers(0, w - 60), rng.integers(0, h - 40)
        img[y:y + rng.integers(10, 40), x:x + rng.integers(10, 60)] = rng.integers(0, 255, 3)
    return img


# ---------------------------------------------------------------- degradations

@pytest.mark.parametrize("name", list(CORRUPTIONS))
def test_corruption_shape_dtype_and_determinism(scene, name):
    a = apply_corruption(scene, name, 3, seed=7)
    b = apply_corruption(scene, name, 3, seed=7)
    assert a.shape == scene.shape and a.dtype == np.uint8
    assert np.array_equal(a, b), "same seed must give identical output"
    assert not np.array_equal(a, scene)


def test_clean_is_identity_copy(scene):
    out = apply_corruption(scene, "clean", 0)
    assert np.array_equal(out, scene) and out is not scene


def test_bad_severity_and_name(scene):
    with pytest.raises(ValueError):
        apply_corruption(scene, "fog", 9)
    with pytest.raises(KeyError):
        apply_corruption(scene, "snowstorm", 1)


# ---------------------------------------------------------------- quality metrics

def test_blur_lowers_sharpness_monotonically(scene):
    gray = lambda im: im.mean(axis=2).astype(np.uint8)
    vals = [laplacian_variance(gray(scene))] + [
        laplacian_variance(gray(apply_corruption(scene, "defocus_blur", s))) for s in (1, 3, 5)]
    assert all(a > b for a, b in zip(vals, vals[1:])), vals


def test_noise_estimate_tracks_true_sigma():
    flat = np.full((256, 256), 128, np.uint8)
    rng = np.random.default_rng(1)
    for sigma in (5, 15, 30):
        noisy = np.clip(flat + rng.normal(0, sigma, flat.shape), 0, 255).astype(np.uint8)
        assert abs(noise_sigma(noisy) - sigma) / sigma < 0.15


def test_jpeg_raises_blockiness(scene):
    g = lambda im: im.mean(axis=2).astype(np.uint8)
    assert blockiness(g(apply_corruption(scene, "jpeg", 5))) > blockiness(g(scene)) + 0.1


def test_low_light_and_fog_change_brightness_and_contrast(scene):
    base = frame_quality(scene)
    dark = frame_quality(apply_corruption(scene, "low_light", 5))
    foggy = frame_quality(apply_corruption(scene, "fog", 5))
    assert dark.brightness < base.brightness * 0.5
    assert foggy.contrast < base.contrast * 0.6


def test_crop_quality_handles_out_of_frame_and_tiny_boxes(scene):
    q = crop_quality(scene, [-50, -50, 30, 30])
    assert all(np.isfinite(v) for v in q.values())
    tiny = crop_quality(scene, [10, 10, 10, 10])
    assert tiny["c_dark"] == 1.0  # degenerate box -> worst-case values, no crash


# ---------------------------------------------------------------- matching

def test_iou_matrix_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 1 / 3, 0.0], atol=1e-6)
    assert iou_matrix(np.zeros((0, 4)), b).shape == (0, 3)


def test_label_detections_greedy_class_aware_and_ignore():
    gt = np.array([[0, 0, 10, 10]])
    preds = np.array([[0, 0, 10, 10], [1, 1, 10, 10], [0, 0, 10, 10], [50, 50, 60, 60]])
    cls = np.array([2, 2, 8, 0])           # second car is a duplicate; class 8 ("boat") mismatches
    conf = np.array([0.9, 0.8, 0.95, 0.5])
    ign = np.array([[50, 50, 60, 60]])
    labels = label_detections(preds, cls, conf, gt, np.array([2]), ign, np.array([0]))
    assert labels.tolist() == [TP, FP, FP, IGNORE]


def test_label_detections_empty_inputs():
    assert label_detections(np.zeros((0, 4)), [], [], np.zeros((0, 4)), []).shape == (0,)
    out = label_detections(np.array([[0, 0, 5, 5]]), [0], [0.5], np.zeros((0, 4)), [])
    assert out.tolist() == [FP]


# ---------------------------------------------------------------- temporal

def test_persistence_rewards_stable_boxes_and_penalises_flicker():
    tr = PersistenceTracker(history=3)
    box = np.array([[100, 100, 150, 200]], np.float32)
    first, _ = tr.step(box, [0])
    assert first[0] == 0.5  # unknown with no history
    for _ in range(3):
        tr.step(box + 2, [0])
    stable, _ = tr.score(box, [0])
    ghost, _ = tr.score(np.array([[400, 50, 430, 90]], np.float32), [0])
    wrong_cls, _ = tr.score(box, [8])
    assert stable[0] == 1.0 and ghost[0] == 0.0 and wrong_cls[0] == 0.0


# ---------------------------------------------------------------- features & gates

def test_detection_features_complete_and_finite(scene):
    from uaev.stream import StreamState

    d = Detection(bbox=np.array([100, 100, 200, 180], np.float32), conf=0.6, cls=2, name="car")
    base = detection_features(scene, d, frame_quality(scene), 0.75, 0.6)
    assert set(FEATURE_SETS["full"]) <= set(base)
    state = StreamState()
    for _ in range(3):
        rows, _ = state.step(scene, [d])
    for names in FEATURE_SETS.values():  # stream features cover every set
        assert set(names) <= set(rows[0])
    assert all(np.isfinite(v) for v in rows[0].values())
    assert rows[0]["trk_age"] > 0.3 and rows[0]["trk_hit_rate"] == 1.0


def _toy_table(n=600, seed=0):
    """Real detections: high conf, sharp, persistent. Hallucinations: noisy, flickering."""
    rng = np.random.default_rng(seed)
    y = rng.random(n) < 0.6
    cols = {f: rng.normal(0, 1, n) for f in sorted({f for fs in FEATURE_SETS.values() for f in fs})}
    cols["conf"] = np.clip(np.where(y, 0.55, 0.40) + rng.normal(0, 0.15, n), 0.1, 1)
    cols["persist"] = np.clip(np.where(y, 0.85, 0.25) + rng.normal(0, 0.15, n), 0, 1)
    cols["c_noise"] = np.where(y, 0.1, 0.5) + rng.normal(0, 0.1, n)
    df = pd.DataFrame(cols)
    df["label"] = y.astype(int)
    df["corruption"] = np.where(rng.random(n) < 0.3, "clean", "gaussian_noise")
    df["severity"] = np.where(df["corruption"] == "clean", 0, 3)
    df["video"] = rng.choice(["a", "b", "c"], n)
    return df


def test_track_featurizer_separates_stable_object_from_flicker():
    from uaev.tracking import TrackFeaturizer

    tr = TrackFeaturizer()
    car = np.array([[100, 100, 160, 140]], np.float32)
    for t in range(6):
        f = tr.step(car + t, [2], [0.8])
    stable = f[0]
    ghost = tr.step(np.vstack([car + 6, [[400, 10, 420, 30]]]), [2, 8], [0.8, 0.4])[1]
    assert stable["trk_age"] > ghost["trk_age"]
    assert stable["trk_conf_mean"] > ghost["trk_conf_mean"]
    assert ghost["trk_age"] == 1 / 8


def test_camera_baseline_is_relative():
    from uaev.quality import FrameQuality
    from uaev.stream import CameraBaseline

    cb = CameraBaseline(window=50)
    for _ in range(20):
        out = cb.step(FrameQuality(lap_var=500, noise=2, brightness=120, contrast=40, blockiness=1.0))
    assert abs(out["cam_noise"]) < 1e-9
    worse = cb.step(FrameQuality(lap_var=500, noise=20, brightness=120, contrast=40, blockiness=1.0))
    assert worse["cam_noise"] > 0.3


def test_retain_threshold_keeps_requested_share():
    s = np.linspace(0, 1, 101)
    y = np.ones(101, int)
    thr = retain_threshold(s, y, 0.9)
    assert abs((s >= thr).mean() - 0.9) < 0.02


def test_learned_gate_beats_confidence_and_roundtrips(tmp_path):
    df = _toy_table()
    y = df["label"].to_numpy()
    gate = LearnedGate(features=FEATURE_SETS["full"]).fit(df, y, retain=0.9)
    keep = gate.score(df) >= gate.threshold
    conf_keep = df["conf"].to_numpy() >= retain_threshold(df["conf"].to_numpy(), y, 0.9)
    assert ((y == 0) & keep).sum() < ((y == 0) & conf_keep).sum()
    p = tmp_path / "g.json"
    gate.save(str(p))
    again = LearnedGate.load(str(p))
    np.testing.assert_allclose(again.score(df), gate.score(df))
    # explanation for a hallucination-like row names a real feature
    bad = df[df["label"] == 0].iloc[0][gate.features].to_numpy(float)
    assert set(gate.explain(bad)) <= set(gate.features)


def test_rule_gate_fits_and_scores_in_range():
    df = _toy_table()
    g = RuleGate().fit(df, df["label"].to_numpy(), clean_mask=(df["corruption"] == "clean").to_numpy())
    s = g.score(df)
    assert s.min() >= 0 and s.max() <= 1 and g.k >= 0


def test_leave_one_video_out_and_summary():
    df = _toy_table()
    res = leave_one_video_out(df, 1.0)
    assert len(res) == len(df) and "keep_learned_full" in res
    frames = pd.DataFrame({"num_gt": [df["label"].sum()]})
    sm = summarize(res, frames, res["keep_learned_full"].to_numpy())
    assert 0 <= sm["precision"] <= 1 and 0 <= sm["recall"] <= 1


def test_ece_perfect_and_bad_calibration():
    y = np.array([0, 0, 1, 1])
    assert ece(np.array([0.0, 0.0, 1.0, 1.0]), y) == 0.0
    assert ece(np.array([1.0, 1.0, 0.0, 0.0]), y) == 1.0


# ---------------------------------------------------------------- end-to-end wrapper

class _StubDetector:
    """Stands in for YOLO inside tests only: a stable car plus a flickering ghost."""

    def __init__(self):
        self.t = 0
        self.last_latency_ms = 0.0

    def __call__(self, frame):
        self.t += 1
        dets = [Detection(np.array([100, 100, 200, 180], np.float32), 0.7, 2, "car")]
        if self.t % 2 == 0:
            x = 50 + 97 * self.t % 400
            dets.append(Detection(np.array([x, 20, x + 30, 60], np.float32), 0.3, 8, "boat"))
        return dets


def test_wrapper_end_to_end_suppresses_flicker(scene):
    from uaev.wrapper import UncertaintyAwareDetector

    df = _toy_table()
    gate = LearnedGate(features=FEATURE_SETS["full"]).fit(df, df["label"].to_numpy(), retain=0.9)
    w = UncertaintyAwareDetector(gate, detector=_StubDetector())
    results = [w.process(scene) for _ in range(8)]
    last = results[-1]
    car = [g for g in last.detections if g.det.name == "car"][0]
    ghost = [g for g in last.detections if g.det.name == "boat"][0]
    assert car.trust > ghost.trust
    assert last.wrapper_ms >= 0 and set(last.frame_quality) >= {"noise", "lap_var"}
    if not ghost.kept:
        assert ghost.reasons, "suppressed detections must carry a reason"
