"""Tests for the edge-VLM hallucination checker that don't need the VLM weights."""

import numpy as np

from uaev.lvlm.checker import FEATURES, ClaimVerifier, HallucinationChecker, claim_features, detector_evidence
from uaev.lvlm.claims import asserted_objects, extract_claims
from uaev.lvlm.edge import PROFILES
from uaev.lvlm.live import window_evidence


def test_claims_basic_and_plural():
    assert asserted_objects("Two cars and a bus wait while pedestrians cross.") == ["car", "bus", "person"]


def test_claims_negation_and_traffic_light():
    t = "An empty street with no people and no cars, only a traffic light."
    assert asserted_objects(t) == []
    assert all(c.negated for c in extract_claims(t))


def test_claims_impossible_objects_are_kept():
    assert asserted_objects("A boat floats past a truck.") == ["boat", "truck"]


def test_detector_evidence_per_class_and_vehicle_group():
    dets = [(2, 0.8), (2, 0.3), (7, 0.6), (0, 0.05)]
    car = detector_evidence(dets, "car")
    assert car["det_max"] == 0.8 and car["det_other_vehicle"] == 0.6
    assert np.isclose(car["det_count"], np.log1p(2))
    assert detector_evidence(dets, "boat")["det_max"] == 0.0
    assert detector_evidence(dets, "vehicle")["det_max"] == 0.8


def test_window_evidence_takes_max_over_recent_frames():
    w = [[(2, 0.2)], [], [(2, 0.7)]]
    assert window_evidence(w, "car")["det_max"] == 0.7
    assert window_evidence([], "car")["det_max"] == 0.0


def _synthetic_claims(n=600, seed=0):
    rng = np.random.default_rng(seed)
    present = rng.random(n) < 0.6
    rows = []
    for p in present:
        det = {"det_max": rng.uniform(0.4, 0.9) if p else rng.uniform(0, 0.2), "det_count": float(p), "det_sum": 0.0,
               "det_other_vehicle": 0.0}
        det["det_sum"] = det["det_max"]
        f = claim_features(rng.uniform(0.5, 1.0), det, {"brightness": 0.4, "sharpness": 5.0, "noise": 2.0})
        rows.append([f[k] for k in FEATURES])
    return np.array(rows), present.astype(int)


def test_verifier_learns_and_keeps_true_claims():
    X, y = _synthetic_claims()
    v = ClaimVerifier().fit(X, y, keep_true=0.95)
    s = v.score(X)
    assert (s[y == 1] >= v.threshold).mean() >= 0.94
    assert (s[y == 0] < v.threshold).mean() > 0.8
    w = dict(zip(FEATURES, v.coef))
    assert w["det_max"] >= 0 and w["vlm_logit"] >= 0  # sign constraints hold


def test_checker_flags_unsupported_claim_with_reason(tmp_path):
    X, y = _synthetic_claims()
    p = tmp_path / "v.json"
    ClaimVerifier().fit(X, y).save(p)
    chk = HallucinationChecker(ClaimVerifier.load(p))
    frame = np.full((240, 320, 3), 120, np.uint8)
    out = {v.obj: v for v in chk.check(frame, [(2, 0.85)], {"car": 0.9, "bus": 0.9},
                                        quality={"brightness": 0.4, "sharpness": 5.0, "noise": 2.0})}
    assert not out["car"].hallucination
    assert out["bus"].hallucination and "detector" in out["bus"].reason


def test_edge_profiles_have_specs():
    for p in PROFILES.values():
        assert p["ram_gb"] > 0 and p["backend"] in ("cpu", "gpu") and p["specs"]
