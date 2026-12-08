"""Grounded hallucination checker for an edge VLM.

Every object the VLM claims (in a caption, or by answering "yes" to a probe) is checked against
independent evidence from the same frame: a real-time detector (YOLO), how confident the VLM
itself was, and simple image-quality cues. A small sign-constrained logistic model turns that
evidence into P(object really present); claims below the threshold are flagged as hallucinations,
with a reason.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from .claims import COCO_ID, VEHICLE_GROUP

FEATURES = ["vlm_logit", "det_max", "det_count", "det_sum", "det_other_vehicle", "brightness", "sharpness", "noise"]
EVIDENCE = ["vlm_logit", "det_max", "det_count", "det_sum", "det_other_vehicle"]
# evidence for presence may only raise trust; quality cues and the confusable-class cue are free
SIGNS = {"vlm_logit": +1, "det_max": +1, "det_count": +1, "det_sum": +1}
ASSETS = Path(__file__).resolve().parents[1] / "assets"


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return float(np.log(p / (1 - p)))


def detector_evidence(dets: Iterable, obj: str) -> Dict[str, float]:
    """dets: objects with .cls and .conf (uaev.detector.Detection), or (cls, conf) tuples."""
    pairs = [(d.cls, d.conf) if hasattr(d, "cls") else (int(d[0]), float(d[1])) for d in dets]
    if obj == "vehicle":
        ids = {COCO_ID[o] for o in VEHICLE_GROUP}
        others: set = set()
    else:
        ids = {COCO_ID[obj]} if obj in COCO_ID else set()
        others = {COCO_ID[o] for o in VEHICLE_GROUP if o != obj} if obj in VEHICLE_GROUP else set()
    mine = [c for k, c in pairs if k in ids]
    oth = [c for k, c in pairs if k in others]
    return {"det_max": max(mine, default=0.0), "det_count": float(np.log1p(sum(c >= 0.25 for c in mine))),
            "det_sum": float(sum(mine)), "det_other_vehicle": max(oth, default=0.0)}


def quality_evidence(frame_bgr: np.ndarray) -> Dict[str, float]:
    from ..quality import frame_quality

    q = frame_quality(frame_bgr)
    return {"brightness": float(q.brightness) / 255.0, "sharpness": float(np.log1p(q.lap_var)),
            "noise": float(q.noise)}


def claim_features(p_yes: float, det: Dict[str, float], qual: Dict[str, float]) -> Dict[str, float]:
    return {"vlm_logit": _logit(p_yes), **det, **qual}


def _fit(Z: np.ndarray, y: np.ndarray, features: List[str], C: float = 1.0):
    from scipy.optimize import minimize

    d = Z.shape[1]
    yy = y.astype(float)

    def loss(th):
        w, b = th[:d], th[d]
        z = Z @ w + b
        p = 1 / (1 + np.exp(-z))
        g = p - yy
        return (np.logaddexp(0, z) - yy * z).sum() + 0.5 * w @ w / C, np.r_[Z.T @ g + w / C, g.sum()]

    bounds = [(0.0, None) if SIGNS.get(f, 0) > 0 else (None, None) for f in features] + [(None, None)]
    r = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": 2000})
    return r.x[:d], float(r.x[d])


@dataclass
class ClaimVerifier:
    mean: Optional[np.ndarray] = None
    std: Optional[np.ndarray] = None
    coef: Optional[np.ndarray] = None
    intercept: float = 0.0
    threshold: float = 0.5
    features: List[str] = field(default_factory=lambda: list(FEATURES))

    def _z(self, X):
        return np.clip((X - self.mean) / self.std, -3, 3)

    def fit(self, X: np.ndarray, present: np.ndarray, keep_true: float = 0.95) -> "ClaimVerifier":
        """present: 1 if the claimed object is really in the frame. The threshold keeps `keep_true`
        of the correct claims on the training data."""
        X = np.asarray(X, float)
        self.mean, self.std = X.mean(0), X.std(0) + 1e-6
        self.coef, self.intercept = _fit(self._z(X), np.asarray(present), self.features)
        s = self.score(X)
        true_scores = s[np.asarray(present) == 1]
        self.threshold = float(np.quantile(true_scores, 1 - keep_true)) if len(true_scores) else 0.5
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        z = self._z(np.asarray(X, float)) @ self.coef + self.intercept
        return 1 / (1 + np.exp(-z))

    def row(self, feats: Dict[str, float]) -> np.ndarray:
        return np.array([[feats[f] for f in self.features]], float)

    def explain(self, feats: Dict[str, float], obj: str) -> str:
        if feats["det_max"] < 0.10:
            if feats.get("det_other_vehicle", 0) >= 0.25:
                return f"detector sees a different vehicle class here, not a {obj}"
            return f"no {obj} found by the detector in this frame"
        z = self._z(self.row(feats))[0] * self.coef
        k = int(np.argmin(z))  # the cue that pulled trust down most
        names = {"vlm_logit": "the VLM itself was unsure", "det_max": f"only a weak {obj} detection",
                 "det_count": f"too few {obj} detections", "det_sum": f"weak {obj} evidence overall",
                 "det_other_vehicle": "the detector prefers another vehicle class",
                 "brightness": "frame too dark to confirm", "sharpness": "frame too blurred to confirm",
                 "noise": "frame too noisy to confirm"}
        return names.get(self.features[k], "weak evidence")

    def to_json(self) -> dict:
        return {"features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept, "threshold": self.threshold}

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=1))

    @classmethod
    def load(cls, path=None) -> "ClaimVerifier":
        d = json.loads(Path(path or ASSETS / "claim_verifier.json").read_text())
        return cls(mean=np.array(d["mean"]), std=np.array(d["std"]), coef=np.array(d["coef"]),
                   intercept=d["intercept"], threshold=d["threshold"], features=d["features"])


@dataclass
class Verdict:
    obj: str
    source: str          # "caption" or "probe"
    p_yes: float         # VLM's own confidence
    p_real: float        # checker: P(object really present)
    hallucination: bool
    reason: str
    evidence: Dict[str, float]


class HallucinationChecker:
    """Checks VLM claims for one frame. `dets` are the detector's boxes for the same frame (or the
    union over a short window in live use, which makes the evidence temporal)."""

    def __init__(self, verifier: Optional[ClaimVerifier] = None):
        self.verifier = verifier or ClaimVerifier.load()

    def check(self, frame_bgr: np.ndarray, dets: Sequence, claims: Dict[str, float], source: str = "probe",
              quality: Optional[Dict[str, float]] = None) -> List[Verdict]:
        """claims: object -> VLM P(yes) (use 1.0 for an object asserted in a caption)."""
        qual = quality or quality_evidence(frame_bgr)
        out = []
        for obj, p in claims.items():
            if obj not in COCO_ID and obj != "vehicle":
                continue
            f = claim_features(p, detector_evidence(dets, obj), qual)
            s = float(self.verifier.score(self.verifier.row(f))[0])
            bad = s < self.verifier.threshold
            out.append(Verdict(obj, source, float(p), s, bad, self.verifier.explain(f, obj) if bad else "confirmed by "
                               f"the detector (conf {f['det_max']:.2f})" if f["det_max"] >= 0.10 else "no detector support yet (not contradicted)", f))
        return out
