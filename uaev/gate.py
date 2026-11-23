"""Gates that turn per-detection evidence into a trust score and a keep / suppress decision.

* ConfidenceGate - plain YOLO confidence (the baseline every result is compared to)
* RuleGate       - hand-designed "degradation index" that raises the confidence bar
                   on degraded crops (the original Gemini-style idea)
* LearnedGate    - standardized logistic regression over the evidence features.
                   Inference is pure NumPy (one dot product), so it runs anywhere.

All gates share: score(df) -> trust score in [0,1] (higher = more likely a real
object), plus `threshold`. A detection is kept if score >= threshold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np


def _col(df, name) -> np.ndarray:
    return np.asarray(df[name], dtype=np.float64)


def retain_threshold(scores: np.ndarray, labels: np.ndarray, retain: float) -> float:
    """Highest threshold that keeps at least `retain` fraction of true positives."""
    tp_scores = np.sort(np.asarray(scores)[np.asarray(labels) == 1])
    if len(tp_scores) == 0:
        return 0.5
    k = int(np.floor((1.0 - retain) * len(tp_scores)))
    return float(tp_scores[min(k, len(tp_scores) - 1)])


class ConfidenceGate:
    name = "yolo_conf"

    def __init__(self, threshold: float = 0.25):
        self.threshold = threshold

    def fit(self, df, labels, retain: Optional[float] = None) -> "ConfidenceGate":
        if retain is not None:
            self.threshold = retain_threshold(self.score(df), labels, retain)
        return self

    def score(self, df) -> np.ndarray:
        return _col(df, "conf")


# Direction: +1 means "larger value = more degraded"
_RULE_TERMS = {"c_lap": -1, "c_noise": +1, "c_contrast": -1, "c_dark": +1,
               "f_noise": +1, "f_contrast": -1, "f_block": +1, "f_lap": -1}


class RuleGate:
    """score = conf - k * D, with D = mean of positive z-scores of degradation cues,
    where z is measured relative to statistics of clean (undegraded) frames."""

    name = "rule_quality"

    def __init__(self):
        self.ref_mean: Dict[str, float] = {}
        self.ref_std: Dict[str, float] = {}
        self.k = 0.0
        self.threshold = 0.25

    def degradation(self, df) -> np.ndarray:
        zs = []
        for f, sign in _RULE_TERMS.items():
            z = sign * (_col(df, f) - self.ref_mean[f]) / self.ref_std[f]
            zs.append(np.clip(z, 0, None))
        return np.mean(zs, axis=0)

    def score(self, df) -> np.ndarray:
        return np.clip(_col(df, "conf") - self.k * self.degradation(df), 0, 1)

    def fit(self, df, labels, clean_mask: np.ndarray, retain: float = 0.95) -> "RuleGate":
        ref = df[clean_mask] if clean_mask.any() else df
        for f in _RULE_TERMS:
            v = _col(ref, f)
            self.ref_mean[f] = float(v.mean())
            self.ref_std[f] = float(v.std() + 1e-6)
        labels = np.asarray(labels)
        best = None
        for k in (0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
            self.k = k
            s = self.score(df)
            thr = retain_threshold(s, labels, retain)
            fp = int(((s >= thr) & (labels == 0)).sum())
            if best is None or fp < best[0]:
                best = (fp, k, thr)
        _, self.k, self.threshold = best
        return self


# Physical prior on how evidence may move trust. +1: coefficient must be >= 0
# (more of this can only raise trust), -1: must be <= 0. Features not listed are free.
# This stops the gate from learning shortcuts like "noisy frame => trust more",
# which held in the training mix but broke on unseen corruptions.
PHYSICS_SIGNS = {
    "conf": +1, "persist": +1, "persist_iou": +1,
    "c_lap": +1, "f_lap": +1, "f_contrast": +1, "f_bright": +1,
    "c_noise": -1, "f_noise": -1, "f_block": -1, "c_dark": -1, "c_sat": -1,
    # v2 evidence
    "trk_age": +1, "trk_hit_rate": +1, "trk_conf_mean": +1, "trk_conf_std": -1,
    "cam_lap": +1, "cam_noise": -1, "cam_contrast": +1, "cam_block": -1, "rel_noise": -1,
}


def _fit_sign_constrained_logreg(Z: np.ndarray, y: np.ndarray, features: List[str], C: float):
    """L2-regularised logistic regression with per-coefficient sign bounds (L-BFGS-B)."""
    from scipy.optimize import minimize

    n, d = Z.shape
    yy = y.astype(np.float64)

    def loss(theta):
        w, b = theta[:d], theta[d]
        z = Z @ w + b
        # log(1 + e^z) - y z, numerically stable
        l = np.logaddexp(0.0, z) - yy * z
        p = 1.0 / (1.0 + np.exp(-z))
        g = p - yy
        grad = np.empty(d + 1)
        grad[:d] = Z.T @ g + w / C
        grad[d] = g.sum()
        return l.sum() + 0.5 * (w @ w) / C, grad

    bounds = []
    for f in features:
        sign = PHYSICS_SIGNS.get(f, 0)
        bounds.append((0.0, None) if sign > 0 else (None, 0.0) if sign < 0 else (None, None))
    bounds.append((None, None))  # intercept
    res = minimize(loss, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 2000})
    return res.x[:d].astype(np.float64), float(res.x[d])


@dataclass
class LearnedGate:
    features: List[str]
    mean: np.ndarray = field(default=None)
    std: np.ndarray = field(default=None)
    coef: np.ndarray = field(default=None)
    intercept: float = 0.0
    threshold: float = 0.5
    name: str = "learned"
    z_clip: float = 3.0  # bound each feature's influence so unseen conditions can't blow up the score
    physics: bool = False  # sign-constrain degradation cues (see PHYSICS_SIGNS)

    def fit(self, df, labels, retain: Optional[float] = 0.95, C: float = 1.0) -> "LearnedGate":
        X = np.column_stack([_col(df, f) for f in self.features])
        y = np.asarray(labels)
        self.mean = X.mean(axis=0)
        self.std = X.std(axis=0) + 1e-6
        Z = self._z(X)
        if self.physics:
            self.coef, self.intercept = _fit_sign_constrained_logreg(Z, y, self.features, C)
        else:
            from sklearn.linear_model import LogisticRegression

            clf = LogisticRegression(C=C, max_iter=2000)
            clf.fit(Z, y)
            self.coef = clf.coef_[0].astype(np.float64)
            self.intercept = float(clf.intercept_[0])
        if retain is not None:
            self.threshold = retain_threshold(self.score(df), y, retain)
        return self

    def _z(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.mean) / self.std, -self.z_clip, self.z_clip)

    def score_matrix(self, X: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-(self._z(X) @ self.coef + self.intercept)))

    def score(self, df) -> np.ndarray:
        return self.score_matrix(np.column_stack([_col(df, f) for f in self.features]))

    def explain(self, x: Sequence[float], top: int = 2) -> List[str]:
        """Names of the features pushing this detection hardest towards 'suppress'."""
        contrib = self._z(np.asarray(x, np.float64)) * self.coef
        order = np.argsort(contrib)
        return [self.features[i] for i in order[:top] if contrib[i] < 0]

    def to_json(self) -> Dict:
        return {"features": self.features, "mean": self.mean.tolist(), "std": self.std.tolist(),
                "coef": self.coef.tolist(), "intercept": self.intercept, "threshold": self.threshold,
                "name": self.name, "z_clip": self.z_clip,
                "physics": self.physics}

    def save(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(self.to_json(), f, indent=2)

    @classmethod
    def load(cls, path: str) -> "LearnedGate":
        with open(path) as f:
            d = json.load(f)
        return cls(features=d["features"], mean=np.array(d["mean"]), std=np.array(d["std"]),
                   coef=np.array(d["coef"]), intercept=d["intercept"], threshold=d["threshold"],
                   name=d.get("name", "learned"), z_clip=d.get("z_clip", 3.0), physics=d.get("physics", False))
