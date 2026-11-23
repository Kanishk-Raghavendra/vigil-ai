import numpy as np
from typing import List, Dict, Any, Tuple
from src.api.schemas import SpatialClaim, FrameAuditResult

class SpatialDecisionEngine:
    """Dynamic threshold calibration & multi-axis spatial decision engine."""
    
    def __init__(self, mode: str = "balanced"):
        self.mode = mode.lower()
        self.alpha = 0.5 if self.mode == "balanced" else 0.2
        self.min_thresh = 0.20
        self.max_thresh = 0.85
        self.trust_cutoff = 0.60 if self.mode == "balanced" else 0.72

    def compute_adaptive_threshold(self, scores: List[float]) -> float:
        """Computes dynamic scene-calibrated claim cutoff: Tc = clamp(mu_s - 0.5*sigma_s, 0.20, 0.85)."""
        if not scores:
            return self.min_thresh
            
        mu_s = float(np.mean(scores))
        sigma_s = float(np.std(scores))
        
        raw_tc = mu_s - (self.alpha * sigma_s)
        return float(np.clip(raw_tc, self.min_thresh, self.max_thresh))

    def evaluate_spatial_claims(
        self, 
        detections: List[Dict[str, Any]], 
        kinematic_results: List[Dict[str, Any]], 
        contour_results: List[Dict[str, Any]], 
        temporal_supports: List[float], 
        tfpr: float,
        timestamp_sec: float = 0.0,
        frame_idx: int = 0
    ) -> FrameAuditResult:
        """Combines static detection scores, kinematics, contours, and temporal persistence into FrameAuditResult."""
        if not detections:
            return FrameAuditResult(
                timestamp_sec=round(timestamp_sec, 2),
                frame_index=frame_idx,
                frame_status="VERIFIED",
                global_trust_score=1.0,
                adaptive_threshold=self.min_thresh,
                claims=[],
                metrics={"total_claims": 0, "hallucinations": 0, "verified_claims": 0}
            )
            
        static_scores = [d.get("confidence", 0.0) for d in detections]
        t_c = self.compute_adaptive_threshold(static_scores)
        
        claims: List[SpatialClaim] = []
        hallucination_count = 0
        
        for i, det in enumerate(detections):
            conf = det.get("confidence", 0.0)
            class_name = det.get("class_name", "object")
            bbox = det.get("bbox", [0, 0, 0, 0])
            
            k_res = kinematic_results[i] if i < len(kinematic_results) else {}
            c_res = contour_results[i] if i < len(contour_results) else {}
            t_supp = temporal_supports[i] if i < len(temporal_supports) else 1.0
            
            k_supp = k_res.get("kinematic_support", 1.0)
            comp_score = c_res.get("complexity_score", 1.0)
            
            # Weighted multi-axis static score calculation
            static_score = round(0.50 * conf + 0.30 * k_supp + 0.20 * min(1.0, comp_score / 2.0), 4)
            
            is_static_pass = static_score >= t_c
            is_persistent = t_supp >= 0.50
            
            is_hallucination = False
            flag_reason = "VERIFIED"
            
            if not is_static_pass:
                is_hallucination = True
                flag_reason = "SPATIAL_UNGROUNDED"
                hallucination_count += 1
            elif not is_persistent:
                is_hallucination = True
                flag_reason = "TRANSIENT_GHOSTING"
                hallucination_count += 1
            elif k_res.get("reason") == "KINEMATIC_POSTURE_MISMATCH":
                is_hallucination = True
                flag_reason = "POSTURE_KINEMATIC_MISMATCH"
                hallucination_count += 1
                
            claims.append(SpatialClaim(
                claim_id=f"spatial_claim_{i}",
                class_name=class_name,
                bbox=bbox,
                confidence=conf,
                static_score=static_score,
                kinematic_support=k_supp,
                temporal_support=t_supp,
                is_hallucination=is_hallucination,
                reason=flag_reason
            ))
            
        pass_ratio = (len(claims) - hallucination_count) / float(len(claims))
        mean_static = float(sum(static_scores) / len(static_scores)) if static_scores else 0.0
        
        # Global Trust Score formula
        w1, w2, w3 = 0.35, 0.35, 0.30
        global_trust = round(w1 * mean_static + w2 * pass_ratio + w3 * (1.0 - tfpr), 4)
        frame_status = "VERIFIED" if global_trust >= self.trust_cutoff else "FLAGGED"
        
        return FrameAuditResult(
            timestamp_sec=round(timestamp_sec, 2),
            frame_index=frame_idx,
            frame_status=frame_status,
            global_trust_score=global_trust,
            adaptive_threshold=round(t_c, 4),
            claims=claims,
            metrics={
                "total_claims": len(claims),
                "hallucinations": hallucination_count,
                "verified_claims": len(claims) - hallucination_count,
                "tfpr": tfpr
            }
        )
