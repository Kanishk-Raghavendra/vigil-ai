import numpy as np
from typing import List, Dict, Any
from .relational_verifier import RelationalVerifier

class TemporalConsistencyChecker:
    """Tracks bounding boxes across consecutive frames N and N+1 using IoU and velocity guard."""
    
    def __init__(self, persistence_threshold: float = 0.65, max_velocity_px_per_frame: float = 60.0):
        self.persistence_threshold = persistence_threshold
        self.max_velocity = max_velocity_px_per_frame
        self.track_history: Dict[str, List[Dict[str, Any]]] = {}

    def compute_temporal_fpr(
        self, 
        trusted_claims_frame_N: List[Dict[str, Any]], 
        claims_frame_N_plus_1: List[Dict[str, Any]],
        iou_thresh: float = 0.30
    ) -> float:
        """Calculates Temporal_FPR:
        Temporal_FPR = (# trusted claims in N failing in N+1) / (# trusted claims in N)
        """
        if not trusted_claims_frame_N:
            return 0.0
            
        transient_failures = 0
        for claim_N in trusted_claims_frame_N:
            box_N = claim_N.get("bbox", [0, 0, 0, 0])
            cls_N = claim_N.get("class_name", "")
            
            # Find matching detection in N+1
            matched = False
            for claim_N1 in claims_frame_N_plus_1:
                if claim_N1.get("class_name", "") == cls_N:
                    box_N1 = claim_N1.get("bbox", [0, 0, 0, 0])
                    iou = RelationalVerifier.compute_iou(box_N, box_N1)
                    if iou >= iou_thresh:
                        matched = True
                        break
            if not matched:
                transient_failures += 1
                
        return round(float(transient_failures / len(trusted_claims_frame_N)), 4)

    def evaluate_claim_persistence(
        self, 
        claims_window: List[List[Dict[str, Any]]], 
        adaptive_threshold: float
    ) -> Dict[str, Any]:
        """Evaluates multi-frame trajectory persistence and velocity violations over a 24-frame sliding window."""
        if not claims_window or not claims_window[0]:
            return {"temporal_support": [], "temporal_fpr": 0.0, "velocity_violations": []}
            
        anchor_claims = claims_window[0]
        K = len(claims_window)
        
        temporal_supports = []
        velocity_violations = []
        
        for a_idx, a_claim in enumerate(anchor_claims):
            a_box = a_claim.get("bbox", [0, 0, 0, 0])
            a_cls = a_claim.get("class_name", "")
            
            matched_frames = 0
            prev_center = np.array([(a_box[0] + a_box[2]) / 2.0, (a_box[1] + a_box[3]) / 2.0])
            has_velocity_violation = False
            
            for k in range(K):
                frame_claims = claims_window[k]
                min_dist = float("inf")
                matched_box = None
                
                for f_claim in frame_claims:
                    if f_claim.get("class_name", "") == a_cls:
                        f_box = f_claim.get("bbox", [0, 0, 0, 0])
                        f_center = np.array([(f_box[0] + f_box[2]) / 2.0, (f_box[1] + f_box[3]) / 2.0])
                        dist = float(np.linalg.norm(f_center - prev_center))
                        if dist < min_dist:
                            min_dist = dist
                            matched_box = f_box
                            
                if matched_box is not None:
                    if min_dist <= self.max_velocity:
                        matched_frames += 1
                        curr_center = np.array([(matched_box[0] + matched_box[2]) / 2.0, (matched_box[1] + matched_box[3]) / 2.0])
                        prev_center = curr_center
                    else:
                        has_velocity_violation = True
                    prev_center = curr_center
                    
            support_ratio = round(float(matched_frames / K), 4)
            temporal_supports.append(support_ratio)
            velocity_violations.append(has_velocity_violation)
            
        # Calculate Temporal_FPR between frame 0 and frame 1
        trusted_N = [c for c in claims_window[0] if c.get("confidence", 0.0) >= adaptive_threshold]
        claims_N1 = claims_window[1] if len(claims_window) > 1 else []
        tfpr = self.compute_temporal_fpr(trusted_N, claims_N1)
        
        return {
            "temporal_supports": temporal_supports,
            "temporal_fpr": tfpr,
            "velocity_violations": velocity_violations
        }
