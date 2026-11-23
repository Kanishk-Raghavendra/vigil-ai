try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from typing import List, Dict, Any
from src.api.schemas import SpatialClaim, FrameAuditResult

class SpatialVisualizer:
    """Renders spatial bounding boxes, skeletal keypoints, and audit badges on frame matrices."""
    
    @staticmethod
    def render_audit_overlay(frame: np.ndarray, audit_result: FrameAuditResult) -> np.ndarray:
        output_frame = frame.copy()
        if cv2 is None:
            return output_frame
            
        h, w, _ = output_frame.shape
        
        # Header banner
        header_color = (50, 200, 50) if audit_result.frame_status == "VERIFIED" else (50, 50, 220)
        cv2.rectangle(output_frame, (0, 0), (w, 40), (15, 23, 42), -1)
        
        title_str = f"VIGIL-Spatial | Status: {audit_result.frame_status} | Trust: {(audit_result.global_trust_score * 100):.1f}% | Tc: {audit_result.adaptive_threshold:.2f}"
        cv2.putText(output_frame, title_str, (15, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, header_color, 2)
        
        # Render bounding boxes and claims
        for claim in audit_result.claims:
            x1, y1, x2, y2 = [int(v) for v in claim.bbox]
            box_color = (50, 50, 240) if claim.is_hallucination else (50, 200, 50)
            
            # Bounding box
            cv2.rectangle(output_frame, (x1, y1), (x2, y2), box_color, 2)
            
            # Label badge
            status_text = f"{claim.class_name} ({claim.confidence:.2f}) [{claim.reason}]"
            cv2.rectangle(output_frame, (x1, max(0, y1 - 20)), (x1 + len(status_text) * 8, y1), (20, 20, 20), -1)
            cv2.putText(output_frame, status_text, (x1 + 4, max(12, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, box_color, 1)
            
        return output_frame
