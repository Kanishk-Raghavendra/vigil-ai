import torch
import numpy as np
from typing import Dict, Any, List

from src.models.detector import SpatialDetector
from src.models.pose import PoseExtractor
from src.models.geometry import ContourAuditor
from src.verifier.kinematic_verifier import KinematicVerifier
from src.verifier.relational_verifier import RelationalVerifier
from src.verifier.decision_engine import SpatialDecisionEngine
from src.api.schemas import FrameAuditResult

class SpatialPipeline:
    """Coordinator for single-frame spatial verification."""
    
    def __init__(self, mode: str = "balanced"):
        self.detector = SpatialDetector()
        self.pose_extractor = PoseExtractor()
        self.contour_auditor = ContourAuditor()
        self.kinematic_verifier = KinematicVerifier()
        self.relational_verifier = RelationalVerifier()
        self.decision_engine = SpatialDecisionEngine(mode=mode)

    @torch.no_grad()
    def process_frame(
        self, 
        image: np.ndarray, 
        timestamp_sec: float = 0.0, 
        frame_idx: int = 0
    ) -> FrameAuditResult:
        """Audits spatial hypotheses on a single frame snapshot."""
        detections = self.detector.detect(image)
        poses = self.pose_extractor.extract_pose(image)
        
        kinematic_results = []
        contour_results = []
        
        for det in detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            k_res = self.kinematic_verifier.verify_kinematics(det, poses)
            c_res = self.contour_auditor.analyze_crop_geometry(image, bbox)
            
            kinematic_results.append(k_res)
            contour_results.append(c_res)
            
        temporal_supports = [1.0] * len(detections)
        tfpr = 0.0
        
        return self.decision_engine.evaluate_spatial_claims(
            detections=detections,
            kinematic_results=kinematic_results,
            contour_results=contour_results,
            temporal_supports=temporal_supports,
            tfpr=tfpr,
            timestamp_sec=timestamp_sec,
            frame_idx=frame_idx
        )
