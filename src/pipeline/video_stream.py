import torch
import numpy as np
from typing import Dict, Any, List, Generator

from src.capture.decoder import StreamingVideoDecoder, FramePacket
from src.models.detector import SpatialDetector
from src.models.pose import PoseExtractor
from src.models.geometry import ContourAuditor
from src.verifier.kinematic_verifier import KinematicVerifier
from src.verifier.relational_verifier import RelationalVerifier
from src.verifier.temporal_verifier import TemporalConsistencyChecker
from src.verifier.decision_engine import SpatialDecisionEngine
from src.api.schemas import FrameAuditResult

class VideoStreamProcessor:
    """Multi-frame video streaming coordinator auditing 24 FPS windows."""
    
    def __init__(self, mode: str = "balanced"):
        self.detector = SpatialDetector()
        self.pose_extractor = PoseExtractor()
        self.contour_auditor = ContourAuditor()
        self.kinematic_verifier = KinematicVerifier()
        self.relational_verifier = RelationalVerifier()
        self.temporal_checker = TemporalConsistencyChecker()
        self.decision_engine = SpatialDecisionEngine(mode=mode)

    @torch.no_grad()
    def process_window(self, window: List[FramePacket]) -> FrameAuditResult:
        """Audits a 24-frame window, computing kinematics, geometry, and temporal persistence."""
        if not window:
            return FrameAuditResult(
                timestamp_sec=0.0,
                frame_index=0,
                frame_status="VERIFIED",
                global_trust_score=1.0,
                adaptive_threshold=0.20,
                claims=[],
                metrics={"total_claims": 0, "hallucinations": 0, "verified_claims": 0}
            )
            
        keyframe_packet = next((f for f in window if f.is_keyframe), window[0])
        
        # 1. Run detection and pose extraction across all 24 frames in window
        window_detections: List[List[Dict[str, Any]]] = []
        for packet in window:
            frame_img = packet.raw_bgr if packet.raw_bgr is not None else np.zeros((224, 224, 3), dtype=np.uint8)
            dets = self.detector.detect(frame_img)
            window_detections.append(dets)
            
        # Anchor keyframe detections
        kf_idx = window.index(keyframe_packet)
        kf_img = keyframe_packet.raw_bgr if keyframe_packet.raw_bgr is not None else np.zeros((224, 224, 3), dtype=np.uint8)
        kf_detections = window_detections[kf_idx]
        kf_poses = self.pose_extractor.extract_pose(kf_img)
        
        # 2. Kinematics and geometry on keyframe
        kinematic_results = []
        contour_results = []
        for det in kf_detections:
            bbox = det.get("bbox", [0, 0, 0, 0])
            k_res = self.kinematic_verifier.verify_kinematics(det, kf_poses)
            c_res = self.contour_auditor.analyze_crop_geometry(kf_img, bbox)
            kinematic_results.append(k_res)
            contour_results.append(c_res)
            
        # 3. Multi-frame temporal persistence tracking
        temp_res = self.temporal_checker.evaluate_claim_persistence(window_detections, adaptive_threshold=0.25)
        temporal_supports = temp_res.get("temporal_supports", [1.0] * len(kf_detections))
        tfpr = temp_res.get("temporal_fpr", 0.0)
        
        # 4. Final spatial decision engine aggregation
        return self.decision_engine.evaluate_spatial_claims(
            detections=kf_detections,
            kinematic_results=kinematic_results,
            contour_results=contour_results,
            temporal_supports=temporal_supports,
            tfpr=tfpr,
            timestamp_sec=keyframe_packet.timestamp_sec,
            frame_idx=keyframe_packet.frame_idx
        )
