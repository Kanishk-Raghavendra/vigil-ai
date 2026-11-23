import unittest
import numpy as np
import torch

from src.models.geometry import ContourAuditor
from src.verifier.kinematic_verifier import KinematicVerifier
from src.verifier.relational_verifier import RelationalVerifier
from src.verifier.temporal_verifier import TemporalConsistencyChecker
from src.verifier.decision_engine import SpatialDecisionEngine
from src.pipeline.spatial_pipeline import SpatialPipeline

class TestVigilSpatialVerifiers(unittest.TestCase):
    
    def test_kinematic_aiming_angle(self):
        verifier = KinematicVerifier()
        # Extended arm aiming: Shoulder (0, 0), Elbow (50, 0), Wrist (100, 0)
        cos_theta, angle_deg = verifier.compute_joint_aiming_angle((100, 0), (50, 0), (0, 0))
        self.assertAlmostEqual(angle_deg, 0.0, delta=1.0)
        
        claim = {"class_name": "gun", "bbox": [90, -10, 110, 10]}
        pose = {
            "keypoints": [
                [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
                [0, 0, 0], [0, 0, 0.9], [0, 0, 0], [50, 0, 0.9], [0, 0, 0], [100, 0, 0.9]
            ]
        }
        k_res = verifier.verify_kinematics(claim, [pose])
        self.assertTrue(k_res["is_posture_threat"])
        self.assertGreaterEqual(k_res["kinematic_support"], 0.70)

    def test_relational_iou_and_proximity(self):
        verifier = RelationalVerifier()
        box1 = [10.0, 10.0, 50.0, 50.0]
        box2 = [30.0, 30.0, 70.0, 70.0]
        
        iou = verifier.compute_iou(box1, box2)
        self.assertGreater(iou, 0.0)
        
        rel_res = verifier.verify_relational_interaction(box1, box2, wrist_kpts=[(35.0, 35.0)])
        self.assertTrue(rel_res["is_contact_grounded"])

    def test_contour_auditor(self):
        auditor = ContourAuditor()
        synthetic_crop = np.zeros((100, 100, 3), dtype=np.uint8)
        res = auditor.analyze_crop_geometry(synthetic_crop, [10, 10, 90, 90])
        self.assertIn("complexity_score", res)
        self.assertIn("aspect_ratio", res)

    def test_temporal_consistency_checker(self):
        checker = TemporalConsistencyChecker()
        trusted_N = [{"class_name": "person", "bbox": [10, 10, 50, 50], "confidence": 0.85}]
        claims_N1 = [{"class_name": "person", "bbox": [12, 12, 52, 52], "confidence": 0.85}]
        
        tfpr = checker.compute_temporal_fpr(trusted_N, claims_N1)
        self.assertEqual(tfpr, 0.0, "Matching frame N1 should result in 0 Temporal_FPR.")

    def test_decision_engine(self):
        engine = SpatialDecisionEngine(mode="balanced")
        scores = [0.85, 0.72, 0.65, 0.40]
        tc = engine.compute_adaptive_threshold(scores)
        self.assertTrue(0.20 <= tc <= 0.85)

    def test_spatial_pipeline(self):
        pipeline = SpatialPipeline(mode="balanced")
        frame = np.zeros((224, 224, 3), dtype=np.uint8)
        audit_res = pipeline.process_frame(frame)
        self.assertEqual(audit_res.frame_status, "VERIFIED")

if __name__ == "__main__":
    unittest.main()
