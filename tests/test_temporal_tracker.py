import unittest
from src.verifier.temporal_verifier import TemporalConsistencyChecker
from evaluation.synthetic_injector import PerturbationEngine

class TestTemporalTracker(unittest.TestCase):
    def setUp(self):
        self.sequence = []
        for k in range(5):
            offset = k * 5.0
            self.sequence.append([
                {
                    "claim_id": f"claim_seq_{k}",
                    "class_name": "person",
                    "bbox": [10.0 + offset, 10.0 + offset, 50.0 + offset, 50.0 + offset],
                    "confidence": 0.85
                }
            ])

    def test_temporal_velocity_violation_and_fpr(self):
        checker = TemporalConsistencyChecker(max_velocity_px_per_frame=60.0)
        injector = PerturbationEngine()
        
        # Inject an 800px teleportation jump into frame 3 (0-indexed frame 3 = 4th frame)
        teleported_sequence = injector.apply_teleportation(
            frame_sequence=self.sequence,
            object_idx=0,
            target_frame=3,
            teleport_jump_px=800.0
        )
        
        result = checker.evaluate_claim_persistence(teleported_sequence, adaptive_threshold=0.25)
        
        self.assertIn("velocity_violations", result)
        self.assertTrue(result["velocity_violations"][0], "Frame 4 800px teleportation jump must trigger a velocity violation.")
        
        # Check Temporal_FPR between frame 2 and frame 3
        trusted_frame_2 = [c for c in teleported_sequence[2] if c.get("confidence", 0.0) >= 0.25]
        claims_frame_3 = teleported_sequence[3]
        
        tfpr = checker.compute_temporal_fpr(trusted_frame_2, claims_frame_3)
        self.assertGreater(tfpr, 0.0, "Disappearing/teleporting object must increment Temporal_FPR.")

if __name__ == "__main__":
    unittest.main()
