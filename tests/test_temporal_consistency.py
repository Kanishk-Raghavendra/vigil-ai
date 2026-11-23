import unittest
import torch
from src.utils.calibration import compute_adaptive_threshold
from src.temporal.tracker import TemporalConsistencyTracker

class TestTemporalConsistency(unittest.TestCase):
    def test_adaptive_threshold_calculation(self):
        scores = [0.45, 0.38, 0.32, 0.28, 0.50]
        t_balanced = compute_adaptive_threshold(scores, alpha=0.5, min_thresh=0.20, max_thresh=0.40)
        t_safe = compute_adaptive_threshold(scores, alpha=0.2, min_thresh=0.20, max_thresh=0.40)
        
        self.assertTrue(0.20 <= t_balanced <= 0.40)
        self.assertTrue(0.20 <= t_safe <= 0.40)
        self.assertTrue(t_safe >= t_balanced, "Safe profile alpha=0.2 should produce a higher cutoff than alpha=0.5.")

    def test_temporal_consistency_tracker(self):
        tracker = TemporalConsistencyTracker(persistence_threshold=0.50)
        
        claim_emb = torch.randn(2, 512)
        frame_emb = torch.randn(24, 512)
        
        result = tracker.evaluate_persistence(claim_emb, frame_emb, adaptive_threshold=0.25)
        self.assertIn("persistence_scores", result)
        self.assertIn("tfpr", result)
        self.assertEqual(len(result["persistence_scores"]), 2)

if __name__ == "__main__":
    unittest.main()
