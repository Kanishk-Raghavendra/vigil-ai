import time
import unittest
from fastapi.testclient import TestClient
from src.api.routes import app

class TestAPILoad(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_api_load_and_sub_15ms_latency_budget(self):
        """Stress-tests the verification pipeline with 1,000 synthetic frame requests, asserting <15ms/frame avg latency."""
        batch_size = 1000
        start_time = time.perf_counter()
        
        for _ in range(batch_size):
            response = self.client.post("/api/v1/verify/frame?mode=balanced")
            self.assertEqual(response.status_code, 200)
            data = response.json()
            self.assertIn("global_trust_score", data)
            self.assertIn("adaptive_threshold", data)
            self.assertIn("frame_status", data)
            
        total_elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        avg_latency_per_frame_ms = total_elapsed_ms / float(batch_size)
        
        print(f"\n[VIGIL-Spatial Load Test] Batch Size: {batch_size} frames | Total Time: {total_elapsed_ms:.2f}ms | Avg Latency: {avg_latency_per_frame_ms:.2f}ms/frame")
        
        self.assertLess(avg_latency_per_frame_ms, 15.0, f"Average frame processing latency ({avg_latency_per_frame_ms:.2f}ms) must be strictly < 15ms.")

if __name__ == "__main__":
    unittest.main()
