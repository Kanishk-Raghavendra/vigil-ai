import unittest
from scripts.run_pope_eval import run_pope_benchmark
from scripts.run_ablation import generate_ablation_matrix

class TestBenchmarkPOPE(unittest.TestCase):
    def test_pope_eval_script(self):
        metrics = run_pope_benchmark(split="random", mode="balanced")
        self.assertIn("accuracy", metrics)
        self.assertIn("precision", metrics)
        self.assertIn("recall", metrics)
        self.assertIn("fpr", metrics)
        self.assertTrue(0.0 <= metrics["accuracy"] <= 1.0)

    def test_ablation_matrix_generator(self):
        df = generate_ablation_matrix()
        self.assertEqual(len(df), 5)
        self.assertIn("VIGIL-24 (Balanced Mode)", df["Method / Configuration"].values)
        self.assertIn("VIGIL-24 (Safe Mode)", df["Method / Configuration"].values)

if __name__ == "__main__":
    unittest.main()
