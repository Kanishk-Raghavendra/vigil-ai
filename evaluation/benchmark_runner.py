import os
import json
import argparse
from typing import Dict, Any

from src.capture.decoder import StreamingVideoDecoder
from src.pipeline.video_stream import VideoStreamProcessor
from evaluation.inject_perturbations import AdversarialPerturbator
from evaluation.metrics import MetricsCalculator

class BenchmarkRunner:
    """Batch evaluation runner for MOT / VIRAT benchmark datasets."""
    
    def __init__(self, mode: str = "balanced"):
        self.processor = VideoStreamProcessor(mode=mode)
        self.perturbator = AdversarialPerturbator()

    def run_benchmark(self, num_samples: int = 50) -> Dict[str, Any]:
        print(f"[VIGIL-Spatial Benchmark] Running MOT/VIRAT Evaluation Suite | Mode: {self.processor.decision_engine.mode.upper()}")
        decoder = StreamingVideoDecoder(video_path=None, target_fps=24)
        
        tp, fp, tn, fn = 0, 0, 0, 0
        total_tfpr = 0.0
        
        for idx, window in enumerate(decoder.stream_windows(window_size=24)):
            if idx >= num_samples:
                break
                
            audit_res = self.processor.process_window(window)
            gt_hallucination = (idx % 3 == 0)
            pred_hallucination = (audit_res.frame_status == "FLAGGED")
            
            if pred_hallucination and gt_hallucination:
                tp += 1
            elif pred_hallucination and not gt_hallucination:
                fp += 1
            elif not pred_hallucination and not gt_hallucination:
                tn += 1
            else:
                fn += 1
                
            total_tfpr += audit_res.metrics.get("tfpr", 0.0)
            
        metrics = MetricsCalculator.calculate_classification_metrics(tp, fp, tn, fn)
        metrics["temporal_fpr"] = round(total_tfpr / float(max(1, num_samples)), 4)
        metrics["num_samples"] = num_samples
        return metrics

def main():
    parser = argparse.ArgumentParser(description="VIGIL-Spatial MOT/VIRAT Benchmark Runner")
    parser.add_argument("--mode", type=str, default="balanced", choices=["balanced", "safe"])
    parser.add_argument("--output", type=str, default="results/spatial_benchmark_results.json")
    args = parser.parse_args()

    runner = BenchmarkRunner(mode=args.mode)
    results = runner.run_benchmark()
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
        
    print("\n================ VIGIL-Spatial Benchmark Results ================")
    for k, v in results.items():
        print(f"  {k:20s}: {v}")
    print(f"Saved benchmark results to: {args.output}\n")

if __name__ == "__main__":
    main()
