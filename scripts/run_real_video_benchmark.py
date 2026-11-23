import os
import json
import argparse
import time
from typing import Dict, Any, List

from src.capture.decoder import StreamingVideoDecoder
from src.pipeline.video_stream import VideoStreamProcessor
from src.utils.profiler import LatencyProfiler

class RealVideoBenchmarkRunner:
    """Benchmark runner for real-world MP4 CCTV video files."""
    
    def __init__(self, mode: str = "balanced"):
        self.processor = VideoStreamProcessor(mode=mode)
        self.profiler = LatencyProfiler()

    def evaluate_real_video(self, video_path: str, fps: int = 24) -> Dict[str, Any]:
        """Evaluates VIGIL-Spatial real-world precision, trust score, and frame latency on a real MP4 video."""
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Real video file not found at: {video_path}")
            
        print(f"[Real Video Benchmark] Ingesting & Auditing Real Video: {os.path.basename(video_path)}")
        print(f"  Profile: {self.processor.decision_engine.mode.upper()} | Ingestion FPS: {fps}")
        
        decoder = StreamingVideoDecoder(video_path=video_path, target_fps=fps)
        
        total_frames = 0
        total_claims = 0
        total_hallucinations = 0
        total_trust_score = 0.0
        start_time = time.perf_counter()
        
        frame_results = []
        
        for idx, window in enumerate(decoder.stream_windows(window_size=fps)):
            total_frames += len(window)
            audit_res = self.processor.process_window(window)
            
            total_claims += len(audit_res.claims)
            total_hallucinations += audit_res.metrics.get("hallucinations", 0)
            total_trust_score += audit_res.global_trust_score
            
            frame_results.append({
                "timestamp_sec": audit_res.timestamp_sec,
                "frame_index": audit_res.frame_index,
                "frame_status": audit_res.frame_status,
                "global_trust_score": audit_res.global_trust_score,
                "adaptive_threshold": audit_res.adaptive_threshold,
                "total_claims": len(audit_res.claims),
                "hallucinations": audit_res.metrics.get("hallucinations", 0)
            })
            
        elapsed_sec = time.perf_counter() - start_time
        num_windows = len(frame_results)
        
        avg_trust_score = round(total_trust_score / float(max(1, num_windows)), 4)
        avg_latency_ms = round((elapsed_sec * 1000.0) / float(max(1, total_frames)), 2)
        effective_fps = round(total_frames / max(0.001, elapsed_sec), 2)
        
        summary = {
            "video_file": os.path.basename(video_path),
            "mode": self.processor.decision_engine.mode,
            "total_frames_analyzed": total_frames,
            "total_windows_analyzed": num_windows,
            "total_claims_detected": total_claims,
            "total_hallucinations_flagged": total_hallucinations,
            "hallucination_rate": round(total_hallucinations / float(max(1, total_claims)), 4),
            "mean_global_trust_score": avg_trust_score,
            "total_processing_time_sec": round(elapsed_sec, 2),
            "avg_latency_per_frame_ms": avg_latency_ms,
            "effective_fps": effective_fps
        }
        
        return summary

def main():
    parser = argparse.ArgumentParser(description="VIGIL-Spatial Real Video Benchmark Evaluator for Research Publications")
    parser.add_argument("--video", type=str, required=True, help="Path to real MP4 video file")
    parser.add_argument("--mode", type=str, default="balanced", choices=["balanced", "safe"], help="Operational mode")
    parser.add_argument("--fps", type=int, default=24, help="Ingestion FPS")
    parser.add_argument("--output", type=str, default="results/real_video_benchmark_results.json", help="Path to output JSON")
    
    args = parser.parse_args()
    
    runner = RealVideoBenchmarkRunner(mode=args.mode)
    summary = runner.evaluate_real_video(args.video, fps=args.fps)
    
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(summary, f, indent=2)
        
    print("\n================ VIGIL-Spatial Real Video Benchmark Summary ================")
    for k, v in summary.items():
        print(f"  {k:30s}: {v}")
    print(f"Saved real-world publication benchmark results to: {args.output}\n")

if __name__ == "__main__":
    main()
