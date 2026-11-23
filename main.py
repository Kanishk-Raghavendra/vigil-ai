import argparse
import sys
import os
import json
from src.capture.decoder import StreamingVideoDecoder
from src.pipeline.video_stream import VideoStreamProcessor
from src.pipeline.spatial_pipeline import SpatialPipeline

def main():
    parser = argparse.ArgumentParser(description="VIGIL-Spatial: Real-Time Edge Perceptual Hallucination Verifier CLI")
    subparsers = parser.add_subparsers(dest="command")
    
    verify_parser = subparsers.add_parser("verify", help="Audit video stream or snapshot image")
    verify_parser.add_argument("--video", type=str, default=None, help="Path to video file")
    verify_parser.add_argument("--mode", type=str, default="balanced", choices=["balanced", "safe"], help="Operational safety profile")
    verify_parser.add_argument("--fps", type=int, default=24, help="Target ingestion FPS")
    
    args = parser.parse_args()
    
    if args.command == "verify":
        print(f"[VIGIL-Spatial CLI] Initializing Spatial Verification Pipeline | Profile: {args.mode.upper()} | Target FPS: {args.fps}")
        processor = VideoStreamProcessor(mode=args.mode)
        decoder = StreamingVideoDecoder(video_path=args.video, target_fps=args.fps)
        
        for idx, window in enumerate(decoder.stream_windows(window_size=args.fps)):
            audit_res = processor.process_window(window)
            print(f"[{audit_res.timestamp_sec:.2f}s] Frame {audit_res.frame_index} | Status: {audit_res.frame_status} | Trust Score: {(audit_res.global_trust_score * 100):.1f}% | Adaptive Cutoff: {audit_res.adaptive_threshold:.2f}")
            for claim in audit_res.claims:
                status_symbol = "❌ HALLUCINATION" if claim.is_hallucination else "✅ VERIFIED"
                print(f"   - {claim.class_name} ({claim.confidence:.2f}) -> BBox: {claim.bbox} | Reason: [{claim.reason}] | Status: {status_symbol}")
            if idx >= 4 and args.video is None:
                break
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
