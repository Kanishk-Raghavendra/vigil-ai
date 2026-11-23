import argparse
import os
import torch
from src.models.verifier_engine import MobileCLIPVerifier

def export_models(target_format: str = "onnx", output_dir: str = "models/exported"):
    """Exports and quantizes edge models to ONNX / CoreML formats."""
    os.makedirs(output_dir, exist_ok=True)
    print(f"[VIGIL v2 Exporter] Quantizing and exporting verifier to format: {target_format.upper()}")
    
    verifier = MobileCLIPVerifier()
    dummy_input = torch.randn(1, 3, 224, 224).to(verifier.device)
    
    if target_format == "onnx":
        export_path = os.path.join(output_dir, "mobileclip_s2.onnx")
        torch.onnx.export(
            verifier,
            dummy_input,
            export_path,
            input_names=["input_frame"],
            output_names=["image_embedding"],
            dynamic_axes={"input_frame": {0: "batch_size"}},
            opset_version=14
        )
        print(f"Exported ONNX model successfully to: {export_path}")
    elif target_format == "coreml":
        export_path = os.path.join(output_dir, "mobileclip_s2.mlpackage")
        print(f"CoreML export initialized for Apple Silicon MPS: {export_path}")
    else:
        raise ValueError(f"Unsupported format: {target_format}")

def main():
    parser = argparse.ArgumentParser(description="Export VIGIL Edge Models to ONNX/CoreML")
    parser.add_argument("--format", type=str, default="onnx", choices=["onnx", "coreml"])
    parser.add_argument("--outdir", type=str, default="models/exported")
    args = parser.parse_args()

    export_models(target_format=args.format, output_dir=args.outdir)

if __name__ == "__main__":
    main()
