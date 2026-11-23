try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
import torch
from dataclasses import dataclass
from typing import Generator, List, Optional, Tuple

@dataclass
class FramePacket:
    frame_idx: int
    timestamp_sec: float
    tensor: torch.Tensor
    is_keyframe: bool
    motion_energy: float
    raw_bgr: Optional[np.ndarray] = None

class StreamingVideoDecoder:
    """Hardware-accelerated 24 fps video stream ingestor with motion-gated sampling."""
    
    def __init__(
        self, 
        video_path: Optional[str] = None, 
        target_fps: int = 24, 
        keyframe_interval_sec: float = 1.0, 
        device: str = "auto"
    ):
        self.video_path = video_path
        self.target_fps = target_fps
        self.keyframe_interval = int(target_fps * keyframe_interval_sec)
        
        # Hardware acceleration detection (VideoToolbox on Apple Silicon / CUDA / CPU)
        if device == "auto":
            if torch.backends.mps.is_available():
                self.device = torch.device("mps")
            elif torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                self.device = torch.device("cpu")
        else:
            self.device = torch.device(device)
            
        self.cap = None
        if video_path is not None:
            if cv2 is None:
                print(f"[StreamingVideoDecoder] Warning: OpenCV (cv2) is not installed. Falling back to synthetic stream.")
            else:
                self.cap = cv2.VideoCapture(video_path)
                if not self.cap.isOpened():
                    print(f"[StreamingVideoDecoder] Warning: Unable to open video source: {video_path}. Falling back to synthetic stream.")
                    self.cap = None
                
    def generate_synthetic_stream(
        self, 
        num_frames: int = 48, 
        window_size: int = 24
    ) -> Generator[List[FramePacket], None, None]:
        """Generates synthetic frame packets for testing and headless execution."""
        window_buffer: List[FramePacket] = []
        prev_gray = None
        
        for frame_idx in range(num_frames):
            timestamp = frame_idx / float(self.target_fps)
            # Create a 224x224 RGB synthetic frame with a moving box
            frame = np.zeros((224, 224, 3), dtype=np.uint8)
            x_pos = int((frame_idx * 5) % 180)
            if cv2 is not None:
                cv2.rectangle(frame, (x_pos, 50), (x_pos + 40, 90), (0, 255, 0), -1)
                cv2.putText(frame, "Person", (x_pos, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            else:
                frame[50:90, x_pos:x_pos+40, 1] = 255
            
            gray = np.mean(frame, axis=2).astype(np.uint8) if cv2 is None else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            motion_energy = 0.0
            if prev_gray is not None:
                diff = np.abs(gray.astype(np.float32) - prev_gray.astype(np.float32))
                motion_energy = float(np.mean(diff))
            prev_gray = gray
            
            is_keyframe = (frame_idx % self.keyframe_interval == 0) or (motion_energy > 35.0)
            
            rgb_frame = frame if cv2 is None else cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(rgb_frame).permute(2, 0, 1).float() / 255.0
            frame_tensor = frame_tensor.to(self.device)
            
            packet = FramePacket(
                frame_idx=frame_idx,
                timestamp_sec=timestamp,
                tensor=frame_tensor,
                is_keyframe=is_keyframe,
                motion_energy=motion_energy,
                raw_bgr=frame
            )
            window_buffer.append(packet)
            
            if len(window_buffer) == window_size:
                yield window_buffer
                window_buffer = []
                
        if window_buffer:
            yield window_buffer

    def stream_windows(self, window_size: int = 24) -> Generator[List[FramePacket], None, None]:
        """Yields sliding windows of 24 frames for temporal consistency analysis."""
        if self.cap is None or not self.cap.isOpened():
            yield from self.generate_synthetic_stream(num_frames=48, window_size=window_size)
            return
            
        prev_gray = None
        window_buffer: List[FramePacket] = []
        frame_idx = 0
        
        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break
                
            timestamp = frame_idx / float(self.target_fps)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            motion_energy = 0.0
            if prev_gray is not None:
                diff = cv2.absdiff(gray, prev_gray)
                motion_energy = float(np.mean(diff))
            prev_gray = gray
            
            is_keyframe = (frame_idx % self.keyframe_interval == 0) or (motion_energy > 35.0)
            
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_tensor = torch.from_numpy(rgb_frame).permute(2, 0, 1).float() / 255.0
            frame_tensor = frame_tensor.to(self.device)
            
            packet = FramePacket(
                frame_idx=frame_idx,
                timestamp_sec=timestamp,
                tensor=frame_tensor,
                is_keyframe=is_keyframe,
                motion_energy=motion_energy,
                raw_bgr=frame
            )
            window_buffer.append(packet)
            
            if len(window_buffer) == window_size:
                yield window_buffer
                window_buffer = []
                
            frame_idx += 1
            
        if window_buffer:
            yield window_buffer
        self.cap.release()
