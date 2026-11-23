import unittest
import torch
from src.capture.decoder import StreamingVideoDecoder, FramePacket

class TestDecoder(unittest.TestCase):
    def test_synthetic_stream_decoder(self):
        decoder = StreamingVideoDecoder(video_path=None, target_fps=24)
        windows = list(decoder.stream_windows(window_size=24))
        
        self.assertGreaterThan(len(windows), 0, "Decoder must yield sliding window buffers.")
        first_window = windows[0]
        self.assertEqual(len(first_window), 24, "Window size must equal 24 frames.")
        
        for packet in first_window:
            self.assertIsInstance(packet, FramePacket)
            self.assertEqual(packet.tensor.dim(), 3)
            self.assertEqual(packet.tensor.shape[0], 3)
            self.assertGreaterEqual(packet.timestamp_sec, 0.0)

    def assertGreaterThan(self, a, b, msg=None):
        self.assertTrue(a > b, msg or f"{a} is not > {b}")

if __name__ == "__main__":
    unittest.main()
