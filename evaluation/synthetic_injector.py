import random
import copy
from typing import List, Dict, Any

class PerturbationEngine:
    """Engine to inject spatial, temporal, and coordinate perturbations into mock detections."""
    
    def __init__(self, seed: int = 42):
        random.seed(seed)

    def apply_spatial_drift(self, claim: Dict[str, Any], offset_x: float = 120.0, offset_y: float = 80.0) -> Dict[str, Any]:
        """Shifts bounding box coordinates to simulate model hallucination into background."""
        drifted_claim = copy.deepcopy(claim)
        bbox = list(drifted_claim.get("bbox", [0.0, 0.0, 0.0, 0.0]))
        
        bbox[0] += offset_x
        bbox[1] += offset_y
        bbox[2] += offset_x
        bbox[3] += offset_y
        
        drifted_claim["bbox"] = [round(v, 2) for v in bbox]
        return drifted_claim

    def apply_teleportation(
        self, 
        frame_sequence: List[List[Dict[str, Any]]], 
        object_idx: int = 0, 
        target_frame: int = 3, 
        teleport_jump_px: float = 800.0
    ) -> List[List[Dict[str, Any]]]:
        """Alters coordinates of a tracked object in frame N+1 to an impossible distance (>800px)."""
        modified_sequence = copy.deepcopy(frame_sequence)
        if target_frame < len(modified_sequence):
            frame_claims = modified_sequence[target_frame]
            if object_idx < len(frame_claims):
                target_claim = frame_claims[object_idx]
                bbox = list(target_claim.get("bbox", [0.0, 0.0, 0.0, 0.0]))
                bbox[0] += teleport_jump_px
                bbox[1] += teleport_jump_px
                bbox[2] += teleport_jump_px
                bbox[3] += teleport_jump_px
                target_claim["bbox"] = [round(v, 2) for v in bbox]
        return modified_sequence

    def apply_flicker(
        self, 
        frame_sequence: List[List[Dict[str, Any]]], 
        object_idx: int = 0, 
        drop_rate: float = 0.40
    ) -> List[List[Dict[str, Any]]]:
        """Randomly removes detection from intermediate frames to test Kalman trajectory resilience."""
        modified_sequence = copy.deepcopy(frame_sequence)
        for frame_idx in range(1, len(modified_sequence) - 1):
            if random.random() < drop_rate:
                if object_idx < len(modified_sequence[frame_idx]):
                    modified_sequence[frame_idx].pop(object_idx)
        return modified_sequence
