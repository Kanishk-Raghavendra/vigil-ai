import random
import numpy as np
from typing import List, Dict, Any

class AdversarialPerturbator:
    """Injects synthetic adversarial perturbations (bounding box jitter, single-frame flicker, label swaps)."""
    
    def __init__(self, jitter_std_pixels: float = 15.0, dropout_prob: float = 0.20, swap_prob: float = 0.15):
        self.jitter_std = jitter_std_pixels
        self.dropout_prob = dropout_prob
        self.swap_prob = swap_prob
        self.synthetic_classes = ["gun", "knife", "backpack", "bottle", "umbrella", "person"]

    def inject_perturbations(self, detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Injects spatial jitter, label swaps, and temporal dropouts into clean detections."""
        perturbed = []
        for det in detections:
            # Random dropout (single-frame flicker artifact)
            if random.random() < self.dropout_prob:
                continue
                
            box = list(det.get("bbox", [0, 0, 0, 0]))
            cls_name = det.get("class_name", "object")
            conf = det.get("confidence", 0.80)
            
            # Spatial bounding box jitter
            box[0] += random.gauss(0, self.jitter_std)
            box[1] += random.gauss(0, self.jitter_std)
            box[2] += random.gauss(0, self.jitter_std)
            box[3] += random.gauss(0, self.jitter_std)
            
            # Label swap (morphological hallucination)
            if random.random() < self.swap_prob:
                cls_name = random.choice(["gun", "knife", "firearm"])
                conf = round(random.uniform(0.60, 0.90), 4)
                
            perturbed.append({
                "bbox": [round(v, 2) for v in box],
                "confidence": conf,
                "class_name": cls_name,
                "class_id": det.get("class_id", 0)
            })
            
        return perturbed
