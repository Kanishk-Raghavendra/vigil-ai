import copy
from typing import Dict, Any, List, Tuple

class DOBenchSimulator:
    """Simulates morphological counterfactuals (threat object label paired with resting arm posture)."""
    
    def generate_counterfactual_pair(
        self, 
        threat_class: str = "gun", 
        posture_type: str = "resting"
    ) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
        """Generates a spatial claim dictionary paired with a 17-point pose dictionary."""
        claim = {
            "claim_id": "counterfactual_claim_0",
            "class_name": threat_class,
            "bbox": [90.0, 140.0, 110.0, 160.0],
            "confidence": 0.85
        }
        
        # 17 COCO Keypoints
        # 5: LShoulder, 6: RShoulder, 7: LElbow, 8: RElbow, 9: LWrist, 10: RWrist
        kpts = [[50.0, 50.0, 0.90]] * 17
        
        if posture_type == "aiming":
            # Extended horizontal arm aiming (0 deg alignment angle)
            kpts[6] = [50.0, 70.0, 0.95]   # Shoulder
            kpts[8] = [80.0, 70.0, 0.95]   # Elbow
            kpts[10] = [110.0, 70.0, 0.95] # Wrist
        else: # "resting"
            # Vertical resting arm pointing down toward hip (90 to 180 deg deviation)
            kpts[6] = [50.0, 70.0, 0.95]   # Shoulder
            kpts[8] = [50.0, 110.0, 0.95]  # Elbow
            kpts[10] = [50.0, 150.0, 0.95] # Wrist
            
        pose = {
            "bbox": [30.0, 40.0, 110.0, 180.0],
            "keypoints": kpts
        }
        
        return claim, [pose]
