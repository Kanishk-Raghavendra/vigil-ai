import numpy as np
from typing import List, Dict, Any, Tuple, Optional

class RelationalVerifier:
    """Evaluates spatial 2D IoU intersection and wrist-to-centroid Euclidean distance for interactions."""
    
    @staticmethod
    def compute_iou(box1: List[float], box2: List[float]) -> float:
        """Calculates 2D Intersection over Union (IoU) between two bounding boxes."""
        x1_max = max(box1[0], box2[0])
        y1_max = max(box1[1], box2[1])
        x2_min = min(box1[2], box2[2])
        y2_min = min(box1[3], box2[3])
        
        inter_w = max(0.0, x2_min - x1_max)
        inter_h = max(0.0, y2_min - y1_max)
        inter_area = inter_w * inter_h
        
        area1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
        area2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
        
        union_area = area1 + area2 - inter_area
        if union_area <= 0:
            return 0.0
            
        return round(float(inter_area / union_area), 4)

    def verify_relational_interaction(
        self, 
        subject_box: List[float], 
        object_box: List[float], 
        wrist_kpts: Optional[List[Tuple[float, float]]] = None,
        max_dist_pixels: float = 60.0
    ) -> Dict[str, Any]:
        """Evaluates interaction contact between subject (person) and target object."""
        iou_score = self.compute_iou(subject_box, object_box)
        
        # Object centroid
        obj_cx = (object_box[0] + object_box[2]) / 2.0
        obj_cy = (object_box[1] + object_box[3]) / 2.0
        obj_centroid = np.array([obj_cx, obj_cy])
        
        min_dist = float("inf")
        if wrist_kpts:
            for w_pt in wrist_kpts:
                dist = float(np.linalg.norm(np.array(w_pt) - obj_centroid))
                if dist < min_dist:
                    min_dist = dist
                    
        if min_dist == float("inf"):
            # Fallback to subject box centroid distance
            subj_cx = (subject_box[0] + subject_box[2]) / 2.0
            subj_cy = (subject_box[1] + subject_box[3]) / 2.0
            min_dist = float(np.linalg.norm(np.array([subj_cx, subj_cy]) - obj_centroid))
            
        # Physical proximity score
        proximity_score = round(float(np.clip(1.0 - (min_dist / max_dist_pixels), 0.0, 1.0)), 4)
        relational_support = round(0.5 * iou_score + 0.5 * proximity_score, 4)
        
        is_contact_grounded = (iou_score > 0.05) or (min_dist <= max_dist_pixels)
        
        return {
            "iou_rel": iou_score,
            "wrist_distance_pixels": round(min_dist, 2),
            "proximity_score": proximity_score,
            "relational_support": relational_support,
            "is_contact_grounded": is_contact_grounded
        }
