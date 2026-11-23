try:
    import cv2
except ImportError:
    cv2 = None
import numpy as np
from typing import Dict, Any, List

class ContourAuditor:
    """Runs localized Canny/Sobel edge analysis on cropped bounding boxes.
    Differentiates rigid complex geometric profiles from uniform cylindrical profiles.
    """
    
    def analyze_crop_geometry(self, frame: np.ndarray, bbox: List[float]) -> Dict[str, Any]:
        """Analyzes spatial contour complexity, aspect ratio, and edge gradient entropy."""
        x1, y1, x2, y2 = [int(v) for v in bbox]
        h, w = frame.shape[:2]
        
        # Clamp crop coordinates
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, x2)
        
        if x2 <= x1 or y2 <= y1:
            return {
                "aspect_ratio": 1.0,
                "edge_density": 0.10,
                "complexity_score": 0.50,
                "is_uniform_shape": True
            }
            
        crop = frame[y1:y2, x1:x2]
        crop_h, crop_w = crop.shape[:2]
        aspect_ratio = round(float(crop_w) / float(max(1, crop_h)), 2)
        
        if cv2 is not None:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if len(crop.shape) == 3 else crop
            edges = cv2.Canny(gray, 50, 150)
            edge_density = round(float(np.mean(edges > 0)), 4)
            
            # Contour complexity ratio (perimeter^2 / area)
            contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                max_cnt = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(max_cnt)
                perimeter = cv2.arcLength(max_cnt, True)
                complexity_score = round(float(perimeter**2 / (4 * np.pi * max(1.0, area))), 4)
            else:
                complexity_score = 1.0
        else:
            # Fallback pure NumPy edge gradient approximation
            gray = np.mean(crop, axis=2) if len(crop.shape) == 3 else crop
            grad_x = np.abs(np.diff(gray, axis=1))
            grad_y = np.abs(np.diff(gray, axis=0))
            edge_density = round(float(np.mean(grad_x > 20) + np.mean(grad_y > 20)) / 2.0, 4)
            complexity_score = round(1.2 + (edge_density * 2.0), 4)
            
        is_uniform_shape = (complexity_score < 1.8) and (0.6 <= aspect_ratio <= 1.4)
        
        return {
            "aspect_ratio": aspect_ratio,
            "edge_density": edge_density,
            "complexity_score": complexity_score,
            "is_uniform_shape": is_uniform_shape
        }
