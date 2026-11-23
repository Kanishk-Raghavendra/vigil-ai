import numpy as np
from typing import List, Dict, Any, Tuple

class KinematicVerifier:
    """Verifies joint alignment vectors and skeletal postures for threat candidate claims."""
    
    HIGH_RISK_CLASSES = ["gun", "handgun", "rifle", "knife", "weapon", "firearm"]
    
    def compute_joint_aiming_angle(
        self, 
        wrist: Tuple[float, float], 
        elbow: Tuple[float, float], 
        shoulder: Tuple[float, float]
    ) -> Tuple[float, float]:
        """Calculates joint alignment cosine similarity and aiming angle theta in degrees.
        cos_theta = ((w - e) . (e - s)) / (||w - e|| * ||e - s||)
        """
        w, e, s = np.array(wrist), np.array(elbow), np.array(shoulder)
        
        vec1 = w - e
        vec2 = e - s
        
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0, 0.0
            
        cos_theta = np.dot(vec1, vec2) / (norm1 * norm2)
        cos_theta = float(np.clip(cos_theta, -1.0, 1.0))
        
        theta_deg = float(np.degrees(np.arccos(cos_theta)))
        return round(cos_theta, 4), round(theta_deg, 2)

    def verify_kinematics(
        self, 
        claim: Dict[str, Any], 
        poses: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Verifies if pose joint alignment supports the candidate spatial claim."""
        class_name = claim.get("class_name", "").lower()
        bbox = claim.get("bbox", [0, 0, 0, 0])
        
        # Default full kinematic support for non-threat objects
        if class_name not in self.HIGH_RISK_CLASSES:
            return {
                "kinematic_support": 1.0,
                "aiming_angle_deg": 180.0,
                "is_posture_threat": False,
                "reason": "NON_THREAT_CLASS"
            }
            
        if not poses:
            return {
                "kinematic_support": 0.30,
                "aiming_angle_deg": 0.0,
                "is_posture_threat": False,
                "reason": "NO_HUMAN_POSE_DETECTED"
            }
            
        best_support = 0.0
        best_angle = 0.0
        is_threatening_posture = False
        
        for p in poses:
            kpts = p.get("keypoints", [])
            if len(kpts) < 11:
                continue
                
            # Right arm keypoints: Shoulder (6), Elbow (8), Wrist (10)
            # Left arm keypoints: Shoulder (5), Elbow (7), Wrist (9)
            for s_idx, e_idx, w_idx in [(6, 8, 10), (5, 7, 9)]:
                s_pt, e_pt, w_pt = kpts[s_idx][:2], kpts[e_idx][:2], kpts[w_idx][:2]
                s_conf, e_conf, w_conf = kpts[s_idx][2], kpts[e_idx][2], kpts[w_idx][2]
                
                if s_conf > 0.4 and e_conf > 0.4 and w_conf > 0.4:
                    if np.array_equal(w_pt, e_pt) or np.array_equal(e_pt, s_pt):
                        continue
                    cos_theta, angle_deg = self.compute_joint_aiming_angle(w_pt, e_pt, s_pt)
                    
                    arm_elevation_diff = abs(w_pt[1] - s_pt[1])
                    is_arm_raised = arm_elevation_diff <= 35.0
                    
                    # Aiming posture: extended arm (0 to 45 deg) raised near shoulder level
                    if 0.0 <= angle_deg <= 45.0 and is_arm_raised:
                        support = round(0.70 + (0.30 * (45.0 - angle_deg) / 45.0), 4)
                        is_threatening_posture = True
                    else:
                        support = round(0.20 + (0.25 * max(0.0, 180.0 - angle_deg) / 180.0), 4)
                        
                    if support > best_support:
                        best_support = support
                        best_angle = angle_deg
                        
        reason = "VERIFIED_AIMING_POSTURE" if is_threatening_posture else "KINEMATIC_POSTURE_MISMATCH"
        
        return {
            "kinematic_support": best_support,
            "aiming_angle_deg": best_angle,
            "is_posture_threat": is_threatening_posture,
            "reason": reason
        }
