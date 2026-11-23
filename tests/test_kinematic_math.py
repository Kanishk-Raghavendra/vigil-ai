import unittest
from src.verifier.kinematic_verifier import KinematicVerifier

class TestKinematicMath(unittest.TestCase):
    def setUp(self):
        self.mock_spatial_claim = {
            "claim_id": "claim_test_0",
            "class_name": "gun",
            "bbox": [90.0, 60.0, 110.0, 80.0],
            "confidence": 0.88
        }
        # Extended horizontal aiming arm
        aiming_kpts = [[50.0, 50.0, 0.90]] * 17
        aiming_kpts[6] = [50.0, 70.0, 0.95]   # Shoulder
        aiming_kpts[8] = [80.0, 70.0, 0.95]   # Elbow
        aiming_kpts[10] = [110.0, 70.0, 0.95] # Wrist
        self.mock_aiming_pose = [{
            "bbox": [30.0, 40.0, 120.0, 180.0],
            "keypoints": aiming_kpts
        }]
        
        # Vertical resting arm pointing straight down
        resting_kpts = [[50.0, 50.0, 0.90]] * 17
        resting_kpts[6] = [50.0, 70.0, 0.95]   # Shoulder
        resting_kpts[8] = [50.0, 110.0, 0.95]  # Elbow
        resting_kpts[10] = [50.0, 150.0, 0.95] # Wrist
        self.mock_resting_pose = [{
            "bbox": [30.0, 40.0, 120.0, 180.0],
            "keypoints": resting_kpts
        }]

    def test_aiming_posture_true_negative(self):
        verifier = KinematicVerifier()
        result = verifier.verify_kinematics(self.mock_spatial_claim, self.mock_aiming_pose)
        
        self.assertTrue(result["is_posture_threat"])
        self.assertGreaterEqual(result["kinematic_support"], 0.70)
        self.assertEqual(result["reason"], "VERIFIED_AIMING_POSTURE")

    def test_resting_posture_true_positive(self):
        verifier = KinematicVerifier()
        result = verifier.verify_kinematics(self.mock_spatial_claim, self.mock_resting_pose)
        
        self.assertFalse(result["is_posture_threat"])
        self.assertLess(result["kinematic_support"], 0.50)
        self.assertIn(result["reason"], ["KINEMATIC_POSTURE_MISMATCH", "KINEMATIC_MISALIGNMENT_NON_THREAT_POSTURE"])

if __name__ == "__main__":
    unittest.main()
