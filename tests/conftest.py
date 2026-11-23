import pytest
from typing import List, Dict, Any

@pytest.fixture
def mock_spatial_claim() -> Dict[str, Any]:
    return {
        "claim_id": "claim_test_0",
        "class_name": "gun",
        "bbox": [90.0, 60.0, 110.0, 80.0],
        "confidence": 0.88
    }

@pytest.fixture
def mock_aiming_pose() -> List[Dict[str, Any]]:
    # Extended horizontal aiming arm
    kpts = [[50.0, 50.0, 0.90]] * 17
    kpts[6] = [50.0, 70.0, 0.95]   # Shoulder
    kpts[8] = [80.0, 70.0, 0.95]   # Elbow
    kpts[10] = [110.0, 70.0, 0.95] # Wrist
    return [{
        "bbox": [30.0, 40.0, 120.0, 180.0],
        "keypoints": kpts
    }]

@pytest.fixture
def mock_resting_pose() -> List[Dict[str, Any]]:
    # Vertical resting arm pointing straight down
    kpts = [[50.0, 50.0, 0.90]] * 17
    kpts[6] = [50.0, 70.0, 0.95]   # Shoulder
    kpts[8] = [50.0, 110.0, 0.95]  # Elbow
    kpts[10] = [50.0, 150.0, 0.95] # Wrist
    return [{
        "bbox": [30.0, 40.0, 120.0, 180.0],
        "keypoints": kpts
    }]

@pytest.fixture
def mock_5_frame_linear_sequence() -> List[List[Dict[str, Any]]]:
    # 5 frames with linear 5px movement per frame
    sequence = []
    for k in range(5):
        offset = k * 5.0
        sequence.append([
            {
                "claim_id": f"claim_seq_{k}",
                "class_name": "person",
                "bbox": [10.0 + offset, 10.0 + offset, 50.0 + offset, 50.0 + offset],
                "confidence": 0.85
            }
        ])
    return sequence
