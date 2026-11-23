import unittest
from src.verifier.relational_verifier import RelationalVerifier

class TestRelationalIoU(unittest.TestCase):
    def test_relational_disjoint_boxes_impossible_interaction(self):
        verifier = RelationalVerifier()
        person_box = [10.0, 10.0, 50.0, 50.0]
        bag_box = [500.0, 500.0, 540.0, 540.0]
        
        iou = verifier.compute_iou(person_box, bag_box)
        self.assertEqual(iou, 0.0)
        
        rel_result = verifier.verify_relational_interaction(
            subject_box=person_box,
            object_box=bag_box,
            wrist_kpts=[(30.0, 30.0)],
            max_dist_pixels=60.0
        )
        
        self.assertFalse(rel_result["is_contact_grounded"])
        self.assertEqual(rel_result["iou_rel"], 0.0)
        self.assertGreater(rel_result["wrist_distance_pixels"], 400.0)
        self.assertLess(rel_result["relational_support"], 0.20)

if __name__ == "__main__":
    unittest.main()
