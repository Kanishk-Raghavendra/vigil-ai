import unittest
from src.extractor.rule_parser import ClaimExtractor, AtomicClaim
from src.extractor.dependency_graph import DependencyGraphBuilder

class TestClaimExtractor(unittest.TestCase):
    def test_atomic_claim_extraction(self):
        extractor = ClaimExtractor()
        caption = "A person carrying a red bag is walking towards an entrance."
        
        claims = extractor.extract_claims(caption)
        self.assertTrue(len(claims) >= 2, "Extractor should identify multiple claims.")
        
        claim_types = [c.claim_type for c in claims]
        self.assertTrue("relation" in claim_types or "object" in claim_types)
        
        builder = DependencyGraphBuilder()
        graph = builder.build_graph(claims)
        self.assertIn("nodes", graph)
        self.assertIn("edges", graph)

if __name__ == "__main__":
    unittest.main()
