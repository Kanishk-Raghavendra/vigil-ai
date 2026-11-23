import torch
from typing import Dict, Any
from src.models.captioner_engine import MobileVLMCaptioner
from src.models.verifier_engine import MobileCLIPVerifier
from src.extractor.rule_parser import ClaimExtractor
from src.utils.calibration import compute_adaptive_threshold

class VigilFrameVerifier:
    """Static single-frame verification pipeline."""
    
    def __init__(self, mode: str = "balanced"):
        self.mode = mode
        self.alpha = 0.5 if mode == "balanced" else 0.2
        self.captioner = MobileVLMCaptioner()
        self.verifier = MobileCLIPVerifier()
        self.extractor = ClaimExtractor()

    @torch.no_grad()
    def verify_frame(self, frame_tensor: torch.Tensor) -> Dict[str, Any]:
        caption = self.captioner.generate(frame_tensor)
        claims = self.extractor.extract_claims(caption)
        
        if not claims:
            return {"status": "SKIPPED", "caption": caption, "claims": []}
            
        img_emb = self.verifier.encode_images(frame_tensor)
        claim_texts = [c.text for c in claims]
        text_emb = self.verifier.encode_texts(claim_texts)
        
        scores = torch.matmul(text_emb, img_emb.T).squeeze(-1).cpu().tolist()
        if isinstance(scores, float):
            scores = [scores]
            
        t_c = compute_adaptive_threshold(scores, alpha=self.alpha)
        
        verified_claims = []
        pass_count = 0
        for i, claim in enumerate(claims):
            score = scores[i]
            passed = score >= t_c
            if passed:
                pass_count += 1
            verified_claims.append({
                "claim_id": claim.claim_id,
                "text": claim.text,
                "type": claim.claim_type,
                "score": round(score, 4),
                "is_hallucination": not passed
            })
            
        trust_score = round(pass_count / len(claims), 4) if claims else 1.0
        return {
            "caption": caption,
            "adaptive_threshold": round(t_c, 4),
            "trust_score": trust_score,
            "claims": verified_claims
        }
