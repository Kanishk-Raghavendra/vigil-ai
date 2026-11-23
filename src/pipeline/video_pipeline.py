import torch
import torch.nn.functional as F
from typing import Dict, Any, List, Optional
from src.capture.decoder import FramePacket
from src.extractor.rule_parser import ClaimExtractor, AtomicClaim
from src.models.captioner_engine import MobileVLMCaptioner
from src.models.verifier_engine import MobileCLIPVerifier
from src.temporal.tracker import TemporalConsistencyTracker
from src.utils.calibration import compute_adaptive_threshold

class VigilVideoVerifier:
    """Core VIGIL v2 verification orchestrator running edge models across 24 fps sliding windows."""
    
    def __init__(
        self, 
        captioner_model: Optional[MobileVLMCaptioner] = None, 
        verifier_model: Optional[MobileCLIPVerifier] = None, 
        mode: str = "balanced"
    ):
        self.captioner = captioner_model or MobileVLMCaptioner()
        self.verifier = verifier_model or MobileCLIPVerifier()
        self.extractor = ClaimExtractor()
        self.tracker = TemporalConsistencyTracker(persistence_threshold=0.50 if mode == "balanced" else 0.75)
        self.mode = mode
        self.alpha = 0.5 if mode == "balanced" else 0.2
        self.trust_cutoff = 0.60 if mode == "balanced" else 0.72
        
    @torch.no_grad()
    def verify_window(self, window: List[FramePacket], caption: Optional[str] = None) -> Dict[str, Any]:
        """Processes a 24-frame window, evaluating external or generated caption claims against 24 fps frames."""
        if not window:
            return {"status": "EMPTY", "timestamp_sec": 0.0, "global_trust_score": 0.0}
            
        keyframe_packet = next((f for f in window if f.is_keyframe), window[0])
        
        # 1. Use external generator caption if provided, or generate fallback caption
        if not caption:
            caption = self.captioner.generate(keyframe_packet.tensor)
        claims = self.extractor.extract_claims(caption)
        
        if not claims:
            return {
                "status": "SKIPPED", 
                "reason": "No extractable claims", 
                "timestamp_sec": keyframe_packet.timestamp_sec,
                "global_trust_score": 1.0,
                "claims": []
            }
            
        # 2. Extract visual embeddings across all 24 frames in window
        window_tensors = torch.stack([f.tensor for f in window])
        image_embeddings = self.verifier.encode_images(window_tensors)  # Shape: [24, D]
        
        # 3. Score claims on keyframe anchor
        claim_texts = [c.text for c in claims]
        text_embeddings = self.verifier.encode_texts(claim_texts)  # Shape: [N_claims, D]
        
        kf_idx = window.index(keyframe_packet)
        kf_scores_tensor = torch.matmul(text_embeddings, image_embeddings[kf_idx]).cpu()
        kf_scores = kf_scores_tensor.tolist()
        if isinstance(kf_scores, float):
            kf_scores = [kf_scores]
            
        # Compute adaptive threshold
        t_c = compute_adaptive_threshold(kf_scores, alpha=self.alpha, min_thresh=0.20, max_thresh=0.40)
        
        # 4. Multi-frame Temporal Persistence Tracking across all 24 frames
        eval_result = self.tracker.evaluate_persistence(text_embeddings, image_embeddings, adaptive_threshold=t_c)
        persistence_scores = eval_result["persistence_scores"]
        tfpr = eval_result["tfpr"]
        
        verified_claims = []
        unsupported_count = 0
        transient_hallucinations = 0
        
        for i, claim in enumerate(claims):
            score = kf_scores[i]
            passed_static = score >= t_c
            support_ratio = persistence_scores[i] if i < len(persistence_scores) else 1.0
            is_persistent = support_ratio >= self.tracker.persistence_threshold
            
            is_hallucination = False
            flag_reason = "GROUNDED"
            
            if not passed_static:
                is_hallucination = True
                flag_reason = "VISUAL_UNGROUNDED"
                unsupported_count += 1
            elif not is_persistent:
                is_hallucination = True
                flag_reason = "TRANSIENT_HALLUCINATION"
                transient_hallucinations += 1
                
            verified_claims.append({
                "claim_id": claim.claim_id,
                "text": claim.text,
                "type": claim.claim_type,
                "static_score": round(score, 4),
                "temporal_support": round(support_ratio, 4),
                "is_hallucination": is_hallucination,
                "reason": flag_reason
            })
            
        # 5. Global frame trust score aggregation G(I_t)
        mu_s = float(sum(kf_scores) / len(kf_scores)) if kf_scores else 0.0
        pass_ratio = (len(claims) - unsupported_count - transient_hallucinations) / float(len(claims))
        
        w1, w2, w3 = 0.35, 0.35, 0.30
        global_trust_score = round(w1 * mu_s + w2 * pass_ratio + w3 * (1.0 - tfpr), 4)
        
        frame_status = "TRUSTED" if global_trust_score >= self.trust_cutoff else "FLAGGED"
        
        return {
            "timestamp_sec": round(keyframe_packet.timestamp_sec, 2),
            "keyframe_index": keyframe_packet.frame_idx,
            "generated_caption": caption,
            "adaptive_threshold": round(t_c, 4),
            "global_trust_score": global_trust_score,
            "tfpr": tfpr,
            "frame_status": frame_status,
            "claims": verified_claims,
            "metrics": {
                "total_claims": len(claims),
                "static_hallucinations": unsupported_count,
                "transient_hallucinations": transient_hallucinations,
                "passed_claims": len(claims) - unsupported_count - transient_hallucinations
            }
        }
