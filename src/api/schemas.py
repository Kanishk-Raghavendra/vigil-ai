from pydantic import BaseModel, Field
from typing import List, Dict, Any, Optional

class SpatialClaim(BaseModel):
    claim_id: str
    class_name: str
    bbox: List[float]  # [x1, y1, x2, y2]
    confidence: float
    static_score: float
    kinematic_support: float
    temporal_support: float
    is_hallucination: bool
    reason: Optional[str] = "VERIFIED"

class FrameAuditResult(BaseModel):
    timestamp_sec: float
    frame_index: int
    frame_status: str  # "VERIFIED" | "FLAGGED"
    global_trust_score: float
    adaptive_threshold: float
    claims: List[SpatialClaim]
    metrics: Dict[str, Any]

class SystemHealthSchema(BaseModel):
    status: str
    version: str
    device: str
    mode: str
