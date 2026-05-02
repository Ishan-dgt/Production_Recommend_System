"""
api/models/schemas.py
======================
Pydantic request/response models for the CineMatch API.
"""

from __future__ import annotations

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field


# ── Health ─────────────────────────────────────────────────────────────────────
class HealthResponse(BaseModel):
    status:        str
    version:       str
    models_loaded: bool
    cache_status:  str


# ── Movies ─────────────────────────────────────────────────────────────────────
class MovieInfo(BaseModel):
    movie_id:   int
    title:      str
    genres:     Optional[str] = None
    year:       Optional[float] = None

    class Config:
        from_attributes = True


# ── Recommendations ────────────────────────────────────────────────────────────
class RecommendedItem(BaseModel):
    rank:         int
    movie_id:     int
    title:        Optional[str] = None
    genres:       Optional[str] = None
    year:         Optional[float] = None
    hybrid_score: float = Field(description="Final blended score [0-1]")
    cf_score:     float = Field(description="Collaborative filtering score [0-1]")
    cbf_score:    float = Field(description="Content-based filtering score [0-1]")
    mf_score:     float = Field(description="Matrix factorization score [0-1]")
    source_models: List[str] = Field(description="Which sub-models contributed")


class RecommendationResponse(BaseModel):
    user_id:        int
    segment:        Optional[int] = None
    segment_label:  Optional[str] = None
    n_recommendations: int
    recommendations: List[RecommendedItem]
    from_cache:     bool = False
    latency_ms:     Optional[float] = None


# ── Similar Items ──────────────────────────────────────────────────────────────
class SimilarItem(BaseModel):
    rank:           int
    movie_id:       int
    title:          Optional[str] = None
    genres:         Optional[str] = None
    combined_score: float
    cf_sim:         Optional[float] = None
    cbf_sim:        Optional[float] = None


class SimilarItemsResponse(BaseModel):
    item_id:      int
    item_title:   Optional[str] = None
    n_results:    int
    similar_items: List[SimilarItem]
    from_cache:   bool = False


# ── Explanation ────────────────────────────────────────────────────────────────
class ExplanationReason(BaseModel):
    model:   str
    type:    str
    message: str
    details: Optional[Any] = None


class ExplanationResponse(BaseModel):
    user_id:  int
    item_id:  int
    title:    Optional[str] = None
    reasons:  List[ExplanationReason]


# ── Feedback ───────────────────────────────────────────────────────────────────
class FeedbackRequest(BaseModel):
    user_id:  int   = Field(..., description="User who is providing feedback")
    item_id:  int   = Field(..., description="Item being rated")
    rating:   float = Field(..., ge=0.5, le=5.0, description="Rating (0.5–5.0)")
    event:    str   = Field(default="explicit", description="explicit | click | watch | skip")

class FeedbackResponse(BaseModel):
    status:  str
    message: str


# ── User Segment ───────────────────────────────────────────────────────────────
class SegmentInfo(BaseModel):
    user_id:     int
    segment_id:  int
    label:       str
    top_genres:  List[str]
