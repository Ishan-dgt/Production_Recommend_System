"""
api/routes/recommendations.py
==============================
FastAPI routes for personalised recommendations and explanations.
"""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Depends
from loguru import logger

from api.models.schemas import (
    RecommendationResponse, RecommendedItem,
    ExplanationResponse, ExplanationReason,
    FeedbackRequest, FeedbackResponse,
    SegmentInfo,
)

router = APIRouter()


# ── Dependency helpers ─────────────────────────────────────────────────────────
def _get_state():
    from api.main import state
    return state


def _get_movie_info(movie_id: int, movies_df: pd.DataFrame) -> dict:
    """Look up movie metadata by ID."""
    if movies_df is None:
        return {}
    row = movies_df[movies_df["movieId"] == movie_id]
    if row.empty:
        return {}
    r = row.iloc[0]
    return {
        "title":  r.get("title", "Unknown"),
        "genres": r.get("genres", ""),
        "year":   r.get("year", None),
    }


# ── GET /recommend/{user_id} ──────────────────────────────────────────────────
@router.get(
    "/recommend/{user_id}",
    response_model=RecommendationResponse,
    summary="Get personalised recommendations for a user",
)
async def get_recommendations(
    user_id: int,
    n: int = Query(default=10, ge=1, le=50, description="Number of recommendations"),
    state=Depends(_get_state),
):
    """
    Returns the top-N personalised movie recommendations for `user_id`
    using the hybrid model (CF + CBF + MF).

    - **user_id**: Target user ID (must exist in the training data)
    - **n**: Number of results (1–50)
    """
    t_start = time.time()

    if state.hybrid_model is None:
        raise HTTPException(
            status_code=503,
            detail="Models not loaded. Run training pipeline first."
        )

    # ── Cache lookup ──────────────────────────────────────────────────────────
    cache_key = f"recs:{user_id}:n{n}"
    if state.cache:
        cached = state.cache.get(cache_key)
        if cached:
            logger.debug(f"Cache HIT: {cache_key}")
            cached["from_cache"] = True
            cached["latency_ms"] = round((time.time() - t_start) * 1000, 2)
            return RecommendationResponse(**cached)

    # ── Generate recommendations ──────────────────────────────────────────────
    try:
        raw_recs = state.hybrid_model.recommend(user_id, n=n)
    except Exception as e:
        logger.error(f"Recommend failed for user {user_id}: {e}")
        raise HTTPException(status_code=500, detail=f"Recommendation error: {str(e)}")

    if not raw_recs:
        raise HTTPException(
            status_code=404,
            detail=f"No recommendations found for user {user_id}. "
                   "User may not exist in training data."
        )

    # ── Enrich with movie metadata ────────────────────────────────────────────
    items = []
    for rank, rec in enumerate(raw_recs, 1):
        meta = _get_movie_info(rec["item_id"], state.movies_df)
        items.append(RecommendedItem(
            rank         = rank,
            movie_id     = rec["item_id"],
            title        = meta.get("title"),
            genres       = meta.get("genres"),
            year         = meta.get("year"),
            hybrid_score = rec["hybrid_score"],
            cf_score     = rec["cf_score"],
            cbf_score    = rec["cbf_score"],
            mf_score     = rec["mf_score"],
            source_models= rec["source_models"],
        ))

    # ── User segment ──────────────────────────────────────────────────────────
    segment_id    = None
    segment_label = None
    if state.segmenter:
        try:
            segment_id    = state.segmenter.predict_segment(user_id)
            segment_label = state.segmenter.get_segment_label(segment_id)
        except Exception:
            pass

    latency_ms = round((time.time() - t_start) * 1000, 2)
    payload = RecommendationResponse(
        user_id           = user_id,
        segment           = segment_id,
        segment_label     = segment_label,
        n_recommendations = len(items),
        recommendations   = items,
        from_cache        = False,
        latency_ms        = latency_ms,
    )

    # ── Cache store ───────────────────────────────────────────────────────────
    if state.cache:
        state.cache.set(cache_key, payload.model_dump())

    logger.info(
        f"Recommend → user={user_id}  n={len(items)}  "
        f"segment={segment_id}  latency={latency_ms}ms"
    )
    return payload


# ── GET /explain/{user_id}/{item_id} ──────────────────────────────────────────
@router.get(
    "/explain/{user_id}/{item_id}",
    response_model=ExplanationResponse,
    summary="Explain why an item was recommended to a user",
)
async def explain_recommendation(
    user_id: int,
    item_id: int,
    state=Depends(_get_state),
):
    """
    Provides an explainable AI (XAI) justification for why `item_id`
    would be recommended to `user_id`.

    Returns reasons from each contributing sub-model:
    - **CF**: "Users similar to you also liked..."
    - **CBF**: "Because you liked [similar item]..."
    - **MF**: "Our model predicts a rating of X/5..."
    """
    if state.hybrid_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    try:
        raw_explanation = state.hybrid_model.explain(user_id, item_id)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    meta  = _get_movie_info(item_id, state.movies_df)
    reasons = [
        ExplanationReason(
            model   = r["model"],
            type    = r["type"],
            message = r["message"],
            details = r.get("details") or r.get("key_features"),
        )
        for r in raw_explanation.get("reasons", [])
    ]

    return ExplanationResponse(
        user_id = user_id,
        item_id = item_id,
        title   = meta.get("title"),
        reasons = reasons,
    )


# ── POST /feedback ─────────────────────────────────────────────────────────────
@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    summary="Submit user feedback / rating",
)
async def submit_feedback(
    feedback: FeedbackRequest,
    state=Depends(_get_state),
):
    """
    Accepts explicit or implicit user feedback.
    In production this would trigger incremental model updates.
    Currently: logs the feedback and invalidates the user's cache.
    """
    logger.info(
        f"Feedback received: user={feedback.user_id} "
        f"item={feedback.item_id} rating={feedback.rating} "
        f"event={feedback.event}"
    )

    # Invalidate user recommendation cache
    if state.cache:
        for n in [5, 10, 20, 50]:
            state.cache.delete(f"recs:{feedback.user_id}:n{n}")
        logger.debug(f"Cache invalidated for user {feedback.user_id}")

    # TODO: push to a queue (Kafka / SQS) for async model retraining
    return FeedbackResponse(
        status  = "accepted",
        message = "Feedback recorded. Cache refreshed.",
    )


# ── GET /segment/{user_id} ────────────────────────────────────────────────────
@router.get(
    "/segment/{user_id}",
    response_model=SegmentInfo,
    summary="Get user taste segment",
)
async def get_user_segment(
    user_id: int,
    state=Depends(_get_state),
):
    """Return the user's taste cluster / segment label."""
    if state.segmenter is None:
        raise HTTPException(status_code=503, detail="Segmenter not loaded.")

    segment_id = state.segmenter.predict_segment(user_id)
    if segment_id == -1:
        raise HTTPException(
            status_code=404, detail=f"User {user_id} not found in segmentation."
        )

    top_genres = [g for g, _ in state.segmenter.get_segment_top_genres(segment_id)]
    return SegmentInfo(
        user_id    = user_id,
        segment_id = segment_id,
        label      = state.segmenter.get_segment_label(segment_id),
        top_genres = top_genres,
    )
