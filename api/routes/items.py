"""
api/routes/items.py
====================
FastAPI routes for item-level operations (similar items, metadata).
"""

from __future__ import annotations

import time
from typing import Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query, Depends
from loguru import logger

from api.models.schemas import SimilarItemsResponse, SimilarItem, MovieInfo

router = APIRouter()


def _get_state():
    from api.main import state
    return state


def _get_movie_info(movie_id: int, movies_df: Optional[pd.DataFrame]) -> dict:
    if movies_df is None:
        return {}
    row = movies_df[movies_df["movieId"] == movie_id]
    if row.empty:
        return {}
    r = row.iloc[0]
    return {
        "title":  r.get("title", "Unknown"),
        "genres": r.get("genres", ""),
        "year":   float(r["year"]) if pd.notna(r.get("year")) else None,
    }


# ── GET /similar-items/{item_id} ──────────────────────────────────────────────
@router.get(
    "/similar-items/{item_id}",
    response_model=SimilarItemsResponse,
    summary="Get items similar to a given movie",
)
async def get_similar_items(
    item_id: int,
    n: int = Query(default=10, ge=1, le=50),
    state=Depends(_get_state),
):
    """
    Returns the top-N most similar movies to `item_id`.

    Similarity is computed via a blend of:
    - **CF** item-item cosine similarity (collaborative signal)
    - **CBF** TF-IDF cosine similarity (content signal)
    """
    t_start = time.time()

    if state.hybrid_model is None:
        raise HTTPException(status_code=503, detail="Models not loaded.")

    # Cache
    cache_key = f"similar:{item_id}:n{n}"
    if state.cache:
        cached = state.cache.get(cache_key)
        if cached:
            cached["from_cache"] = True
            return SimilarItemsResponse(**cached)

    try:
        raw = state.hybrid_model.similar_items(item_id, n=n)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    if not raw:
        raise HTTPException(
            status_code=404,
            detail=f"No similar items found for item_id={item_id}."
        )

    items = []
    for rank, rec in enumerate(raw, 1):
        meta = _get_movie_info(rec["item_id"], state.movies_df)
        items.append(SimilarItem(
            rank           = rank,
            movie_id       = rec["item_id"],
            title          = meta.get("title"),
            genres         = meta.get("genres"),
            combined_score = round(rec["combined_score"], 6),
            cf_sim         = round(rec["cf_sim"], 6),
            cbf_sim        = round(rec["cbf_sim"], 6),
        ))

    src_meta   = _get_movie_info(item_id, state.movies_df)
    latency_ms = round((time.time() - t_start) * 1000, 2)

    payload = SimilarItemsResponse(
        item_id     = item_id,
        item_title  = src_meta.get("title"),
        n_results   = len(items),
        similar_items = items,
        from_cache  = False,
    )

    if state.cache:
        state.cache.set(cache_key, payload.model_dump())

    logger.info(
        f"SimilarItems → item={item_id} n={len(items)} latency={latency_ms}ms"
    )
    return payload


# ── GET /items/{item_id} ──────────────────────────────────────────────────────
@router.get(
    "/items/{item_id}",
    response_model=MovieInfo,
    summary="Get metadata for a specific movie",
)
async def get_item_metadata(
    item_id: int,
    state=Depends(_get_state),
):
    """Return title, genres, and year for a movie ID."""
    meta = _get_movie_info(item_id, state.movies_df)
    if not meta:
        raise HTTPException(status_code=404, detail=f"Movie {item_id} not found.")
    return MovieInfo(
        movie_id = item_id,
        title    = meta.get("title", "Unknown"),
        genres   = meta.get("genres"),
        year     = meta.get("year"),
    )


# ── GET /items/search ─────────────────────────────────────────────────────────
@router.get(
    "/items/search",
    summary="Search movies by title keyword",
)
async def search_items(
    q: str = Query(..., min_length=2, description="Title search query"),
    limit: int = Query(default=10, ge=1, le=50),
    state=Depends(_get_state),
):
    """Full-text search on movie titles (case-insensitive substring match)."""
    if state.movies_df is None:
        raise HTTPException(status_code=503, detail="Movie data not loaded.")

    mask    = state.movies_df["title"].str.contains(q, case=False, na=False)
    matches = state.movies_df[mask].head(limit)

    if matches.empty:
        return {"query": q, "results": []}

    results = []
    for _, row in matches.iterrows():
        results.append({
            "movie_id": int(row["movieId"]),
            "title":    row.get("title", ""),
            "genres":   row.get("genres", ""),
            "year":     float(row["year"]) if pd.notna(row.get("year")) else None,
        })

    return {"query": q, "total": len(results), "results": results}
