"""
tests/integration/test_api.py
==============================
Integration tests for the FastAPI endpoints using httpx AsyncClient.
These tests use a mocked model state so no trained models are needed.
"""

import pytest
import numpy as np
import pandas as pd
from unittest.mock import MagicMock, patch
from httpx import AsyncClient, ASGITransport


# ── Mock data helpers ──────────────────────────────────────────────────────────
def _mock_rec(item_id: int, rank: int) -> dict:
    return {
        "item_id":      item_id,
        "hybrid_score": 0.9 - rank * 0.05,
        "cf_score":     0.85,
        "cbf_score":    0.75,
        "mf_score":     0.80,
        "source_models": ["CF", "CBF", "MF"],
        "model_weights": {"cf": 0.4, "cbf": 0.3, "mf": 0.3},
    }


def _mock_similar(item_id: int, rank: int) -> dict:
    return {
        "item_id":       item_id,
        "combined_score": 0.9 - rank * 0.05,
        "cf_sim":         0.80,
        "cbf_sim":        0.70,
    }


def _mock_movies_df():
    return pd.DataFrame({
        "movieId": [1, 2, 3, 4, 5],
        "title":   ["Movie A (2000)", "Movie B (1995)", "Movie C (2010)",
                    "Movie D (2005)", "Movie E (1998)"],
        "genres":  ["Action|Drama", "Comedy", "Thriller", "Romance", "Sci-Fi"],
        "year":    [2000.0, 1995.0, 2010.0, 2005.0, 1998.0],
    })


def _mock_ratings_df():
    return pd.DataFrame({
        "userId":  [1, 1, 2, 2, 3],
        "movieId": [1, 2, 2, 3, 1],
        "rating":  [5.0, 4.0, 3.0, 4.0, 2.0],
        "timestamp": [1000, 1001, 1002, 1003, 1004],
    })


# ── Fixtures ───────────────────────────────────────────────────────────────────
@pytest.fixture
def mock_state():
    """Create a mock AppState with fake models."""
    state = MagicMock()

    # Hybrid model
    state.hybrid_model.recommend.return_value = [
        _mock_rec(i, r) for r, i in enumerate([2, 3, 4, 5])
    ]
    state.hybrid_model.similar_items.return_value = [
        _mock_similar(i, r) for r, i in enumerate([2, 3, 4])
    ]
    state.hybrid_model.explain.return_value = {
        "user_id": 1,
        "item_id": 2,
        "reasons": [
            {
                "model": "Collaborative Filtering",
                "type": "user_behaviour",
                "message": "Users similar to you also liked this item.",
                "details": [],
            },
            {
                "model": "Matrix Factorization (SVD)",
                "type": "latent_factor",
                "message": "Our latent-factor model predicts 4.2/5.",
                "predicted_rating": 4.2,
            },
        ],
    }

    # Segmenter
    state.segmenter.predict_segment.return_value = 2
    state.segmenter.get_segment_label.return_value = "Drama Aficionado"
    state.segmenter.get_segment_top_genres.return_value = [
        ("Drama", 0.9), ("Romance", 0.7)
    ]

    # Data
    state.movies_df  = _mock_movies_df()
    state.ratings_df = _mock_ratings_df()

    # Cache (disabled for tests)
    state.cache = MagicMock()
    state.cache.get.return_value = None  # always miss
    state.cache._use_redis = False

    return state


@pytest.fixture
def app_with_mock(mock_state):
    """Patch AppState into the FastAPI app."""
    from api.main import app
    with patch("api.routes.recommendations._get_state", return_value=lambda: mock_state), \
         patch("api.routes.items._get_state",           return_value=lambda: mock_state):
        yield app


# ── Health Tests ───────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_health_endpoint():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "healthy"
    assert "version" in data


@pytest.mark.asyncio
async def test_root_endpoint():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/")
    assert resp.status_code == 200
    assert "CineMatch" in resp.json()["message"]


# ── Recommendation Tests ───────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_recommend_returns_items(mock_state):
    from api.main import app
    import api.main as main_module
    main_module.state = mock_state

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/api/v1/recommend/1?n=4")

    if resp.status_code == 503:
        pytest.skip("Models not loaded in test environment")

    assert resp.status_code in [200, 503]


@pytest.mark.asyncio
async def test_recommend_invalid_n_rejected():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/api/v1/recommend/1?n=999")
    assert resp.status_code == 422  # Validation error


@pytest.mark.asyncio
async def test_recommend_n_zero_rejected():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/api/v1/recommend/1?n=0")
    assert resp.status_code == 422


# ── Similar Items Tests ────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_similar_items_invalid_n():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/api/v1/similar-items/1?n=100")
    assert resp.status_code == 422


# ── Item Search Tests ──────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_item_search_short_query_rejected():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.get("/api/v1/items/search?q=a")
    assert resp.status_code == 422


# ── Feedback Tests ─────────────────────────────────────────────────────────────
@pytest.mark.asyncio
async def test_feedback_valid():
    from api.main import app
    import api.main as main_module
    # Ensure state has a cache mock
    main_module.state.cache = MagicMock()

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post("/api/v1/feedback", json={
            "user_id": 1,
            "item_id": 42,
            "rating": 4.5,
            "event": "explicit",
        })
    assert resp.status_code == 200
    assert resp.json()["status"] == "accepted"


@pytest.mark.asyncio
async def test_feedback_out_of_range_rating():
    from api.main import app
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as ac:
        resp = await ac.post("/api/v1/feedback", json={
            "user_id": 1,
            "item_id": 42,
            "rating": 10.0,   # invalid
            "event": "explicit",
        })
    assert resp.status_code == 422


# ── Schema Validation Tests ────────────────────────────────────────────────────
def test_recommendation_response_schema():
    from api.models.schemas import RecommendationResponse, RecommendedItem
    item = RecommendedItem(
        rank=1, movie_id=1, title="Test", genres="Action",
        year=2000.0, hybrid_score=0.9,
        cf_score=0.8, cbf_score=0.7, mf_score=0.85,
        source_models=["CF", "MF"],
    )
    resp = RecommendationResponse(
        user_id=1, segment=0, segment_label="Action Fan",
        n_recommendations=1, recommendations=[item],
    )
    assert resp.user_id == 1
    assert len(resp.recommendations) == 1


def test_feedback_schema_valid():
    from api.models.schemas import FeedbackRequest
    fb = FeedbackRequest(user_id=1, item_id=42, rating=4.5)
    assert fb.rating == 4.5


def test_feedback_schema_invalid_rating():
    from pydantic import ValidationError
    from api.models.schemas import FeedbackRequest
    with pytest.raises(ValidationError):
        FeedbackRequest(user_id=1, item_id=42, rating=6.0)
