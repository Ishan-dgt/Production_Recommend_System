"""
api/main.py
============
FastAPI application entry point for CineMatch Pro Recommendation API.

Endpoints:
  GET  /health                    — liveness check
  GET  /metrics                   — Prometheus metrics
  GET  /recommend/{user_id}       — personalised top-N recommendations
  GET  /similar-items/{item_id}   — content/CF similar items
  GET  /explain/{user_id}/{item_id} — XAI explanation for a recommendation
  POST /feedback                  — user rating feedback (incremental learning hook)
"""

import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import yaml
import pandas as pd
from fastapi import FastAPI, HTTPException, Depends, Query, Header
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from prometheus_client import (
    Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
)
from starlette.responses import Response

from api.routes.recommendations import router as rec_router
from api.routes.items           import router as items_router
from api.models.schemas         import HealthResponse
from src.utils.logger import setup_logger
from src.utils.cache  import CacheManager


# ── Load Config ────────────────────────────────────────────────────────────────
def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ── Prometheus Metrics ─────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "cinematch_requests_total",
    "Total requests",
    ["method", "endpoint", "status"],
)
REQUEST_LATENCY = Histogram(
    "cinematch_request_duration_seconds",
    "Request latency",
    ["endpoint"],
)


# ── Application State ──────────────────────────────────────────────────────────
class AppState:
    """Singleton holding all loaded models and shared resources."""
    hybrid_model = None
    segmenter    = None
    movies_df    = None
    ratings_df   = None
    cache        = None
    config       = None


state = AppState()


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load models on startup; clean up on shutdown."""
    setup_logger()
    logger.info("🚀 CineMatch Pro API starting…")

    cfg = load_config()
    state.config = cfg

    # ── Cache
    redis_cfg = cfg.get("redis", {})
    state.cache = CacheManager(
        host     = os.getenv("REDIS_HOST", redis_cfg.get("host", "localhost")),
        port     = int(os.getenv("REDIS_PORT", redis_cfg.get("port", 6379))),
        db       = redis_cfg.get("db", 0),
        password = os.getenv("REDIS_PASSWORD") or redis_cfg.get("password"),
        default_ttl = cfg["api"].get("cache_ttl_seconds", 3600),
    )

    # ── Models
    model_dir = Path(cfg["models"]["saved_path"])
    try:
        from src.models.hybrid_model      import HybridRecommender
        from src.models.user_segmentation import UserSegmenter

        state.hybrid_model = HybridRecommender.load(
            model_dir / "hybrid_recommender.pkl"
        )
        state.segmenter = UserSegmenter.load(
            model_dir / "user_segmenter.pkl"
        )
        logger.success("Models loaded successfully.")
    except FileNotFoundError as e:
        logger.error(
            f"Model file not found: {e}. "
            "Run `python scripts/train.py` first."
        )
        state.hybrid_model = None

    # ── Data (for item metadata and lookups)
    try:
        processed_dir = Path(cfg["data"]["processed_path"])
        state.movies_df  = pd.read_csv(processed_dir / "movies.csv")
        state.ratings_df = pd.read_csv(processed_dir / "ratings.csv")
        logger.info(
            f"Loaded {len(state.movies_df):,} movies, "
            f"{len(state.ratings_df):,} ratings"
        )
    except FileNotFoundError:
        logger.warning("Data files not found. Run scripts/download_data.py first.")

    yield

    # ── Shutdown
    logger.info("CineMatch Pro API shutting down.")


# ── App Factory ────────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "CineMatch Pro",
    description = (
        "End-to-End Hybrid Recommendation API combining "
        "Collaborative Filtering, Content-Based Filtering, and Matrix Factorization."
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)

# ── CORS ───────────────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins  = ["*"],          # tighten in production
    allow_methods  = ["*"],
    allow_headers  = ["*"],
)

# ── Middleware: request timing + metrics ───────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request, call_next):
    start = time.time()
    response = await call_next(request)
    duration = time.time() - start

    REQUEST_COUNT.labels(
        method   = request.method,
        endpoint = request.url.path,
        status   = response.status_code,
    ).inc()
    REQUEST_LATENCY.labels(
        endpoint = request.url.path
    ).observe(duration)

    response.headers["X-Response-Time"] = f"{duration*1000:.1f}ms"
    return response


# ── Routers ────────────────────────────────────────────────────────────────────
app.include_router(rec_router,   prefix="/api/v1", tags=["Recommendations"])
app.include_router(items_router, prefix="/api/v1", tags=["Items"])


# ── Core Endpoints ─────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Liveness probe — always returns 200 if the API is up."""
    return HealthResponse(
        status        = "healthy",
        version       = "1.0.0",
        models_loaded = state.hybrid_model is not None,
        cache_status  = "redis" if state.cache and state.cache._use_redis else "in-memory",
    )


@app.get("/metrics", tags=["Monitoring"], include_in_schema=False)
async def prometheus_metrics():
    """Expose Prometheus metrics."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/", tags=["Root"], include_in_schema=False)
async def root():
    return {
        "message": "Welcome to CineMatch Pro API 🎬",
        "docs": "/docs",
        "health": "/health",
    }


# ── Dependency: state accessor ─────────────────────────────────────────────────
def get_state() -> AppState:
    return state
