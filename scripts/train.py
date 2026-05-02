"""
scripts/train.py
=================
End-to-end training pipeline.

Steps:
  1. Load and preprocess data
  2. Train Collaborative Filter
  3. Train Content-Based Filter
  4. Train Matrix Factorization (SVD)
  5. Assemble Hybrid Model
  6. Train User Segmenter
  7. Evaluate on validation / test set
  8. Save all models

Usage:
    python scripts/train.py
    python scripts/train.py --dataset movielens-100k --skip-cf
"""

import argparse
import time
from pathlib import Path

import yaml
import numpy as np
import pandas as pd
from loguru import logger

from src.utils.logger import setup_logger
from src.data.preprocessing import (
    DataLoader, DataPreprocessor, build_user_item_matrix
)
from src.models.collaborative_filtering import CollaborativeFilter
from src.models.content_based           import ContentBasedFilter
from src.models.matrix_factorization   import SVDRecommender
from src.models.hybrid_model           import HybridRecommender
from src.models.user_segmentation      import UserSegmenter
from src.utils.metrics import (
    evaluate_rating_predictions, evaluate_recommendations
)


# ── Load Config ────────────────────────────────────────────────────────────────
def load_config(path: str = "config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def main(args):
    # ── Setup ──────────────────────────────────────────────────────────────────
    cfg = load_config()
    setup_logger()

    model_dir = Path(cfg["models"]["saved_path"])
    model_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Load Data ───────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Loading data")
    loader = DataLoader()
    ratings, movies, users = loader.load_all()

    # ── 2. Preprocess ──────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Preprocessing")
    preprocessor = DataPreprocessor(
        min_ratings_per_user=cfg["data"]["min_ratings_per_user"],
        min_ratings_per_item=cfg["data"]["min_ratings_per_item"],
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
    )
    data = preprocessor.run(ratings, movies)
    train   = data["train"]
    val     = data["val"]
    test    = data["test"]
    movies  = data["movies"]

    user2idx = data["user2idx"]
    item2idx = data["item2idx"]

    ratings_matrix = build_user_item_matrix(train, user2idx, item2idx)
    all_item_ids   = list(item2idx.keys())

    # ── 3. Collaborative Filtering ─────────────────────────────────────────────
    if not args.skip_cf:
        logger.info("=" * 60)
        logger.info("STEP 3: Training Collaborative Filter")
        t0 = time.time()
        cf_cfg = cfg["models"]["collaborative_filtering"]
        cf_model = CollaborativeFilter(
            method            = cf_cfg["method"],
            similarity_metric = cf_cfg["similarity_metric"],
            k                 = cf_cfg["k_neighbors"],
            min_k             = cf_cfg["min_k"],
        )
        cf_model.fit(train, user2idx, item2idx, ratings_matrix)
        cf_model.save(model_dir / "collaborative_filter.pkl")
        logger.info(f"CF training took {time.time()-t0:.1f}s")
    else:
        logger.info("Skipping CF (--skip-cf flag)")
        cf_model = CollaborativeFilter.load(model_dir / "collaborative_filter.pkl")

    # ── 4. Content-Based Filtering ─────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4: Training Content-Based Filter")
    t0 = time.time()
    cbf_cfg = cfg["models"]["content_based"]
    cbf_model = ContentBasedFilter(
        max_features  = cbf_cfg["max_features"],
        ngram_range   = tuple(cbf_cfg["ngram_range"]),
        top_n_similar = cbf_cfg["top_n"],
    )
    cbf_model.fit(movies)
    cbf_model.save(model_dir / "content_based_filter.pkl")
    logger.info(f"CBF training took {time.time()-t0:.1f}s")

    # ── 5. Matrix Factorization ────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5: Training Matrix Factorization (SVD)")
    t0 = time.time()
    mf_cfg = cfg["models"]["matrix_factorization"]
    mf_model = SVDRecommender(
        algorithm    = mf_cfg["algorithm"],
        n_factors    = mf_cfg["n_factors"],
        n_epochs     = mf_cfg["n_epochs"],
        lr_all       = mf_cfg["lr_all"],
        reg_all      = mf_cfg["reg_all"],
        random_state = mf_cfg["random_state"],
    )
    mf_model.fit(train)
    mf_model.save(model_dir / "svd_recommender.pkl")
    logger.info(f"MF training took {time.time()-t0:.1f}s")

    # ── 6. Hybrid Model ────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 6: Assembling Hybrid Model")
    h_cfg = cfg["models"]["hybrid"]
    hybrid = HybridRecommender(
        cf_weight       = h_cfg["cf_weight"],
        cbf_weight      = h_cfg["cbf_weight"],
        mf_weight       = h_cfg["mf_weight"],
        min_cf_ratings  = h_cfg["min_ratings_for_cf"],
    )
    hybrid.fit(cf_model, cbf_model, mf_model, train)
    hybrid.save(model_dir / "hybrid_recommender.pkl")

    # ── 7. User Segmentation ───────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 7: Training User Segmenter")
    seg_cfg = cfg["models"]["user_segmentation"]
    segmenter = UserSegmenter(
        algorithm    = seg_cfg["algorithm"],
        n_clusters   = seg_cfg["n_clusters"],
        random_state = seg_cfg["random_state"],
    )
    segmenter.fit(data["ratings_clean"], movies)
    segmenter.save(model_dir / "user_segmenter.pkl")
    logger.info(segmenter.get_all_segments_summary().to_string())

    # ── 8. Evaluation ──────────────────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 8: Evaluating models")

    # Rating prediction metrics (SVD)
    rating_metrics = evaluate_rating_predictions(
        test_df     = test,
        predict_fn  = mf_model.predict,
        sample_size = 3000,
    )

    # Ranking metrics (Hybrid)
    def hybrid_recommend_fn(user_id: int):
        recs = hybrid.recommend(user_id, n=20)
        return [r["item_id"] for r in recs]

    k_values = cfg["evaluation"]["k_values"]
    rank_metrics = evaluate_recommendations(
        test_df      = test,
        recommend_fn = hybrid_recommend_fn,
        k_values     = k_values,
        sample_users = 200,
    )

    # Print final report
    logger.info("=" * 60)
    logger.info("📊 FINAL EVALUATION REPORT")
    logger.info("=" * 60)
    logger.info("Rating Prediction (SVD):")
    logger.info(f"  RMSE : {rating_metrics['rmse']:.4f}")
    logger.info(f"  MAE  : {rating_metrics['mae']:.4f}")
    logger.info("Ranking Quality (Hybrid):")
    for k in k_values:
        logger.info(
            f"  @{k:2d}  P={rank_metrics.get(f'precision@{k}', 0):.4f}  "
            f"R={rank_metrics.get(f'recall@{k}', 0):.4f}  "
            f"NDCG={rank_metrics.get(f'ndcg@{k}', 0):.4f}"
        )
    logger.info("=" * 60)
    logger.success("Training pipeline complete! All models saved.")

    return {
        "rating_metrics": rating_metrics,
        "rank_metrics":   rank_metrics,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CineMatch Pro models")
    parser.add_argument("--skip-cf", action="store_true",
                        help="Skip CF training (load from disk)")
    parser.add_argument("--config", default="config.yaml")
    args = parser.parse_args()
    main(args)
