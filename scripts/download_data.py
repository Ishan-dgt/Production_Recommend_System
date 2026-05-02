"""
scripts/download_data.py
========================
Downloads and prepares the MovieLens dataset (100K, 1M, or 25M variant).

Usage:
    python scripts/download_data.py --dataset movielens-1m
    python scripts/download_data.py --dataset movielens-100k
"""

import os
import zipfile
import requests
import argparse
from pathlib import Path
from tqdm import tqdm
from loguru import logger

# ── Dataset Registry ──────────────────────────────────────────────────────────
DATASETS = {
    "movielens-100k": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
        "folder": "ml-100k",
        "ratings_file": "u.data",
        "movies_file": "u.item",
        "sep_ratings": "\t",
        "sep_movies": "|",
        "rating_cols": ["userId", "movieId", "rating", "timestamp"],
        "movie_cols": [
            "movieId", "title", "release_date", "video_release_date",
            "imdb_url", "unknown", "Action", "Adventure", "Animation",
            "Children", "Comedy", "Crime", "Documentary", "Drama",
            "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
            "Romance", "Sci-Fi", "Thriller", "War", "Western",
        ],
    },
    "movielens-1m": {
        "url": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
        "folder": "ml-1m",
        "ratings_file": "ratings.dat",
        "movies_file": "movies.dat",
        "users_file": "users.dat",
        "sep_ratings": "::",
        "sep_movies": "::",
        "rating_cols": ["userId", "movieId", "rating", "timestamp"],
        "movie_cols": ["movieId", "title", "genres"],
        "user_cols": ["userId", "gender", "age", "occupation", "zipCode"],
    },
}

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


# ── Download Helpers ───────────────────────────────────────────────────────────
def download_file(url: str, dest: Path) -> None:
    """Download a file with a tqdm progress bar."""
    logger.info(f"Downloading {url}")
    resp = requests.get(url, stream=True, timeout=60)
    resp.raise_for_status()
    total = int(resp.headers.get("content-length", 0))
    with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True) as bar:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)
            bar.update(len(chunk))
    logger.success(f"Downloaded → {dest}")


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a ZIP archive."""
    logger.info(f"Extracting {zip_path.name}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest_dir)
    logger.success(f"Extracted → {dest_dir}")


# ── Dataset Loading ────────────────────────────────────────────────────────────
def load_movielens_1m(folder: Path):
    """Load MovieLens 1M into DataFrames and save as CSVs."""
    import pandas as pd

    cfg = DATASETS["movielens-1m"]

    # Ratings
    ratings = pd.read_csv(
        folder / cfg["ratings_file"],
        sep=cfg["sep_ratings"],
        names=cfg["rating_cols"],
        engine="python",
    )

    # Movies
    movies = pd.read_csv(
        folder / cfg["movies_file"],
        sep=cfg["sep_movies"],
        names=cfg["movie_cols"],
        engine="python",
        encoding="latin-1",
    )

    # Users
    users = pd.read_csv(
        folder / cfg["users_file"],
        sep=cfg["sep_ratings"],
        names=cfg["user_cols"],
        engine="python",
    )

    return ratings, movies, users


def load_movielens_100k(folder: Path):
    """Load MovieLens 100K into DataFrames and save as CSVs."""
    import pandas as pd

    cfg = DATASETS["movielens-100k"]

    # Ratings
    ratings = pd.read_csv(
        folder / cfg["ratings_file"],
        sep=cfg["sep_ratings"],
        names=cfg["rating_cols"],
        engine="python",
    )

    # Movies — multi-column with one-hot genre flags
    movies = pd.read_csv(
        folder / cfg["movies_file"],
        sep=cfg["sep_movies"],
        names=cfg["movie_cols"],
        engine="python",
        encoding="latin-1",
    )

    # Derive genre string for compatibility with 1M format
    genre_cols = cfg["movie_cols"][6:]
    movies["genres"] = movies.apply(
        lambda r: "|".join(g for g in genre_cols if r[g] == 1), axis=1
    )

    return ratings, movies, None


# ── Main Pipeline ──────────────────────────────────────────────────────────────
def download_dataset(dataset_name: str) -> None:
    """Full download → extract → convert pipeline."""
    if dataset_name not in DATASETS:
        raise ValueError(f"Unknown dataset '{dataset_name}'. Choose from: {list(DATASETS)}")

    cfg = DATASETS[dataset_name]
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    zip_path = RAW_DIR / f"{dataset_name}.zip"
    data_folder = RAW_DIR / cfg["folder"]

    # ── Step 1: Download ──────────────────────────────────────────────────────
    if not zip_path.exists():
        download_file(cfg["url"], zip_path)
    else:
        logger.info(f"ZIP already exists, skipping download: {zip_path}")

    # ── Step 2: Extract ───────────────────────────────────────────────────────
    if not data_folder.exists():
        extract_zip(zip_path, RAW_DIR)
    else:
        logger.info(f"Already extracted: {data_folder}")

    # ── Step 3: Load & Save as clean CSVs ────────────────────────────────────
    logger.info("Loading dataset into DataFrames…")

    if dataset_name == "movielens-1m":
        ratings, movies, users = load_movielens_1m(data_folder)
    else:
        ratings, movies, users = load_movielens_100k(data_folder)

    # Save clean CSVs
    ratings.to_csv(PROCESSED_DIR / "ratings.csv", index=False)
    movies.to_csv(PROCESSED_DIR / "movies.csv", index=False)
    if users is not None:
        users.to_csv(PROCESSED_DIR / "users.csv", index=False)

    logger.success(
        f"Dataset ready!\n"
        f"  Ratings : {len(ratings):,} rows  → {PROCESSED_DIR / 'ratings.csv'}\n"
        f"  Movies  : {len(movies):,} rows   → {PROCESSED_DIR / 'movies.csv'}\n"
        + (f"  Users   : {len(users):,} rows    → {PROCESSED_DIR / 'users.csv'}" if users is not None else "")
    )

    _print_stats(ratings, movies)


def _print_stats(ratings, movies) -> None:
    """Print dataset summary statistics."""
    logger.info("=" * 50)
    logger.info("📊 Dataset Statistics")
    logger.info("=" * 50)
    logger.info(f"Total ratings  : {len(ratings):,}")
    logger.info(f"Unique users   : {ratings['userId'].nunique():,}")
    logger.info(f"Unique movies  : {ratings['movieId'].nunique():,}")
    logger.info(f"Rating range   : {ratings['rating'].min()} – {ratings['rating'].max()}")
    logger.info(f"Average rating : {ratings['rating'].mean():.2f}")
    sparsity = 1 - len(ratings) / (
        ratings["userId"].nunique() * ratings["movieId"].nunique()
    )
    logger.info(f"Matrix sparsity: {sparsity:.2%}")
    logger.info("=" * 50)


# ── CLI ────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download MovieLens dataset")
    parser.add_argument(
        "--dataset",
        default="movielens-1m",
        choices=list(DATASETS.keys()),
        help="Which MovieLens variant to download",
    )
    args = parser.parse_args()
    download_dataset(args.dataset)
