"""
tests/unit/test_models.py
==========================
Unit tests for all core ML modules.
"""

import pytest
import numpy as np
import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def small_ratings():
    """Minimal ratings DataFrame for fast unit tests."""
    data = {
        "userId":    [1, 1, 1, 1, 1,
                      2, 2, 2, 2, 2,
                      3, 3, 3, 3, 3,
                      4, 4, 4, 4, 4,
                      5, 5, 5, 5, 5],
        "movieId":   [1, 2, 3, 4, 5,
                      1, 2, 3, 4, 6,
                      2, 3, 4, 5, 6,
                      1, 3, 5, 6, 7,
                      2, 4, 6, 7, 8],
        "rating":    [5.0, 4.0, 3.0, 2.0, 1.0,
                      4.0, 5.0, 3.0, 2.0, 4.0,
                      3.0, 4.0, 5.0, 3.0, 2.0,
                      2.0, 3.0, 4.0, 5.0, 3.0,
                      1.0, 2.0, 3.0, 4.0, 5.0],
        "timestamp": list(range(25)),
    }
    return pd.DataFrame(data)


@pytest.fixture
def small_movies():
    """Minimal movies DataFrame."""
    data = {
        "movieId":     [1, 2, 3, 4, 5, 6, 7, 8],
        "title":       [
            "Action Movie (2000)", "Drama Film (1995)", "Comedy Show (2010)",
            "Thriller Flick (2005)", "Romance Story (1998)",
            "Horror Night (2015)", "Sci-Fi Adventure (2020)", "Western Tale (1980)",
        ],
        "genres": [
            "Action|Adventure", "Drama|Romance", "Comedy",
            "Thriller|Crime", "Romance|Drama",
            "Horror", "Sci-Fi|Adventure", "Western",
        ],
    }
    df = pd.DataFrame(data)
    # Simulate feature engineering
    df["title_clean"] = df["title"].str.replace(r"\s*\(\d{4}\)$", "", regex=True)
    df["year"] = df["title"].str.extract(r"\((\d{4})\)$").astype(float)
    df["genre_list"] = df["genres"].str.split("|")
    df["year_scaled"] = (df["year"] - df["year"].min()) / (df["year"].max() - df["year"].min())

    genre_list_all = [
        "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
        "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical",
        "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
    ]
    for g in genre_list_all:
        df[f"genre_{g.lower().replace('-', '_')}"] = df["genre_list"].apply(
            lambda genres: 1 if g in genres else 0
        )

    df["content_str"] = df.apply(
        lambda r: f"{r['title_clean'].lower()} {' '.join(r['genre_list'] * 3)}",
        axis=1
    )
    return df


@pytest.fixture
def idx_maps(small_ratings):
    """Build user/item index maps."""
    user_ids  = sorted(small_ratings["userId"].unique())
    movie_ids = sorted(small_ratings["movieId"].unique())
    user2idx  = {u: i for i, u in enumerate(user_ids)}
    item2idx  = {m: i for i, m in enumerate(movie_ids)}
    return user2idx, item2idx


@pytest.fixture
def ratings_matrix(small_ratings, idx_maps):
    """Build the dense ratings matrix."""
    user2idx, item2idx = idx_maps
    n_users = len(user2idx)
    n_items = len(item2idx)
    mat = np.zeros((n_users, n_items), dtype=np.float32)
    for row in small_ratings.itertuples(index=False):
        u = user2idx.get(row.userId)
        m = item2idx.get(row.movieId)
        if u is not None and m is not None:
            mat[u, m] = row.rating
    return mat


# ─────────────────────────────────────────────────────────────────────────────
# 1. Preprocessing
# ─────────────────────────────────────────────────────────────────────────────
class TestDataPreprocessor:

    def test_clean_ratings_removes_duplicates(self, small_ratings):
        from src.data.preprocessing import DataPreprocessor
        duped = pd.concat([small_ratings, small_ratings.iloc[:5]], ignore_index=True)
        pp = DataPreprocessor(min_ratings_per_user=1, min_ratings_per_item=1)
        cleaned = pp.clean_ratings(duped)
        # No duplicate (user, movie) pairs
        assert cleaned.duplicated(subset=["userId", "movieId"]).sum() == 0

    def test_clean_ratings_filters_sparse_users(self, small_ratings):
        from src.data.preprocessing import DataPreprocessor
        pp = DataPreprocessor(min_ratings_per_user=10, min_ratings_per_item=1)
        cleaned = pp.clean_ratings(small_ratings)
        # All users in the result must have >= 10 ratings
        assert len(cleaned) == 0 or cleaned["userId"].value_counts().min() >= 10

    def test_engineer_movie_features(self, small_movies):
        from src.data.preprocessing import DataPreprocessor
        pp = DataPreprocessor()
        # Should not raise
        result = pp.engineer_movie_features(small_movies[["movieId", "title", "genres"]])
        assert "year" in result.columns
        assert "content_str" in result.columns
        assert "title_clean" in result.columns

    def test_split_data_sizes(self, small_ratings):
        from src.data.preprocessing import DataPreprocessor
        pp = DataPreprocessor(
            min_ratings_per_user=1, min_ratings_per_item=1,
            test_size=0.2, val_size=0.1
        )
        train, val, test = pp.split_data(small_ratings)
        total = len(train) + len(val) + len(test)
        assert total == len(small_ratings)

    def test_build_user_item_matrix_shape(self, small_ratings, idx_maps, ratings_matrix):
        n_users = len(idx_maps[0])
        n_items = len(idx_maps[1])
        assert ratings_matrix.shape == (n_users, n_items)
        assert ratings_matrix.min() >= 0
        assert ratings_matrix.max() <= 5.0


# ─────────────────────────────────────────────────────────────────────────────
# 2. Collaborative Filtering
# ─────────────────────────────────────────────────────────────────────────────
class TestCollaborativeFilter:

    def test_fit_builds_similarity_matrix(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        n_items = len(item2idx)
        assert cf.similarity_matrix_.shape == (n_items, n_items)

    def test_similarity_matrix_diagonal_is_zero(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        diag = np.diag(cf.similarity_matrix_)
        assert np.allclose(diag, 0.0)

    def test_recommend_returns_correct_count(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        recs = cf.recommend(user_id=1, n=3)
        assert isinstance(recs, list)
        assert len(recs) <= 3

    def test_recommend_excludes_rated_items(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        rated = set(small_ratings[small_ratings["userId"] == 1]["movieId"].tolist())
        recs = cf.recommend(user_id=1, n=10, exclude_rated=True)
        rec_ids = {r[0] for r in recs}
        assert len(rec_ids & rated) == 0

    def test_similar_items(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        sims = cf.similar_items(item_id=1, n=3)
        assert isinstance(sims, list)
        # item IDs may be Python int or numpy integer; scores must be float-like
        assert all(isinstance(s[0], (int, np.integer)) and isinstance(s[1], float)
                   for s in sims)

    def test_explain_returns_dict(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        exp = cf.explain(user_id=1, item_id=2)
        assert "reason" in exp
        assert "similar_rated" in exp

    def test_predict_clipped_between_05_and_5(self, small_ratings, idx_maps, ratings_matrix):
        from src.models.collaborative_filtering import CollaborativeFilter
        user2idx, item2idx = idx_maps
        cf = CollaborativeFilter(method="item-item", k=3, min_k=1)
        cf.fit(small_ratings, user2idx, item2idx, ratings_matrix)
        for uid in [1, 2, 3]:
            for mid in [1, 2, 3, 4]:
                pred = cf.predict(uid, mid)
                if pred is not None:
                    assert 0.5 <= pred <= 5.0

    def test_unfitted_raises(self):
        from src.models.collaborative_filtering import CollaborativeFilter
        cf = CollaborativeFilter()
        with pytest.raises(RuntimeError, match="not fitted"):
            cf.recommend(1, n=5)


# ─────────────────────────────────────────────────────────────────────────────
# 3. Content-Based Filtering
# ─────────────────────────────────────────────────────────────────────────────
class TestContentBasedFilter:

    def test_fit_builds_tfidf_matrix(self, small_movies):
        from src.models.content_based import ContentBasedFilter
        cbf = ContentBasedFilter(max_features=100)
        cbf.fit(small_movies)
        assert cbf.tfidf_matrix_ is not None
        assert cbf.tfidf_matrix_.shape[0] == len(small_movies)

    def test_similarity_matrix_shape(self, small_movies):
        from src.models.content_based import ContentBasedFilter
        cbf = ContentBasedFilter(max_features=100)
        cbf.fit(small_movies)
        n = len(small_movies)
        assert cbf.item_sim_matrix_.shape == (n, n)

    def test_recommend_for_item_returns_list(self, small_movies):
        from src.models.content_based import ContentBasedFilter
        cbf = ContentBasedFilter(max_features=100)
        cbf.fit(small_movies)
        recs = cbf.recommend_for_item(item_id=1, n=3)
        assert isinstance(recs, list)

    def test_top_features_returns_terms(self, small_movies):
        from src.models.content_based import ContentBasedFilter
        cbf = ContentBasedFilter(max_features=100)
        cbf.fit(small_movies)
        features = cbf.top_features_for_item(item_id=1, n=5)
        assert isinstance(features, list)
        assert all(isinstance(t, str) and isinstance(s, float) for t, s in features)

    def test_recommend_personalised(self, small_movies, small_ratings):
        from src.models.content_based import ContentBasedFilter
        cbf = ContentBasedFilter(max_features=100)
        cbf.fit(small_movies)
        recs = cbf.recommend(user_id=1, ratings=small_ratings, n=3)
        assert isinstance(recs, list)

    def test_unfitted_raises(self):
        from src.models.content_based import ContentBasedFilter
        cbf = ContentBasedFilter()
        with pytest.raises(RuntimeError):
            cbf.recommend_for_item(1)


# ─────────────────────────────────────────────────────────────────────────────
# 4. Evaluation Metrics
# ─────────────────────────────────────────────────────────────────────────────
class TestMetrics:

    def test_rmse_perfect_prediction(self):
        from src.utils.metrics import rmse
        y = np.array([1.0, 2.0, 3.0])
        assert rmse(y, y) == pytest.approx(0.0)

    def test_mae_perfect_prediction(self):
        from src.utils.metrics import mae
        y = np.array([1.0, 2.0, 3.0])
        assert mae(y, y) == pytest.approx(0.0)

    def test_precision_at_k_all_relevant(self):
        from src.utils.metrics import precision_at_k
        recs     = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 4, 5}
        assert precision_at_k(recs, relevant, k=5) == pytest.approx(1.0)

    def test_precision_at_k_none_relevant(self):
        from src.utils.metrics import precision_at_k
        recs     = [1, 2, 3]
        relevant = {4, 5, 6}
        assert precision_at_k(recs, relevant, k=3) == pytest.approx(0.0)

    def test_recall_at_k(self):
        from src.utils.metrics import recall_at_k
        recs     = [1, 2, 3, 4, 5]
        relevant = {1, 2}
        assert recall_at_k(recs, relevant, k=5) == pytest.approx(1.0)
        assert recall_at_k(recs, relevant, k=1) == pytest.approx(0.5)

    def test_ndcg_at_k_perfect_ordering(self):
        from src.utils.metrics import ndcg_at_k
        recs     = [1, 2, 3]
        relevant = {1, 2, 3}
        assert ndcg_at_k(recs, relevant, k=3) == pytest.approx(1.0)

    def test_ndcg_at_k_empty(self):
        from src.utils.metrics import ndcg_at_k
        assert ndcg_at_k([], {1, 2}, k=5) == 0.0
        assert ndcg_at_k([1, 2, 3], set(), k=5) == 0.0

    def test_catalogue_coverage(self):
        from src.utils.metrics import catalogue_coverage
        all_recs = [[1, 2, 3], [4, 5, 6], [1, 2, 7]]
        coverage = catalogue_coverage(all_recs, catalogue_size=10)
        assert coverage == pytest.approx(0.7)  # 7 unique items out of 10

    def test_f1_at_k(self):
        from src.utils.metrics import f1_at_k
        recs     = [1, 2, 3, 4, 5]
        relevant = {1, 2, 3, 4, 5}
        assert f1_at_k(recs, relevant, k=5) == pytest.approx(1.0)


# ─────────────────────────────────────────────────────────────────────────────
# 5. Cache Utilities
# ─────────────────────────────────────────────────────────────────────────────
class TestLRUCache:

    def test_set_and_get(self):
        from src.utils.cache import LRUCache
        cache = LRUCache(max_size=5)
        cache.set("key1", {"value": 42})
        assert cache.get("key1") == {"value": 42}

    def test_miss_returns_none(self):
        from src.utils.cache import LRUCache
        cache = LRUCache(max_size=5)
        assert cache.get("nonexistent") is None

    def test_evicts_oldest_when_full(self):
        from src.utils.cache import LRUCache
        cache = LRUCache(max_size=3)
        cache.set("a", 1)
        cache.set("b", 2)
        cache.set("c", 3)
        cache.set("d", 4)  # should evict "a"
        assert cache.get("a") is None
        assert cache.get("d") == 4

    def test_delete(self):
        from src.utils.cache import LRUCache
        cache = LRUCache()
        cache.set("x", 99)
        cache.delete("x")
        assert cache.get("x") is None

    def test_size(self):
        from src.utils.cache import LRUCache
        cache = LRUCache()
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.size() == 2


# ─────────────────────────────────────────────────────────────────────────────
# 6. User Segmentation
# ─────────────────────────────────────────────────────────────────────────────
class TestUserSegmenter:

    def test_fit_assigns_all_users(self, small_ratings, small_movies):
        from src.models.user_segmentation import UserSegmenter
        seg = UserSegmenter(n_clusters=2, random_state=42)
        seg.fit(small_ratings, small_movies)
        user_ids = small_ratings["userId"].unique()
        assigned = seg.user_segments_["userId"].unique()
        assert set(user_ids).issubset(set(assigned))

    def test_predict_segment_known_user(self, small_ratings, small_movies):
        from src.models.user_segmentation import UserSegmenter
        seg = UserSegmenter(n_clusters=2, random_state=42)
        seg.fit(small_ratings, small_movies)
        segment = seg.predict_segment(user_id=1)
        assert segment in [0, 1]

    def test_predict_segment_unknown_user(self, small_ratings, small_movies):
        from src.models.user_segmentation import UserSegmenter
        seg = UserSegmenter(n_clusters=2, random_state=42)
        seg.fit(small_ratings, small_movies)
        assert seg.predict_segment(user_id=9999) == -1

    def test_segment_profiles_have_genre_columns(self, small_ratings, small_movies):
        from src.models.user_segmentation import UserSegmenter
        seg = UserSegmenter(n_clusters=2, random_state=42)
        seg.fit(small_ratings, small_movies)
        assert "mean_rating" in seg.segment_profiles_.columns
        assert "n_ratings" in seg.segment_profiles_.columns
