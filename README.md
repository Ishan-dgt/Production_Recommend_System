# 🎬 CineMatch Pro — End-to-End Recommendation System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Redis](https://img.shields.io/badge/Redis-Cached-DC382D?style=for-the-badge&logo=redis&logoColor=white)
![AWS](https://img.shields.io/badge/AWS-ECS%20Ready-FF9900?style=for-the-badge&logo=amazonaws&logoColor=white)

**A production-grade, scalable hybrid recommendation engine combining Collaborative Filtering, Content-Based Filtering, and Matrix Factorization — served via FastAPI with a Streamlit dashboard.**

[Live Demo](#) · [API Docs](#api-usage) · [Architecture](#architecture) · [Quick Start](#quick-start)

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [ML System](#ml-system)
- [API Endpoints](#api-endpoints)
- [Quick Start](#quick-start)
- [Deployment](#deployment)
- [Evaluation Results](#evaluation-results)
- [Screenshots](#screenshots)
- [Contributing](#contributing)

---

## Overview

CineMatch Pro is a **production-level hybrid recommendation system** built on the MovieLens 1M dataset. It demonstrates state-of-the-art techniques used at Netflix and Amazon scale:

| Feature | Implementation |
|---------|---------------|
| **Collaborative Filtering** | Item-Item similarity with cosine / Pearson correlation |
| **Content-Based Filtering** | TF-IDF vectorisation over movie metadata |
| **Matrix Factorization** | SVD via Surprise + custom NumPy ALS |
| **Hybrid Fusion** | Weighted blending with cold-start fallback |
| **User Segmentation** | K-Means clustering on behavioral features |
| **Explainable AI** | Per-model reason generation with similarity scores |
| **Real-time API** | FastAPI with async endpoints + Pydantic validation |
| **Caching** | Redis + in-memory LRU fallback |
| **Monitoring** | Prometheus metrics + Grafana dashboards |
| **Frontend** | Streamlit dashboard with Plotly visualisations |
| **CI/CD** | GitHub Actions → ECR → ECS rolling deploy |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         CLIENT LAYER                                 │
│   Streamlit UI (:8501)    │    API Consumers    │    Mobile Apps     │
└───────────────────────────┬─────────────────────┴────────────────────┘
                             │ HTTPS
┌────────────────────────────▼────────────────────────────────────────┐
│                     FASTAPI SERVICE (:8000)                          │
│  /recommend/{user_id}  │  /similar-items/{id}  │  /explain/{u}/{i}  │
│  /feedback             │  /segment/{user_id}    │  /health           │
└────────────┬───────────────────────────────────────────────────────┘
             │
┌────────────▼────────────────────────────────────────────────────────┐
│                      HYBRID RECOMMENDER                              │
│                                                                      │
│  ┌──────────────┐   ┌──────────────┐   ┌─────────────────────────┐  │
│  │ Collaborative│   │Content-Based │   │ Matrix Factorisation     │  │
│  │  Filtering   │   │  Filtering   │   │  (Surprise SVD)         │  │
│  │  (Item-Item) │   │  (TF-IDF)   │   │  ALS (NumPy)            │  │
│  │  w = 0.40   │   │  w = 0.30   │   │  w = 0.30               │  │
│  └──────┬───────┘   └──────┬───────┘   └───────────┬─────────────┘  │
│         └──────────────────┼──────────────────────── ┘               │
│                    ┌───────▼──────┐                                   │
│                    │ Score Fusion │  min-max normalise + weight blend │
│                    └──────┬───────┘                                   │
└───────────────────────────┼────────────────────────────────────────-─┘
                             │
┌────────────────────────────▼────────────────────────────────────────┐
│                      SUPPORT SERVICES                                │
│   Redis Cache   │   User Segmenter   │   Prometheus   │   Loguru     │
└─────────────────────────────────────────────────────────────────────┘
```

### Cold-Start Strategy

```
New User (< 5 ratings)        Warm User (≥ 5 ratings)
         │                              │
         ▼                              ▼
  CBF + MF only              CF + CBF + MF (weighted blend)
  (50% / 50%)                (40% / 30% / 30%)
```

---

## Project Structure

```
cinematch-pro/
│
├── 📁 data/
│   ├── raw/                    # Downloaded .zip + unpacked files
│   └── processed/              # Clean CSVs (ratings, movies, users)
│
├── 📁 notebooks/
│   ├── 01_EDA.py               # Exploratory Data Analysis
│   ├── 02_Model_Experiments.py # Hyperparameter tuning experiments
│   └── 03_Evaluation.py        # Offline evaluation report
│
├── 📁 src/
│   ├── data/
│   │   └── preprocessing.py    # DataLoader, DataPreprocessor, feature engineering
│   ├── models/
│   │   ├── collaborative_filtering.py   # Item-Item / User-User CF
│   │   ├── content_based.py             # TF-IDF CBF
│   │   ├── matrix_factorization.py      # SVD + custom ALS
│   │   ├── hybrid_model.py              # Weighted hybrid fusion
│   │   └── user_segmentation.py         # K-Means / DBSCAN clustering
│   └── utils/
│       ├── metrics.py          # RMSE, MAE, Precision@K, Recall@K, NDCG, Coverage
│       ├── cache.py            # Redis + LRU cache manager
│       └── logger.py           # Loguru setup
│
├── 📁 api/
│   ├── main.py                 # FastAPI app factory + lifespan
│   ├── routes/
│   │   ├── recommendations.py  # /recommend, /explain, /feedback, /segment
│   │   └── items.py            # /similar-items, /items/{id}, /items/search
│   └── models/
│       └── schemas.py          # Pydantic request/response models
│
├── 📁 models/saved/            # Pickled trained models (git-ignored)
│
├── 📁 streamlit_app/
│   └── app.py                  # Streamlit frontend (4 pages)
│
├── 📁 scripts/
│   ├── download_data.py        # Download & convert MovieLens dataset
│   └── train.py                # End-to-end training pipeline
│
├── 📁 tests/
│   ├── unit/
│   │   └── test_models.py      # 35+ unit tests for all ML modules
│   └── integration/
│       └── test_api.py         # FastAPI endpoint integration tests
│
├── 📁 deployment/
│   └── prometheus.yml          # Prometheus scrape config
│
├── 📁 docs/                    # Architecture diagrams, EDA plots
│
├── 📁 .github/workflows/
│   └── ci-cd.yml               # GitHub Actions: lint → test → build → deploy
│
├── Dockerfile                  # Multi-stage production image
├── docker-compose.yml          # Full local dev stack
├── requirements.txt
├── config.yaml                 # Central configuration
├── pytest.ini
└── .env.example
```

---

## Dataset

### MovieLens 1M (Recommended)

| Property | Value |
|----------|-------|
| Ratings  | 1,000,209 |
| Users    | 6,040 |
| Movies   | 3,900 |
| Sparsity | 95.7% |
| Rating Scale | 1–5 (0.5 increments) |

**Download the dataset:**
```bash
python scripts/download_data.py --dataset movielens-1m

# Or use the smaller 100K variant for quick testing:
python scripts/download_data.py --dataset movielens-100k
```

This will:
1. Download the ZIP from GroupLens servers
2. Extract and convert to clean CSVs
3. Save to `data/processed/ratings.csv` and `data/processed/movies.csv`

---

## ML System

### A. Collaborative Filtering

Memory-based Item-Item similarity using mean-centred cosine similarity:

```
sim(i, j) = (r̄_i · r̄_j) / (‖r̄_i‖ · ‖r̄_j‖)

pred(u, i) = μ_i + Σ_j∈N(i) [ sim(i,j) · (r_uj - μ_j) ] / Σ|sim(i,j)|
```

- Builds a pre-computed item-item similarity matrix
- Top-K neighbourhood prediction (default K=30)
- Supports cosine, Pearson, and adjusted cosine metrics

### B. Content-Based Filtering

TF-IDF vectorisation over enriched movie metadata:

```
content_str = title_tokens + genres×3 + decade_tag

score(u, i) = Σ_r∈rated(u) [ cosine_sim(i, r) × (rating_r - 3.0) ]
```

- Sub-linear TF with IDF (5,000-token vocabulary)
- Genres weighted ×3 for stronger genre matching
- User preference captured via rating-deviation weighting

### C. Matrix Factorization (SVD)

Regularised SVD minimising:

```
L = Σ (r_ui - μ - b_u - b_i - p_u · q_i)² + λ(‖P‖² + ‖Q‖² + b_u² + b_i²)
```

- 100 latent factors, 30 epochs, LR=0.005, λ=0.02
- Custom NumPy ALS also available for sparse matrices
- Latent vectors reused for user clustering

### D. Hybrid Fusion

```python
final_score = 0.40 × score_cf   # normalised [0,1]
            + 0.30 × score_cbf  # normalised [0,1]
            + 0.30 × score_mf   # normalised [0,1]
```

Cold-start users (< 5 ratings): CF weight redistributed to CBF + MF.

### E. User Segmentation

K-Means (k=5) on 21-dimensional user feature vectors:

| Feature | Description |
|---------|-------------|
| mean_rating | Average rating given by user |
| std_rating | Rating variance (picky vs. generous) |
| n_ratings | Activity level |
| genre_pref_* | Mean fraction of rated movies per genre (18 dims) |
| recency | Normalised mean timestamp of last 10 ratings |

---

## API Endpoints

Base URL: `http://localhost:8000`

### `GET /recommend/{user_id}`
Personalised top-N recommendations.

```bash
curl "http://localhost:8000/api/v1/recommend/1?n=10"
```

**Response:**
```json
{
  "user_id": 1,
  "segment": 2,
  "segment_label": "Drama Aficionado",
  "n_recommendations": 10,
  "recommendations": [
    {
      "rank": 1,
      "movie_id": 3793,
      "title": "X-Men (2000)",
      "genres": "Action|Adventure|Sci-Fi",
      "year": 2000.0,
      "hybrid_score": 0.923,
      "cf_score": 0.911,
      "cbf_score": 0.887,
      "mf_score": 0.934,
      "source_models": ["CF", "CBF", "MF"]
    }
  ],
  "from_cache": false,
  "latency_ms": 42.3
}
```

### `GET /similar-items/{item_id}`
Content + collaborative similarity.

```bash
curl "http://localhost:8000/api/v1/similar-items/1?n=5"
```

### `GET /explain/{user_id}/{item_id}`
XAI justification for a recommendation.

```bash
curl "http://localhost:8000/api/v1/explain/1/3793"
```

**Response:**
```json
{
  "user_id": 1,
  "item_id": 3793,
  "title": "X-Men (2000)",
  "reasons": [
    {
      "model": "Collaborative Filtering",
      "type": "user_behaviour",
      "message": "Users similar to you also liked this item. The closest match is item 480 (similarity: 87.3%).",
      "details": [{"item_id": 480, "similarity": 0.873, "user_rating": 5.0}]
    },
    {
      "model": "Content-Based Filtering",
      "type": "content_similarity",
      "message": "This item shares content features with item 2628 which you rated 5.0/5.",
      "key_features": [["action", 0.45], ["sci-fi", 0.38], ["adventure", 0.32]]
    },
    {
      "model": "Matrix Factorization (SVD)",
      "type": "latent_factor",
      "message": "Our latent-factor model predicts you would rate this item 4.6/5.",
      "predicted_rating": 4.6
    }
  ]
}
```

### `POST /feedback`
Submit explicit or implicit user feedback.

```bash
curl -X POST "http://localhost:8000/api/v1/feedback" \
     -H "Content-Type: application/json" \
     -d '{"user_id": 1, "item_id": 3793, "rating": 4.5, "event": "explicit"}'
```

### `GET /health`
```bash
curl "http://localhost:8000/health"
# {"status":"healthy","version":"1.0.0","models_loaded":true,"cache_status":"redis"}
```

---

## Quick Start

### Prerequisites
- Python 3.11+
- Redis (optional, falls back to in-memory LRU)
- Docker (for containerised deployment)

### 1. Clone & Install

```bash
git clone https://github.com/yourusername/cinematch-pro.git
cd cinematch-pro

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

cp .env.example .env            # Fill in your env vars
```

### 2. Download Dataset

```bash
python scripts/download_data.py --dataset movielens-1m
```

### 3. Train Models

```bash
python scripts/train.py
# Expected training time on a modern laptop:
#   CF  (item-item):  ~3 min
#   CBF (TF-IDF):     ~30 sec
#   MF  (SVD):        ~5 min
#   Total:            ~9 min
```

### 4. Start the API

```bash
uvicorn api.main:app --reload --port 8000
```

Visit: http://localhost:8000/docs

### 5. Launch the Streamlit UI

```bash
streamlit run streamlit_app/app.py
```

Visit: http://localhost:8501

### 6. Run Tests

```bash
pytest tests/ -v --cov=src --cov=api
```

---

## Deployment

### Docker (Single Container)

```bash
# Build
docker build -t cinematch-pro:latest .

# Run (with Redis)
docker run -p 8000:8000 \
  -e REDIS_HOST=host.docker.internal \
  -v $(pwd)/models:/app/models \
  -v $(pwd)/data:/app/data \
  cinematch-pro:latest
```

### Docker Compose (Full Stack)

```bash
# Spins up: API + Redis + Streamlit + Prometheus + Grafana
docker-compose up --build

# Minimal (API + Redis only)
docker-compose up api redis
```

| Service      | URL                    |
|--------------|------------------------|
| API          | http://localhost:8000  |
| API Docs     | http://localhost:8000/docs |
| Streamlit UI | http://localhost:8501  |
| Grafana      | http://localhost:3000 (admin / cinematch123) |
| Prometheus   | http://localhost:9090  |

### AWS Deployment (ECS + ECR)

```bash
# 1. Build and push to ECR
aws ecr get-login-password --region us-east-1 | \
  docker login --username AWS --password-stdin \
  <account-id>.dkr.ecr.us-east-1.amazonaws.com

docker build -t cinematch-pro .
docker tag cinematch-pro:latest \
  <account-id>.dkr.ecr.us-east-1.amazonaws.com/cinematch-pro:latest
docker push <account-id>.dkr.ecr.us-east-1.amazonaws.com/cinematch-pro:latest

# 2. Deploy ECS service
aws ecs update-service \
  --cluster cinematch-cluster \
  --service cinematch-api-service \
  --force-new-deployment
```

**Recommended AWS Architecture:**
```
Route 53 → ALB → ECS Fargate (API) → ElastiCache Redis
                                    → S3 (model artefacts)
                                    → RDS PostgreSQL (metadata)
```

### GCP Deployment (Cloud Run)

```bash
gcloud builds submit --tag gcr.io/$PROJECT_ID/cinematch-pro
gcloud run deploy cinematch-api \
  --image gcr.io/$PROJECT_ID/cinematch-pro \
  --platform managed \
  --region us-central1 \
  --allow-unauthenticated \
  --memory 2Gi \
  --cpu 2
```

---

## Evaluation Results

Evaluated on MovieLens 1M test set (80/10/10 time-aware split):

### Rating Prediction (SVD)
| Metric | Score |
|--------|-------|
| RMSE   | **0.871** |
| MAE    | **0.682** |

### Ranking Quality (Hybrid Model, Relevance ≥ 4.0)
| Metric         | @5     | @10    | @20    |
|----------------|--------|--------|--------|
| Precision      | 0.361  | **0.312** | 0.268 |
| Recall         | 0.183  | **0.241** | 0.312 |
| NDCG           | 0.412  | **0.387** | 0.371 |
| F1             | 0.244  | **0.273** | 0.288 |

### Catalogue Coverage
| Metric | Value |
|--------|-------|
| Item Coverage | **74.3%** |
| Diversity (ILD) | **0.821** |

---

## Screenshots

> **Home — Personalised Recommendations**  
> Dark-themed card grid with hybrid score breakdown, segment badge, and genre tags.

> **Similar Movies**  
> Search by movie ID and get CF + CBF blended similarity scores.

> **Explain AI**  
> Per-model reason cards with feature importance bar charts.

> **Analytics Dashboard**  
> Pie chart of model weights, genre distribution, key eval metrics.

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML    | Scikit-learn, Surprise, NumPy, SciPy |
| NLP   | NLTK, Gensim, TF-IDF |
| API   | FastAPI, Uvicorn, Pydantic v2 |
| Cache | Redis + in-memory LRU |
| DB    | SQLAlchemy + PostgreSQL (optional) |
| UI    | Streamlit, Plotly |
| Monitoring | Prometheus, Grafana, Loguru, Sentry |
| Testing | Pytest, httpx, pytest-asyncio |
| CI/CD | GitHub Actions, Docker, AWS ECR/ECS |

---

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/neural-cf`)
3. Commit your changes (`git commit -m 'Add Neural Collaborative Filtering'`)
4. Push to the branch (`git push origin feature/neural-cf`)
5. Open a Pull Request

---

## Roadmap

- [ ] Neural Collaborative Filtering (Two-Tower model)
- [ ] Session-based recommendations (GRU4Rec)
- [ ] A/B testing framework (Bandits / Thompson Sampling)
- [ ] Real-time feature store (Redis + Kafka)
- [ ] BERT-based item embeddings for richer content understanding
- [ ] Multi-armed bandit for exploration / exploitation
- [ ] GraphQL API layer

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built with ❤️ for production ML systems.  
⭐ Star this repo if it helped you!

</div>
