"""
streamlit_app/app.py
=====================
CineMatch Pro — Streamlit Frontend Dashboard

Features:
  - Browse personalised recommendations
  - Explore similar movies
  - View explainability reasons
  - User segment overview
  - Live API integration (or demo mode)
"""

import os
import time
import random
import requests
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

# ── Config ─────────────────────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
DEMO_MODE = os.getenv("DEMO_MODE", "false").lower() == "true"

st.set_page_config(
    page_title  = "CineMatch Pro",
    page_icon   = "🎬",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── CSS ─────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Space Grotesk', sans-serif; }

.main-title {
    font-size: 2.6rem;
    font-weight: 700;
    background: linear-gradient(135deg, #e50914, #ff6b35);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.2rem;
}

.rec-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 16px;
    margin-bottom: 12px;
    transition: transform 0.2s;
}
.rec-card:hover { transform: translateY(-2px); border-color: #e50914; }

.rank-badge {
    background: #e50914;
    color: white;
    font-weight: 700;
    border-radius: 50%;
    width: 28px;
    height: 28px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 0.8rem;
}

.score-bar {
    height: 6px;
    border-radius: 3px;
    background: linear-gradient(90deg, #e50914, #ff6b35);
}

.genre-tag {
    background: #0f3460;
    color: #e2e8f0;
    border-radius: 12px;
    padding: 2px 10px;
    font-size: 0.75rem;
    margin-right: 4px;
    display: inline-block;
}

.metric-card {
    background: #1a1a2e;
    border-left: 4px solid #e50914;
    border-radius: 8px;
    padding: 12px 16px;
}

.explanation-box {
    background: #0d1b2a;
    border: 1px solid #1e3a5f;
    border-radius: 8px;
    padding: 14px;
    margin-top: 8px;
}
</style>
""", unsafe_allow_html=True)


# ── API Helpers ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=300)
def fetch_recommendations(user_id: int, n: int = 10):
    if DEMO_MODE:
        return _demo_recommendations(user_id, n)
    try:
        r = requests.get(f"{API_BASE}/api/v1/recommend/{user_id}?n={n}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        st.error(f"API Error: {e}")
        return _demo_recommendations(user_id, n)


@st.cache_data(ttl=300)
def fetch_similar_items(item_id: int, n: int = 8):
    if DEMO_MODE:
        return _demo_similar(item_id, n)
    try:
        r = requests.get(f"{API_BASE}/api/v1/similar-items/{item_id}?n={n}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return _demo_similar(item_id, n)


@st.cache_data(ttl=300)
def fetch_explanation(user_id: int, item_id: int):
    if DEMO_MODE:
        return _demo_explanation(user_id, item_id)
    try:
        r = requests.get(f"{API_BASE}/api/v1/explain/{user_id}/{item_id}", timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception:
        return _demo_explanation(user_id, item_id)


@st.cache_data(ttl=60)
def fetch_health():
    try:
        r = requests.get(f"{API_BASE}/health", timeout=5)
        return r.json() if r.status_code == 200 else None
    except Exception:
        return None


# ── Demo Data ──────────────────────────────────────────────────────────────────
DEMO_MOVIES = [
    {"id": 1, "title": "The Shawshank Redemption",  "genres": "Drama", "year": 1994},
    {"id": 2, "title": "The Dark Knight",            "genres": "Action|Crime|Drama", "year": 2008},
    {"id": 3, "title": "Inception",                  "genres": "Action|Adventure|Sci-Fi", "year": 2010},
    {"id": 4, "title": "Pulp Fiction",               "genres": "Crime|Drama", "year": 1994},
    {"id": 5, "title": "Forrest Gump",               "genres": "Drama|Romance", "year": 1994},
    {"id": 6, "title": "The Matrix",                 "genres": "Action|Sci-Fi", "year": 1999},
    {"id": 7, "title": "Schindler's List",           "genres": "Biography|Drama|History", "year": 1993},
    {"id": 8, "title": "Interstellar",               "genres": "Adventure|Drama|Sci-Fi", "year": 2014},
    {"id": 9, "title": "Goodfellas",                 "genres": "Biography|Crime|Drama", "year": 1990},
    {"id": 10, "title": "The Silence of the Lambs",  "genres": "Crime|Drama|Thriller", "year": 1991},
]


def _demo_recommendations(user_id: int, n: int):
    random.seed(user_id)
    shuffled = random.sample(DEMO_MOVIES, min(n, len(DEMO_MOVIES)))
    return {
        "user_id": user_id,
        "segment": user_id % 5,
        "segment_label": ["Casual Viewer","Action Fan","Drama Lover","Comedy Fan","Cinephile"][user_id % 5],
        "n_recommendations": len(shuffled),
        "recommendations": [
            {
                "rank": i + 1,
                "movie_id": m["id"],
                "title": m["title"],
                "genres": m["genres"],
                "year": float(m["year"]),
                "hybrid_score": round(0.95 - i * 0.04, 3),
                "cf_score":     round(0.90 - i * 0.05, 3),
                "cbf_score":    round(0.85 - i * 0.03, 3),
                "mf_score":     round(0.88 - i * 0.04, 3),
                "source_models": ["CF", "CBF", "MF"],
            }
            for i, m in enumerate(shuffled)
        ],
    }


def _demo_similar(item_id: int, n: int):
    random.seed(item_id + 100)
    others = [m for m in DEMO_MOVIES if m["id"] != item_id]
    shuffled = random.sample(others, min(n, len(others)))
    src = next((m for m in DEMO_MOVIES if m["id"] == item_id), DEMO_MOVIES[0])
    return {
        "item_id": item_id,
        "item_title": src["title"],
        "n_results": len(shuffled),
        "similar_items": [
            {
                "rank": i + 1,
                "movie_id": m["id"],
                "title": m["title"],
                "genres": m["genres"],
                "combined_score": round(0.92 - i * 0.05, 3),
                "cf_sim":  round(0.88 - i * 0.06, 3),
                "cbf_sim": round(0.85 - i * 0.04, 3),
            }
            for i, m in enumerate(shuffled)
        ],
    }


def _demo_explanation(user_id: int, item_id: int):
    movie = next((m for m in DEMO_MOVIES if m["id"] == item_id), DEMO_MOVIES[0])
    return {
        "user_id": user_id,
        "item_id": item_id,
        "title":   movie["title"],
        "reasons": [
            {
                "model": "Collaborative Filtering",
                "type": "user_behaviour",
                "message": "Users with similar taste profiles have rated this movie highly.",
                "details": [{"item_id": 3, "similarity": 0.87, "user_rating": 5.0}],
            },
            {
                "model": "Content-Based Filtering",
                "type": "content_similarity",
                "message": "This shares genre and era characteristics with movies you loved.",
                "key_features": [("drama", 0.45), ("1994", 0.38), ("thriller", 0.32)],
                "details": [{"item_id": 5, "similarity": 0.79, "user_rating": 4.5}],
            },
            {
                "model": "Matrix Factorization (SVD)",
                "type": "latent_factor",
                "message": "Our SVD model predicts you'd rate this 4.6/5.",
                "predicted_rating": 4.6,
            },
        ],
    }


# ── Render Helpers ─────────────────────────────────────────────────────────────
def render_rec_card(rec: dict):
    score_pct  = int(rec["hybrid_score"] * 100)
    genres     = rec.get("genres", "") or ""
    genre_tags = "".join(
        f'<span class="genre-tag">{g.strip()}</span>'
        for g in genres.split("|") if g.strip()
    )
    year_str = f" · {int(rec['year'])}" if rec.get("year") else ""

    st.markdown(f"""
    <div class="rec-card">
        <div style="display:flex; align-items:center; gap:12px; margin-bottom:8px;">
            <div class="rank-badge">#{rec['rank']}</div>
            <div>
                <div style="font-weight:700; font-size:1.05rem; color:#f1f5f9;">
                    {rec.get('title', f"Movie #{rec['movie_id']}")}
                </div>
                <div style="color:#94a3b8; font-size:0.8rem;">{year_str.strip(' ·')}{year_str}</div>
            </div>
            <div style="margin-left:auto; text-align:right;">
                <div style="font-size:1.3rem; font-weight:700; color:#e50914;">{score_pct}%</div>
                <div style="font-size:0.72rem; color:#64748b;">match</div>
            </div>
        </div>
        <div style="margin-bottom:8px;">{genre_tags}</div>
        <div class="score-bar" style="width:{score_pct}%;"></div>
    </div>
    """, unsafe_allow_html=True)


def render_score_breakdown(rec: dict):
    models = ["CF", "CBF", "MF"]
    scores = [rec["cf_score"], rec["cbf_score"], rec["mf_score"]]
    colors = ["#e50914", "#ff6b35", "#0f3460"]

    fig = go.Figure(go.Bar(
        x=[s * 100 for s in scores],
        y=models,
        orientation="h",
        marker_color=colors,
        text=[f"{s*100:.1f}%" for s in scores],
        textposition="outside",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#f1f5f9"),
        height=160,
        margin=dict(l=0, r=40, t=0, b=0),
        xaxis=dict(range=[0, 110], showgrid=False, visible=False),
        yaxis=dict(showgrid=False),
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN APP
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Sidebar ───────────────────────────────────────────────────────────────
    with st.sidebar:
        st.markdown('<div class="main-title">🎬 CineMatch</div>', unsafe_allow_html=True)
        st.markdown("**End-to-End Hybrid Recommender**")
        st.divider()

        page = st.selectbox(
            "📌 Navigation",
            ["🏠 Home — Recommendations", "🔗 Similar Movies", "🧠 Explain AI", "📊 Analytics"],
        )
        st.divider()

        user_id = st.number_input("👤 User ID", min_value=1, max_value=6040, value=1, step=1)
        n_recs  = st.slider("Number of Recommendations", 5, 20, 10)

        health = fetch_health()
        if health:
            st.success(f"🟢 API Online  |  Models: {'✅' if health.get('models_loaded') else '❌'}")
        else:
            st.warning("🟡 Demo Mode (API offline)")

        st.caption(f"API: `{API_BASE}`")

    # ── Pages ─────────────────────────────────────────────────────────────────
    if page == "🏠 Home — Recommendations":
        _page_recommendations(user_id, n_recs)
    elif page == "🔗 Similar Movies":
        _page_similar_items()
    elif page == "🧠 Explain AI":
        _page_explain(user_id)
    elif page == "📊 Analytics":
        _page_analytics(user_id)


def _page_recommendations(user_id: int, n_recs: int):
    st.markdown(f'<div class="main-title">Your Top Picks</div>', unsafe_allow_html=True)
    st.caption(f"Hybrid recommendations for User #{user_id}")

    with st.spinner("Generating personalised recommendations…"):
        data = fetch_recommendations(user_id, n_recs)

    if not data:
        st.error("Could not fetch recommendations.")
        return

    # Segment badge
    seg_label = data.get("segment_label", "Unknown")
    seg_id    = data.get("segment", -1)
    col1, col2, col3 = st.columns(3)
    col1.metric("User Segment",    seg_label)
    col2.metric("Recommendations", data["n_recommendations"])
    col3.metric("Top Match Score", f"{int(data['recommendations'][0]['hybrid_score']*100)}%")

    st.divider()

    # Display
    left, right = st.columns([3, 2])
    with left:
        st.subheader("📋 Recommended Movies")
        for rec in data["recommendations"]:
            render_rec_card(rec)

    with right:
        st.subheader("🎯 Score Breakdown")
        selected = st.selectbox(
            "Select a movie:",
            options=range(len(data["recommendations"])),
            format_func=lambda i: data["recommendations"][i].get("title", f"Movie {i+1}"),
        )
        rec = data["recommendations"][selected]
        st.markdown(f"**{rec.get('title', '')}** — Model contributions:")
        render_score_breakdown(rec)
        st.caption(f"Contributing models: {', '.join(rec['source_models'])}")


def _page_similar_items():
    st.markdown('<div class="main-title">Similar Movies</div>', unsafe_allow_html=True)

    item_id = st.number_input("🎬 Movie ID", min_value=1, max_value=3952, value=1)
    n_sims  = st.slider("Number of similar movies", 3, 20, 8)

    if st.button("🔍 Find Similar Movies"):
        with st.spinner("Computing similarity…"):
            data = fetch_similar_items(item_id, n_sims)

        if data and data.get("similar_items"):
            st.success(f"Movies similar to: **{data.get('item_title', f'Movie #{item_id}')}**")
            for item in data["similar_items"]:
                cols = st.columns([1, 5, 2])
                cols[0].markdown(f"**#{item['rank']}**")
                cols[1].markdown(f"**{item.get('title', f'Movie #{item[\"movie_id\"]}')}**  \n{item.get('genres','')}")
                cols[2].metric("Score", f"{item['combined_score']*100:.0f}%")
        else:
            st.warning("No similar items found for this movie ID.")


def _page_explain(user_id: int):
    st.markdown('<div class="main-title">Why This Movie?</div>', unsafe_allow_html=True)
    st.caption("Explainable AI — understand every recommendation")

    item_id = st.number_input("🎬 Movie ID to Explain", min_value=1, max_value=3952, value=2)

    if st.button("🧠 Explain Recommendation"):
        with st.spinner("Generating explanation…"):
            exp = fetch_explanation(user_id, item_id)

        st.subheader(f"Why **{exp.get('title', f'Movie #{item_id}')}** for User #{user_id}?")

        for reason in exp.get("reasons", []):
            with st.expander(f"📌 {reason['model']} — {reason['type'].replace('_', ' ').title()}"):
                st.info(reason["message"])
                if reason.get("details"):
                    df = pd.DataFrame(reason["details"])
                    st.dataframe(df, use_container_width=True)
                if reason.get("key_features"):
                    feats = reason["key_features"]
                    if feats:
                        st.caption("Top content features:")
                        fig = px.bar(
                            x=[f[1] for f in feats[:5]],
                            y=[f[0] for f in feats[:5]],
                            orientation="h",
                            color_discrete_sequence=["#e50914"],
                        )
                        fig.update_layout(
                            height=200, paper_bgcolor="rgba(0,0,0,0)",
                            plot_bgcolor="rgba(0,0,0,0)",
                            font=dict(color="#f1f5f9"),
                            margin=dict(l=0, r=10, t=10, b=0),
                            xaxis=dict(showgrid=False), yaxis=dict(showgrid=False),
                        )
                        st.plotly_chart(fig, use_container_width=True)


def _page_analytics(user_id: int):
    st.markdown('<div class="main-title">Analytics Dashboard</div>', unsafe_allow_html=True)

    # Simulate model performance metrics
    metrics = {
        "RMSE": 0.871, "MAE": 0.682,
        "Precision@10": 0.312, "Recall@10": 0.241,
        "NDCG@10": 0.387, "Coverage": 0.743,
    }

    cols = st.columns(3)
    for i, (k, v) in enumerate(metrics.items()):
        cols[i % 3].metric(k, f"{v:.3f}")

    st.divider()
    st.subheader("📊 Model Weight Distribution")
    fig = go.Figure(go.Pie(
        labels=["Collaborative\nFiltering", "Content-Based\nFiltering", "Matrix\nFactorization"],
        values=[40, 30, 30],
        hole=0.4,
        marker_colors=["#e50914", "#ff6b35", "#0f3460"],
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#f1f5f9"),
        height=300, showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("📈 Genre Distribution in Top Recommendations")
    data = fetch_recommendations(user_id, 10)
    if data:
        genre_counts: dict = {}
        for rec in data["recommendations"]:
            for g in (rec.get("genres") or "").split("|"):
                if g.strip():
                    genre_counts[g.strip()] = genre_counts.get(g.strip(), 0) + 1

        if genre_counts:
            fig2 = px.bar(
                x=list(genre_counts.keys()),
                y=list(genre_counts.values()),
                color=list(genre_counts.values()),
                color_continuous_scale=["#0f3460", "#e50914"],
                labels={"x": "Genre", "y": "Count"},
            )
            fig2.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#f1f5f9"), height=300,
                showlegend=False, coloraxis_showscale=False,
            )
            st.plotly_chart(fig2, use_container_width=True)


if __name__ == "__main__":
    main()
