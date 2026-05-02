"""
notebooks/01_EDA.py
====================
Exploratory Data Analysis for the MovieLens dataset.
Run as a Jupyter notebook or as a Python script.

Convert to .ipynb with:
    jupytext --to notebook notebooks/01_EDA.py
"""

# %% [markdown]
# # 🎬 CineMatch Pro — Exploratory Data Analysis
# **Dataset:** MovieLens 1M (1,000,209 ratings · 6,040 users · 3,900 movies)

# %% Setup
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

plt.style.use("dark_background")
PALETTE = ["#e50914", "#ff6b35", "#0f3460", "#533483", "#2ec4b6"]
sns.set_palette(PALETTE)

DATA_DIR = Path("../data/processed")

# %% [markdown]
# ## 1. Load Data

# %%
ratings = pd.read_csv(DATA_DIR / "ratings.csv")
movies  = pd.read_csv(DATA_DIR / "movies.csv")

print("Ratings shape:", ratings.shape)
print("Movies shape :", movies.shape)
ratings.head()

# %% [markdown]
# ## 2. Dataset Overview

# %%
print("=" * 50)
print("📊 DATASET STATISTICS")
print("=" * 50)
print(f"Total ratings  : {len(ratings):,}")
print(f"Unique users   : {ratings['userId'].nunique():,}")
print(f"Unique movies  : {ratings['movieId'].nunique():,}")
print(f"Rating range   : {ratings['rating'].min()} – {ratings['rating'].max()}")
print(f"Mean rating    : {ratings['rating'].mean():.4f}")
print(f"Median rating  : {ratings['rating'].median():.1f}")
sparsity = 1 - len(ratings) / (ratings['userId'].nunique() * ratings['movieId'].nunique())
print(f"Matrix sparsity: {sparsity:.4%}")

# %% [markdown]
# ## 3. Rating Distribution

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Rating counts per value
rating_counts = ratings["rating"].value_counts().sort_index()
axes[0].bar(rating_counts.index, rating_counts.values, color=PALETTE[0], alpha=0.85, width=0.4)
axes[0].set_title("Rating Distribution", fontsize=14, fontweight="bold")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Count")
for bar, val in zip(axes[0].patches, rating_counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                 f"{val/1000:.0f}K", ha="center", fontsize=9)

# CDF
sorted_ratings = np.sort(ratings["rating"])
cdf = np.arange(1, len(sorted_ratings)+1) / len(sorted_ratings)
axes[1].plot(sorted_ratings, cdf, color=PALETTE[1], linewidth=2)
axes[1].set_title("Cumulative Distribution of Ratings", fontsize=14, fontweight="bold")
axes[1].set_xlabel("Rating")
axes[1].set_ylabel("CDF")
axes[1].yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1))
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("../docs/eda_rating_distribution.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 4. User Activity Analysis

# %%
user_activity = ratings.groupby("userId")["rating"].agg(["count", "mean", "std"]).reset_index()
user_activity.columns = ["userId", "n_ratings", "mean_rating", "std_rating"]

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Ratings per user distribution (log scale)
axes[0].hist(user_activity["n_ratings"], bins=80, color=PALETTE[0], alpha=0.8, edgecolor="none")
axes[0].set_yscale("log")
axes[0].set_title("Ratings per User (log scale)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Ratings")
axes[0].set_ylabel("Number of Users")

# Mean rating per user
axes[1].hist(user_activity["mean_rating"], bins=50, color=PALETTE[1], alpha=0.8, edgecolor="none")
axes[1].axvline(user_activity["mean_rating"].mean(), color="white", linestyle="--", linewidth=2,
                label=f"Mean={user_activity['mean_rating'].mean():.2f}")
axes[1].set_title("Mean Rating per User", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Mean Rating")
axes[1].legend()

# Activity power-law: top X% users account for Y% of ratings
user_activity_sorted = user_activity.sort_values("n_ratings", ascending=False)
user_pct   = np.arange(1, len(user_activity_sorted)+1) / len(user_activity_sorted) * 100
rating_cum = user_activity_sorted["n_ratings"].cumsum() / user_activity_sorted["n_ratings"].sum() * 100
axes[2].plot(user_pct, rating_cum, color=PALETTE[2], linewidth=2)
axes[2].axvline(20, color=PALETTE[0], linestyle="--", alpha=0.8, label="Top 20% users")
axes[2].axhline(rating_cum.iloc[int(len(rating_cum)*0.2)], color=PALETTE[0], linestyle="--", alpha=0.8)
axes[2].set_title("User Activity Power Law", fontsize=12, fontweight="bold")
axes[2].set_xlabel("% of Users")
axes[2].set_ylabel("% of Ratings")
axes[2].legend()
axes[2].grid(alpha=0.3)

plt.tight_layout()
plt.savefig("../docs/eda_user_activity.png", dpi=150, bbox_inches="tight")
plt.show()

top20_pct = rating_cum.iloc[int(len(rating_cum)*0.2)]
print(f"Top 20% most active users account for {top20_pct:.1f}% of all ratings")

# %% [markdown]
# ## 5. Movie Popularity Analysis

# %%
movie_popularity = (
    ratings.groupby("movieId")["rating"]
    .agg(["count", "mean"])
    .rename(columns={"count": "n_ratings", "mean": "avg_rating"})
    .reset_index()
)
movie_popularity = movie_popularity.merge(movies[["movieId", "title"]], on="movieId", how="left")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Long-tail distribution
axes[0].hist(movie_popularity["n_ratings"], bins=100, color=PALETTE[0], alpha=0.8)
axes[0].set_yscale("log")
axes[0].set_title("Movie Rating Counts (Long Tail)", fontsize=12, fontweight="bold")
axes[0].set_xlabel("Number of Ratings")
axes[0].set_ylabel("Number of Movies (log)")

# Rating count vs. average rating scatter
axes[1].scatter(
    movie_popularity["n_ratings"],
    movie_popularity["avg_rating"],
    alpha=0.3, s=15, color=PALETTE[1]
)
axes[1].set_xscale("log")
axes[1].set_title("Popularity vs. Average Rating", fontsize=12, fontweight="bold")
axes[1].set_xlabel("Number of Ratings (log)")
axes[1].set_ylabel("Average Rating")
axes[1].grid(alpha=0.2)

plt.tight_layout()
plt.savefig("../docs/eda_movie_popularity.png", dpi=150, bbox_inches="tight")
plt.show()

print("\n🏆 Top 10 Most Rated Movies:")
print(movie_popularity.nlargest(10, "n_ratings")[["title", "n_ratings", "avg_rating"]].to_string(index=False))

# %% [markdown]
# ## 6. Genre Analysis

# %%
# Explode genres
movies_exp = movies.copy()
movies_exp["genre_list"] = movies_exp["genres"].str.split("|")
movies_exploded = movies_exp.explode("genre_list")
movies_exploded = movies_exploded[movies_exploded["genre_list"] != "(no genres listed)"]

genre_counts = movies_exploded["genre_list"].value_counts()

fig = px.bar(
    x=genre_counts.values,
    y=genre_counts.index,
    orientation="h",
    color=genre_counts.values,
    color_continuous_scale=["#0f3460", "#e50914"],
    title="Movie Count by Genre",
    labels={"x": "Number of Movies", "y": "Genre"},
)
fig.update_layout(
    height=500,
    paper_bgcolor="#0d0d0d", plot_bgcolor="#0d0d0d",
    font=dict(color="#f1f5f9"),
    coloraxis_showscale=False,
)
fig.show()

# Genre ratings heatmap
genre_movie_ids = movies_exploded[["movieId", "genre_list"]]
genre_ratings   = ratings.merge(genre_movie_ids, on="movieId", how="left")
genre_stats = genre_ratings.groupby("genre_list")["rating"].agg(["mean", "count", "std"])
print("\n📊 Rating Statistics by Genre:")
print(genre_stats.sort_values("mean", ascending=False).round(3).to_string())

# %% [markdown]
# ## 7. Temporal Analysis

# %%
ratings["datetime"] = pd.to_datetime(ratings["timestamp"], unit="s")
ratings["year"]     = ratings["datetime"].dt.year
ratings["month"]    = ratings["datetime"].dt.month

monthly = ratings.groupby(["year", "month"]).agg(
    n_ratings=("rating", "count"),
    avg_rating=("rating", "mean"),
).reset_index()
monthly["period"] = pd.to_datetime(monthly[["year", "month"]].assign(day=1))

fig, ax1 = plt.subplots(figsize=(14, 5))
ax2 = ax1.twinx()

ax1.fill_between(monthly["period"], monthly["n_ratings"],
                 alpha=0.4, color=PALETTE[0], label="Rating Volume")
ax1.plot(monthly["period"], monthly["n_ratings"], color=PALETTE[0], linewidth=1.5)
ax2.plot(monthly["period"], monthly["avg_rating"], color=PALETTE[1],
         linewidth=2, linestyle="--", label="Avg Rating")

ax1.set_ylabel("Number of Ratings", color=PALETTE[0])
ax2.set_ylabel("Average Rating", color=PALETTE[1])
ax1.set_title("Rating Activity Over Time", fontsize=14, fontweight="bold")
ax1.set_xlabel("Date")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")
plt.tight_layout()
plt.savefig("../docs/eda_temporal.png", dpi=150, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 8. Sparsity Visualisation (Sample)

# %%
SAMPLE_USERS  = 100
SAMPLE_MOVIES = 150

sample_users  = ratings["userId"].unique()[:SAMPLE_USERS]
sample_movies = ratings["movieId"].value_counts().head(SAMPLE_MOVIES).index

sample = ratings[
    ratings["userId"].isin(sample_users) &
    ratings["movieId"].isin(sample_movies)
].pivot_table(index="userId", columns="movieId", values="rating", fill_value=0)

fig, ax = plt.subplots(figsize=(14, 6))
im = ax.imshow(sample.values > 0, cmap="Reds", aspect="auto")
ax.set_title(
    f"User-Item Interaction Matrix ({SAMPLE_USERS} users × {SAMPLE_MOVIES} items)\n"
    "Red = rated, Black = unrated",
    fontsize=12, fontweight="bold",
)
ax.set_xlabel("Movie (sorted by popularity)")
ax.set_ylabel("User ID")
plt.tight_layout()
plt.savefig("../docs/eda_sparsity.png", dpi=150, bbox_inches="tight")
plt.show()

density = (sample.values > 0).mean()
print(f"Sample matrix density: {density:.2%}")

# %% [markdown]
# ## 9. Key Insights Summary

# %%
insights = {
    "Total ratings": f"{len(ratings):,}",
    "Unique users": f"{ratings['userId'].nunique():,}",
    "Unique movies": f"{ratings['movieId'].nunique():,}",
    "Matrix sparsity": f"{sparsity:.2%}",
    "Mean rating": f"{ratings['rating'].mean():.2f}",
    "Most common rating": f"{ratings['rating'].mode()[0]}",
    "Top 20% users coverage": f"{top20_pct:.1f}% of ratings",
    "Most popular genre": genre_counts.index[0],
}

print("\n" + "="*50)
print("💡 KEY INSIGHTS")
print("="*50)
for k, v in insights.items():
    print(f"  {k:<30} {v}")
