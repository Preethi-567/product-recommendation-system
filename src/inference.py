"""
inference.py
------------
Core inference engine for the recommendation system.
Handles: candidate generation → feature building → ranking → response
"""

import pickle
import numpy as np
import pandas as pd
import time
import os

# ── Feature columns must match exactly what we trained on ──────────────
FEATURE_COLS = [
    'user_review_count', 'user_avg_rating', 'user_rating_std',
    'user_min_rating', 'user_max_rating', 'user_days_active',
    'user_pct_positive', 'item_review_count', 'item_avg_rating',
    'item_rating_std', 'item_min_rating', 'item_max_rating',
    'item_pct_positive', 'item_popularity_rank',
    'user_item_rating_diff', 'item_reviews_vs_user_activity'
]


class RecommendationEngine:
    """
    End-to-end recommendation engine.
    Loads all artifacts once at startup, then serves requests fast.
    """

    def __init__(self, models_dir: str, data_dir: str):
        """
        Load all models and data into memory at startup.
        This is called ONCE when the API server starts.
        Fast inference comes from having everything pre-loaded.
        """
        print("⏳ Loading recommendation engine...")
        start = time.time()

        # ── Load LightGBM ranking model ─────────────────────────────
        with open(os.path.join(models_dir, "lightgbm_ranker.pkl"), "rb") as f:
            self.ranker = pickle.load(f)

        # ── Load collaborative filtering artifacts ───────────────────
        with open(os.path.join(models_dir, "cf_artifacts.pkl"), "rb") as f:
            cf = pickle.load(f)
            self.user_factors   = cf["user_factors"]    # (n_users, 50)
            self.item_factors   = cf["item_factors"]    # (n_items, 50)
            self.user_to_idx    = cf["user_to_idx"]
            self.item_to_idx    = cf["item_to_idx"]
            self.idx_to_item    = cf["idx_to_item"]

        # ── Load user interaction history ────────────────────────────
        with open(os.path.join(models_dir, "user_seen_items.pkl"), "rb") as f:
            self.user_seen_items = pickle.load(f)

        # ── Load feature tables as fast dict lookups ─────────────────
        user_feat_df = pd.read_csv(os.path.join(data_dir, "user_features.csv"))
        item_feat_df = pd.read_csv(os.path.join(data_dir, "item_features.csv"))

        # Convert to dict for O(1) lookup — critical for low latency
        self.user_feat_dict = user_feat_df.set_index("user_id").to_dict("index")
        self.item_feat_dict = item_feat_df.set_index("item_id").to_dict("index")

        # ── Load popularity table ─────────────────────────────────────
        self.item_popularity = pd.read_csv(
            os.path.join(data_dir, "item_popularity.csv")
        )

        elapsed = time.time() - start
        print(f"✅ Engine loaded in {elapsed:.2f}s")
        print(f"   👤 Known users : {len(self.user_feat_dict):,}")
        print(f"   📦 Known items : {len(self.item_feat_dict):,}")

    # ── Candidate Generation ──────────────────────────────────────────

    def _get_cf_candidates(self, user_id: str, n: int) -> list:
        """Personalized candidates via collaborative filtering."""
        if user_id not in self.user_to_idx:
            return []

        user_idx = self.user_to_idx[user_id]
        user_vec = self.user_factors[user_idx]

        # Score all items using dot product
        scores = self.item_factors.dot(user_vec)

        # Filter already-seen items
        seen = self.user_seen_items.get(user_id, set())
        seen_indices = {
            self.item_to_idx[i] for i in seen if i in self.item_to_idx
        }

        # Get top-N unseen items
        top_indices = np.argsort(scores)[::-1]
        candidates = []
        for idx in top_indices:
            if idx not in seen_indices:
                candidates.append(self.idx_to_item[idx])
            if len(candidates) >= n:
                break

        return candidates

    def _get_popularity_candidates(self, user_id: str, n: int) -> list:
        """Fallback: top popular items the user hasn't seen."""
        seen = self.user_seen_items.get(user_id, set())
        candidates = (
            self.item_popularity[
                ~self.item_popularity["item_id"].isin(seen)
            ]["item_id"]
            .head(n)
            .tolist()
        )
        return candidates

    # ── Feature Building ──────────────────────────────────────────────

    def _build_features(self, user_id: str, candidates: list) -> pd.DataFrame:
        """Build feature matrix for scoring candidates."""
        u_feat = self.user_feat_dict.get(user_id)
        if u_feat is None:
            return pd.DataFrame()

        rows = []
        for item_id in candidates:
            i_feat = self.item_feat_dict.get(item_id)
            if i_feat is None:
                continue

            row = {}
            for col in FEATURE_COLS:
                if col in u_feat:
                    row[col] = u_feat[col]
                elif col in i_feat:
                    row[col] = i_feat[col]
                else:
                    row[col] = 0.0

            # Interaction features
            row["user_item_rating_diff"] = (
                i_feat.get("item_avg_rating", 0) -
                u_feat.get("user_avg_rating", 0)
            )
            row["item_reviews_vs_user_activity"] = (
                i_feat.get("item_review_count", 0) /
                (u_feat.get("user_review_count", 1) + 1)
            )
            row["item_id"] = item_id
            rows.append(row)

        return pd.DataFrame(rows)

    # ── Main Recommend Function ───────────────────────────────────────

    def recommend(self, user_id: str, n_recommendations: int = 10,
                  n_candidates: int = 100) -> dict:
        """
        Full recommendation pipeline for one user.
        Returns ranked recommendations + timing breakdown.
        """
        timings = {}
        total_start = time.time()

        # Stage 1: Candidate Generation
        t0 = time.time()
        is_known_user = user_id in self.user_to_idx

        if is_known_user:
            candidates = self._get_cf_candidates(user_id, n_candidates)
            method = "collaborative_filtering"
        else:
            candidates = self._get_popularity_candidates(user_id, n_candidates)
            method = "popularity_fallback"

        timings["candidate_generation_ms"] = round((time.time() - t0) * 1000, 2)

        if not candidates:
            return {"error": "No candidates found", "user_id": user_id}

        # Stage 2: Feature Building
        t0 = time.time()
        feature_df = self._build_features(user_id, candidates)
        timings["feature_building_ms"] = round((time.time() - t0) * 1000, 2)

        if feature_df.empty:
            return {"error": "Could not build features", "user_id": user_id}

        # Stage 3: Ranking
        t0 = time.time()
        X = feature_df[FEATURE_COLS].values
        scores = self.ranker.predict(X)
        ranked_indices = np.argsort(scores)[::-1]
        ranked_items = feature_df["item_id"].values[ranked_indices].tolist()
        top_items = ranked_items[:n_recommendations]
        timings["ranking_ms"] = round((time.time() - t0) * 1000, 2)

        # Total latency
        timings["total_ms"] = round((time.time() - total_start) * 1000, 2)

        return {
            "user_id":         user_id,
            "method":          method,
            "is_known_user":   is_known_user,
            "n_candidates":    len(candidates),
            "recommendations": top_items,
            "n_returned":      len(top_items),
            "latency":         timings,
        }