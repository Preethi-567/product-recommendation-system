"""
main.py
-------
FastAPI application for the recommendation system.
Run with: uvicorn api.main:app --reload
"""

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import JSONResponse
import time
import os
import sys

# Add project root to path so we can import from src/
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.inference import RecommendationEngine

# ── Paths ──────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR   = os.path.join(BASE_DIR, "data", "processed")

# ── Create FastAPI app ─────────────────────────────────────────────────
app = FastAPI(
    title       = "Product Recommendation API",
    description = "Personalized product ranking using LightGBM Learning-to-Rank",
    version     = "1.0.0"
)

# ── Load engine ONCE at startup ────────────────────────────────────────
# This runs when the server starts — NOT on every request
# This is the key to low-latency inference
print("🚀 Starting Recommendation API...")
engine = RecommendationEngine(
    models_dir = MODELS_DIR,
    data_dir   = DATA_DIR
)
print("✅ API Ready!")


# ── Routes ─────────────────────────────────────────────────────────────

@app.get("/")
def root():
    """Health check endpoint."""
    return {
        "status":  "running",
        "service": "Product Recommendation API",
        "version": "1.0.0"
    }


@app.get("/recommend")
def get_recommendations(
    user_id: str = Query(..., description="User ID to get recommendations for"),
    n:       int = Query(10,  description="Number of recommendations to return",
                         ge=1, le=50)
):
    """
    Get personalized product recommendations for a user.

    - **user_id**: The user's ID (from Amazon dataset)
    - **n**: How many recommendations to return (1–50)

    Returns ranked list of item IDs with latency breakdown.
    """
    if not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id cannot be empty")

    result = engine.recommend(
        user_id          = user_id.strip(),
        n_recommendations = n,
        n_candidates     = 100
    )

    if "error" in result:
        raise HTTPException(status_code=404, detail=result["error"])

    return JSONResponse(content=result)


@app.get("/item/{item_id}")
def get_item_info(item_id: str):
    """
    Get feature information about a specific item.
    Useful for understanding what the model knows about an item.
    """
    item_info = engine.item_feat_dict.get(item_id)
    if item_info is None:
        raise HTTPException(
            status_code=404,
            detail=f"Item '{item_id}' not found in our catalog"
        )
    return {"item_id": item_id, "features": item_info}


@app.get("/user/{user_id}")
def get_user_info(user_id: str):
    """
    Get feature information about a specific user.
    """
    user_info = engine.user_feat_dict.get(user_id)
    if user_info is None:
        return {
            "user_id":    user_id,
            "status":     "unknown_user",
            "message":    "User not in training data — will use popularity fallback"
        }
    return {
        "user_id":   user_id,
        "status":    "known_user",
        "features":  user_info
    }


@app.get("/health")
def health_check():
    """Detailed health check with system stats."""
    return {
        "status":      "healthy",
        "known_users": len(engine.user_feat_dict),
        "known_items": len(engine.item_feat_dict),
        "model_type":  "LightGBM LambdaRank",
    }

    # python -c import pandas as pd; df = pd.read_csv('data/processed/user_features.csv'); print(df['user_id'].head(10).tolist())"