# 🛍️ Personalized Product Ranking & Recommendation System

A production-grade, end-to-end recommendation system built with 
real Amazon Electronics review data, featuring a two-stage 
retrieval + ranking pipeline and a live REST API.

---

## 🎯 Project Overview

This project replicates the core architecture used by Amazon, 
Netflix, and YouTube for personalized recommendations:

**Stage 1 — Candidate Generation** (fast, rough filter)
- Collaborative Filtering via Matrix Factorization (SVD)
- Popularity-based fallback for new/unknown users

**Stage 2 — Learning-to-Rank** (precise, personalized ranking)
- LightGBM LambdaRank model
- 16 engineered features (user, item, interaction signals)
- Optimized for NDCG@K metric

**Stage 3 — Real-Time Inference API**
- FastAPI REST endpoint
- ~40ms end-to-end latency
- Automatic Swagger documentation

---

## 📊 Dataset

| Property | Value |
|---|---|
| Source | Amazon Reviews 2018 (Electronics) |
| Total interactions | 1,689,188 |
| Unique users | 192,403 |
| Unique items | 63,001 |
| Sparsity | 99.99% |
| Time range | 1999 – 2014 |

---

## 🏗️ Project Structure
```
recommendation_system/
│
├── data/
│   └── processed/          ← cleaned feature files
│
├── src/
│   └── inference.py        ← core recommendation engine
│
├── api/
│   └── main.py             ← FastAPI application
│
├── models/                 ← trained model artifacts
├── results/                ← evaluation metrics
├── notebooks/              ← Colab exploration notebooks
├── requirements.txt
└── README.md
```

---

## ⚙️ How to Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/recommendation_system.git
cd recommendation_system
```

### 2. Create virtual environment (Python 3.10)
```bash
py -3.10 -m venv venv
.\venv\Scripts\activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Download model artifacts
Download from Google Drive and place in `models/` and `data/processed/`
(see Data section below)

### 5. Start the API
```bash
uvicorn api.main:app --reload
```

### 6. Open interactive docs
```
http://127.0.0.1:8000/docs
```

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/recommend` | GET | Get personalized recommendations |
| `/user/{user_id}` | GET | Get user feature profile |
| `/item/{item_id}` | GET | Get item feature profile |
| `/health` | GET | System health check |
| `/docs` | GET | Interactive Swagger UI |

### Example Request
```bash
curl "http://127.0.0.1:8000/recommend?user_id=A005721627VX5W2COKKK2&n=10"
```

### Example Response
```json
{
  "user_id": "A005721627VX5W2COKKK2",
  "method": "collaborative_filtering",
  "is_known_user": true,
  "n_candidates": 100,
  "recommendations": [
    "B005AIJ6J8", "B00AHNE1DW", "B001MQ3CCO",
    "B00AI5OZJ4", "B0089PNHGM", "B008I653SC",
    "B00552OTL4", "B008455XT6", "B0026OI4G0", "B001CSDV4G"
  ],
  "n_returned": 10,
  "latency": {
    "candidate_generation_ms": 20.94,
    "feature_building_ms": 5.05,
    "ranking_ms": 12.99,
    "total_ms": 40
  }
}
```

---

## 📈 Model Performance

| Metric | Score |
|---|---|
| NDCG@5 (training) | 0.9701 |
| NDCG@10 (training) | 0.9739 |
| NDCG@10 (end-to-end eval) | 0.0636 |
| End-to-end Latency | ~40ms |

---

## 🧠 Feature Engineering

**User Features (7):** review count, avg rating, rating std, 
min/max rating, days active, % positive reviews

**Item Features (7):** review count, avg rating, rating std, 
min/max rating, % positive reviews, popularity rank

**Interaction Features (2):** user-item rating difference, 
item popularity vs user activity ratio

---

## 🚀 Future Improvements

- [ ] Add text-based features from review content (TF-IDF, BERT)
- [ ] Implement real-time feature updates (streaming pipeline)
- [ ] Add A/B testing framework
- [ ] Deploy to cloud (AWS/GCP) with Docker
- [ ] Improve cold-start handling with content-based filtering
- [ ] Add session-based recommendations

---

## 🛠️ Tech Stack

`Python 3.10` · `LightGBM` · `FastAPI` · `Pandas` · `NumPy` 
· `Scikit-learn` · `SciPy` · `Uvicorn`

---

## 👩‍💻 Author

Built as a portfolio project demonstrating industry-level 
ML engineering practices.
```

---

### 📌 Step 8.3 — Create .gitignore

Create a new file called `.gitignore` in your project root:
```
# Python
venv/
__pycache__/
*.pyc
*.pyo
.env

# Large data files (stays on Google Drive)
data/raw/
data/processed/*.csv

# Keep model artifacts small (optional - remove if you want to push models)
models/*.pkl

# Jupyter
.ipynb_checkpoints/
*.ipynb

# OS files
.DS_Store
Thumbs.db