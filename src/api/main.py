# ============================================================
# src/api/main.py — FastAPI backend
# ============================================================

import os
import sys
from pathlib import Path

# Ensure project root is on PYTHONPATH when running directly
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from loguru import logger
import uvicorn

from configs.config import config
from src.pipeline.embeddings import EmbeddingGenerator
from src.database.vector_store import FAISSVectorStore
from src.database.semantic_search import SemanticSearchEngine

# ── FastAPI app ───────────────────────────────────────────

app = FastAPI(
    title="Customer Review Intelligence API",
    description="NLP-powered Amazon review analysis system",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.api.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Global state (loaded once at startup) ─────────────────

class AppState:
    df: Optional[pd.DataFrame] = None
    embedder: Optional[EmbeddingGenerator] = None
    vector_store: Optional[FAISSVectorStore] = None
    search_engine: Optional[SemanticSearchEngine] = None
    sentiment_summary: Optional[Dict] = None
    topic_info: Optional[List[Dict]] = None
    summaries: Optional[Dict] = None

state = AppState()


@app.on_event("startup")
async def load_models():
    """Load all pre-computed artefacts into memory at startup."""
    logger.info("Loading application state …")

    processed_path = Path(config.data.processed_file)
    if processed_path.exists():
        state.df = pd.read_parquet(processed_path)
        logger.info(f"Loaded {len(state.df):,} processed reviews")
    else:
        logger.warning(
            f"Processed data not found at {processed_path}. "
            "Run scripts/run_pipeline.py first."
        )

    # Embedding generator
    state.embedder = EmbeddingGenerator()

    # Vector store
    index_path = Path(config.vector_db.index_path)
    if index_path.exists():
        vs = FAISSVectorStore()
        vs.load(index_path)
        state.vector_store = vs
        state.search_engine = SemanticSearchEngine(state.embedder, state.vector_store)
        logger.info("Vector store loaded")
    else:
        logger.warning(f"Vector store not found at {index_path}")

    # Pre-computed analytics
    analytics_path = Path(config.data.processed_file).parent / "analytics.parquet"
    if analytics_path.exists():
        analytics = pd.read_parquet(analytics_path)
        # Restore Python objects stored as JSON in a separate file
        import json
        json_path = analytics_path.parent / "analytics_meta.json"
        if json_path.exists():
            with open(json_path) as f:
                meta = json.load(f)
            state.sentiment_summary = meta.get("sentiment_summary")
            state.topic_info = meta.get("topic_info")
            state.summaries = meta.get("summaries")

    logger.success("Startup complete")


# ── Schemas ───────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500, example="packaging problems")
    top_k: int = Field(10, ge=1, le=50)
    sentiment_filter: Optional[str] = Field(None, pattern="^(positive|neutral|negative)$")
    min_score: float = Field(0.0, ge=0.0, le=1.0)


class SearchResult(BaseModel):
    text: str
    score: int
    sentiment: Optional[str]
    product_id: Optional[str]
    similarity_score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]
    total: int


class SentimentSummaryResponse(BaseModel):
    total: int
    positive_pct: float
    neutral_pct: float
    negative_pct: float
    positive_count: int
    neutral_count: int
    negative_count: int


class TopicResponse(BaseModel):
    topic_id: int
    label: str
    count: int
    keywords: List[str]


# ── Endpoints ─────────────────────────────────────────────

@app.get("/health", tags=["system"])
async def health():
    return {
        "status": "ok",
        "reviews_loaded": len(state.df) if state.df is not None else 0,
        "vector_store_ready": state.vector_store is not None,
    }


@app.post("/search", response_model=SearchResponse, tags=["search"])
async def semantic_search(req: SearchRequest):
    """
    Perform semantic search over product reviews using natural language.
    """
    if state.search_engine is None:
        raise HTTPException(503, detail="Search engine not available. Run the pipeline first.")

    raw_results = state.search_engine.search(
        query=req.query,
        top_k=req.top_k,
        sentiment_filter=req.sentiment_filter,
        min_score=req.min_score,
    )

    results = [
        SearchResult(
            text=r.get("Text", ""),
            score=int(r.get("Score", 0)),
            sentiment=r.get("predicted_sentiment"),
            product_id=r.get("ProductId"),
            similarity_score=r.get("similarity_score", 0.0),
        )
        for r in raw_results
    ]

    return SearchResponse(query=req.query, results=results, total=len(results))


@app.get("/sentiment/summary", response_model=SentimentSummaryResponse, tags=["sentiment"])
async def get_sentiment_summary():
    """Return aggregated sentiment distribution."""
    if state.sentiment_summary is None:
        if state.df is not None and "predicted_sentiment" in state.df.columns:
            from src.models.sentiment import get_sentiment_summary
            state.sentiment_summary = get_sentiment_summary(state.df)
        else:
            raise HTTPException(503, detail="Sentiment data not available.")
    return SentimentSummaryResponse(**state.sentiment_summary)


@app.get("/sentiment/distribution", tags=["sentiment"])
async def get_sentiment_distribution():
    """Return per-score sentiment breakdown (for charts)."""
    if state.df is None:
        raise HTTPException(503, detail="Data not available.")
    if "predicted_sentiment" not in state.df.columns:
        raise HTTPException(503, detail="Run sentiment analysis first.")

    dist = (
        state.df.groupby(["Score", "predicted_sentiment"])
        .size()
        .reset_index(name="count")
        .to_dict(orient="records")
    )
    return {"distribution": dist}


@app.get("/topics", response_model=List[TopicResponse], tags=["topics"])
async def get_topics():
    """Return discovered topics."""
    if not state.topic_info:
        raise HTTPException(503, detail="Topic data not available. Run the pipeline first.")
    return [TopicResponse(**t) for t in state.topic_info]


@app.get("/summaries", tags=["summaries"])
async def get_summaries():
    """Return auto-generated business summaries."""
    if not state.summaries:
        raise HTTPException(503, detail="Summaries not available. Run the pipeline first.")
    return state.summaries


@app.get("/issues", tags=["issues"])
async def get_product_issues(top_n: int = Query(20, ge=1, le=100)):
    """Return top product issues from negative reviews via semantic search."""
    if state.search_engine is None:
        raise HTTPException(503, detail="Search engine not ready.")
    issues = state.search_engine.get_issue_reviews(top_k=top_n)
    return {"issues": issues, "total": len(issues)}


@app.get("/reviews/sample", tags=["data"])
async def sample_reviews(
    sentiment: Optional[str] = Query(None, pattern="^(positive|neutral|negative)$"),
    n: int = Query(20, ge=1, le=100),
):
    """Return a random sample of reviews, optionally filtered by sentiment."""
    if state.df is None:
        raise HTTPException(503, detail="Data not loaded.")

    df = state.df
    if sentiment and "predicted_sentiment" in df.columns:
        df = df[df["predicted_sentiment"] == sentiment]

    sample = df.sample(min(n, len(df)))[["Text", "Score", "predicted_sentiment"]].to_dict(orient="records")
    return {"reviews": sample, "total": len(sample)}


# ── Entry point ───────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run(
        "src.api.main:app",
        host=config.api.host,
        port=config.api.port,
        reload=config.api.reload,
        log_level=config.api.log_level,
    )
