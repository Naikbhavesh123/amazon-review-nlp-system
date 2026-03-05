# ============================================================
# src/database/semantic_search.py — Natural language search
# ============================================================

import numpy as np
import pandas as pd
from typing import List, Dict, Optional
from loguru import logger

from src.pipeline.embeddings import EmbeddingGenerator
from src.database.vector_store import BaseVectorStore
from configs.config import config


class SemanticSearchEngine:
    """
    Natural language search over stored review embeddings.

    Usage:
        engine = SemanticSearchEngine(embedding_generator, vector_store)
        results = engine.search("What problems do customers face with packaging?")
    """

    def __init__(
        self,
        embedding_generator: EmbeddingGenerator,
        vector_store: BaseVectorStore,
        top_k: int = config.vector_db.top_k,
    ):
        self.embedder = embedding_generator
        self.store = vector_store
        self.top_k = top_k

    # ── Public API ────────────────────────────────────────

    def search(
        self,
        query: str,
        top_k: Optional[int] = None,
        sentiment_filter: Optional[str] = None,
        min_score: float = 0.0,
    ) -> List[Dict]:
        """
        Search reviews using natural language.

        Args:
            query:            free-text question or phrase
            top_k:            number of results (overrides default)
            sentiment_filter: "positive" | "neutral" | "negative" | None
            min_score:        minimum similarity threshold [0, 1]

        Returns:
            list of dicts sorted by similarity_score descending
        """
        if not query.strip():
            return []

        k = top_k or self.top_k
        logger.info(f'Semantic search: "{query}" (top_k={k})')

        # Encode query
        query_emb = self.embedder.encode_single(query)

        # Retrieve candidates from vector store
        results = self.store.search(query_emb, top_k=k * 3)  # over-fetch for filtering

        # Filter by sentiment
        if sentiment_filter:
            results = [
                r for r in results
                if r.get("predicted_sentiment") == sentiment_filter
            ]

        # Filter by minimum similarity
        results = [r for r in results if r.get("similarity_score", 0) >= min_score]

        # Rank and return top_k
        results = sorted(results, key=lambda x: x["similarity_score"], reverse=True)
        return results[:k]

    def search_by_topic(
        self,
        query: str,
        topic_keywords: List[str],
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        Boost search results that contain topic-related keywords.
        Useful for targeted issue detection queries.
        """
        results = self.search(query, top_k=(top_k or self.top_k) * 2)

        # Simple keyword boost
        keywords_lower = [k.lower() for k in topic_keywords]
        for r in results:
            text = r.get("Text", "").lower()
            boost = sum(1 for kw in keywords_lower if kw in text) * 0.02
            r["similarity_score"] = min(1.0, r["similarity_score"] + boost)

        results = sorted(results, key=lambda x: x["similarity_score"], reverse=True)
        return results[: top_k or self.top_k]

    def find_similar_reviews(
        self,
        review_text: str,
        top_k: Optional[int] = None,
    ) -> List[Dict]:
        """
        Find reviews similar to a given review text.
        Useful for clustering and deduplication.
        """
        return self.search(review_text, top_k=top_k)

    def get_issue_reviews(
        self,
        issue_query: str = "product defect problem complaint broken",
        top_k: int = 20,
    ) -> List[Dict]:
        """
        Retrieve reviews most likely to describe product issues.
        Combines semantic search with negative sentiment filter.
        """
        return self.search(
            query=issue_query,
            top_k=top_k,
            sentiment_filter="negative",
            min_score=0.3,
        )
