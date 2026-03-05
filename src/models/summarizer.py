# ============================================================
# src/models/summarizer.py — BART/T5-based review summarization
# ============================================================

import pandas as pd
import numpy as np
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM
from typing import List, Dict, Optional, Union
from loguru import logger
from tqdm import tqdm

from configs.config import config, SummarizationConfig


class ReviewSummarizer:
    """
    Summarizes groups of reviews into concise business insights using BART.

    Strategy:
        1. Concatenate reviews up to the model's max input length.
        2. Generate an abstractive summary.
        3. For large groups, use a "map-reduce" approach:
           summarize chunks, then summarize the summaries.
    """

    def __init__(self, cfg: SummarizationConfig = config.summarization):
        self.cfg = cfg
        logger.info(f"Loading summarization model: {cfg.model_name}")

        self._pipe = pipeline(
            "summarization",
            model=cfg.model_name,
            tokenizer=cfg.model_name,
            device=-1,  # CPU; change to 0 for GPU
        )
        self._tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        logger.success("Summarizer ready")

    # ── Public API ────────────────────────────────────────

    def summarize_group(
        self,
        reviews: List[str],
        prefix: str = "Summarize these customer reviews: ",
    ) -> str:
        """
        Summarize a group of reviews into one paragraph.

        Args:
            reviews: list of review strings
            prefix:  instruction prefix (useful for T5-family models)

        Returns:
            summary string
        """
        if not reviews:
            return "No reviews available."

        combined = self._build_input(reviews, prefix)

        # Map-reduce for large inputs
        if self._token_count(combined) > self.cfg.max_input_length:
            return self._map_reduce(reviews, prefix)

        return self._generate(combined)

    def summarize_by_sentiment(
        self,
        df: pd.DataFrame,
        text_col: str = "Text",
        sentiment_col: str = "predicted_sentiment",
        n_reviews_per_group: int = 50,
    ) -> Dict[str, str]:
        """
        Generate separate summaries for positive, neutral, and negative reviews.

        Returns:
            {"positive": "...", "neutral": "...", "negative": "..."}
        """
        result = {}
        for label in ("positive", "neutral", "negative"):
            subset = df[df[sentiment_col] == label][text_col].tolist()
            if not subset:
                result[label] = "No reviews in this category."
                continue
            logger.info(f"Summarising {min(len(subset), n_reviews_per_group)} {label} reviews …")
            result[label] = self.summarize_group(subset[:n_reviews_per_group])
        return result

    def summarize_by_topic(
        self,
        df: pd.DataFrame,
        topics: List[int],
        topic_info: List[Dict],
        text_col: str = "Text",
        n_reviews_per_topic: int = 30,
    ) -> Dict[int, Dict]:
        """
        Generate summaries for each discovered topic.

        Returns:
            {topic_id: {"label": str, "summary": str}, ...}
        """
        df = df.copy()
        df["_topic"] = topics
        result = {}

        for t in topic_info:
            tid = t["topic_id"]
            label = t["label"]
            subset = df[df["_topic"] == tid][text_col].tolist()[:n_reviews_per_topic]

            logger.info(f"Summarising topic {tid} ({label}) …")
            summary = self.summarize_group(subset)
            result[tid] = {"label": label, "summary": summary}

        return result

    def generate_issue_report(
        self,
        df: pd.DataFrame,
        text_col: str = "Text",
        sentiment_col: str = "predicted_sentiment",
        n: int = 100,
    ) -> str:
        """
        Focus only on negative reviews to surface product issues.
        """
        negative_reviews = df[df[sentiment_col] == "negative"][text_col].tolist()[:n]
        if not negative_reviews:
            return "No significant product issues detected."

        prefix = (
            "Identify and summarize the main product problems and complaints "
            "mentioned in these customer reviews: "
        )
        return self.summarize_group(negative_reviews, prefix=prefix)

    # ── Private helpers ───────────────────────────────────

    def _generate(self, text: str) -> str:
        """Run the summarization pipeline on a single text."""
        result = self._pipe(
            text,
            max_length=self.cfg.max_summary_length,
            min_length=self.cfg.min_summary_length,
            num_beams=self.cfg.num_beams,
            early_stopping=True,
            do_sample=False,
        )
        return result[0]["summary_text"].strip()

    def _build_input(self, reviews: List[str], prefix: str) -> str:
        """Concatenate reviews into a single string, respecting token budget."""
        tokenizer = self._tokenizer
        budget = self.cfg.max_input_length - len(tokenizer.encode(prefix))
        parts = []
        used = 0
        for rev in reviews:
            tokens = tokenizer.encode(rev, add_special_tokens=False)
            if used + len(tokens) + 2 > budget:
                break
            parts.append(rev.strip())
            used += len(tokens) + 2  # +2 for separator

        return prefix + " | ".join(parts)

    def _map_reduce(self, reviews: List[str], prefix: str) -> str:
        """Summarize in chunks, then summarize the summaries."""
        # Step 1: Chunk summaries
        chunk_size = 20
        chunk_summaries = []
        for i in range(0, len(reviews), chunk_size):
            chunk = reviews[i : i + chunk_size]
            combined = self._build_input(chunk, prefix)
            chunk_summaries.append(self._generate(combined))

        # Step 2: Summarize the summaries
        final_input = self._build_input(
            chunk_summaries, "Combine these summaries into one insight: "
        )
        return self._generate(final_input)

    def _token_count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False))
