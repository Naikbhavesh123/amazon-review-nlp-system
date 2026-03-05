# ============================================================
# src/models/sentiment.py — RoBERTa-based sentiment classifier
# ============================================================

import pandas as pd
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
from typing import List, Dict, Union, Tuple
from loguru import logger
from tqdm import tqdm

from configs.config import config, SentimentConfig


class SentimentAnalyzer:
    """
    Three-class sentiment classifier (negative / neutral / positive).

    Default model: cardiffnlp/twitter-roberta-base-sentiment-latest
    This model achieves strong performance on short reviews and is
    well-calibrated for the 3-class output format.

    Each prediction returns:
        {
            "label":      "positive" | "neutral" | "negative",
            "score":      float  (confidence of predicted class),
            "scores":     {"negative": float, "neutral": float, "positive": float}
        }
    """

    # Map model output labels → our canonical labels
    _LABEL_MAP = {
        "LABEL_0": "negative",
        "LABEL_1": "neutral",
        "LABEL_2": "positive",
        # cardiffnlp uses these names directly:
        "negative": "negative",
        "neutral": "neutral",
        "positive": "positive",
    }

    def __init__(self, cfg: SentimentConfig = config.sentiment):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        logger.info(f"Loading sentiment model: {cfg.model_name}")

        self.tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(cfg.model_name)
        self.model.to(self.device)
        self.model.eval()

        # Resolve label ordering from model config
        self._id2label = {
            int(k): v for k, v in self.model.config.id2label.items()
        }
        logger.success("Sentiment model ready")

    # ── Public API ────────────────────────────────────────

    def predict(self, text: str) -> Dict:
        """Predict sentiment for a single review."""
        return self._predict_batch([text])[0]

    def predict_batch(
        self,
        texts: List[str],
        show_progress: bool = True,
    ) -> List[Dict]:
        """Predict sentiment for a list of reviews (batched for speed)."""
        results = []
        batches = _chunks(texts, self.cfg.batch_size)
        iterable = tqdm(batches, total=len(texts) // self.cfg.batch_size + 1,
                        desc="Sentiment analysis") if show_progress else batches
        for batch in iterable:
            results.extend(self._predict_batch(batch))
        return results

    def predict_dataframe(self, df: pd.DataFrame, text_col: str = "embedding_text") -> pd.DataFrame:
        """
        Run sentiment analysis on a DataFrame column.

        Adds columns:
            predicted_sentiment  — label string
            sentiment_score      — confidence [0, 1]
            neg_score / neu_score / pos_score
        """
        logger.info(f"Running sentiment analysis on {len(df):,} reviews …")
        predictions = self.predict_batch(df[text_col].tolist())

        df = df.copy()
        df["predicted_sentiment"] = [p["label"] for p in predictions]
        df["sentiment_score"]     = [p["score"]  for p in predictions]
        df["neg_score"]           = [p["scores"]["negative"] for p in predictions]
        df["neu_score"]           = [p["scores"]["neutral"]  for p in predictions]
        df["pos_score"]           = [p["scores"]["positive"] for p in predictions]

        logger.success("Sentiment analysis complete")
        return df

    # ── Private helpers ───────────────────────────────────

    def _predict_batch(self, texts: List[str]) -> List[Dict]:
        # Truncate to model max length
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.cfg.max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = self.model(**encoded)
            logits = outputs.logits.cpu().numpy()

        results = []
        for row in logits:
            probs = softmax(row)
            ordered = {
                self._canonical(self._id2label[i]): float(probs[i])
                for i in range(len(probs))
            }
            # Ensure all three keys exist
            for key in ("negative", "neutral", "positive"):
                ordered.setdefault(key, 0.0)

            best_label = max(ordered, key=ordered.get)
            results.append({
                "label":  best_label,
                "score":  ordered[best_label],
                "scores": ordered,
            })
        return results

    def _canonical(self, raw_label: str) -> str:
        return self._LABEL_MAP.get(raw_label, raw_label.lower())


# ── Utility ───────────────────────────────────────────────

def _chunks(lst, n):
    for i in range(0, len(lst), n):
        yield lst[i : i + n]


def get_sentiment_summary(df: pd.DataFrame) -> Dict:
    """Return aggregated sentiment statistics from a preprocessed DataFrame."""
    counts = df["predicted_sentiment"].value_counts()
    total  = len(df)
    return {
        "total":           total,
        "positive_count":  int(counts.get("positive", 0)),
        "neutral_count":   int(counts.get("neutral",  0)),
        "negative_count":  int(counts.get("negative", 0)),
        "positive_pct":    round(counts.get("positive", 0) / total * 100, 1),
        "neutral_pct":     round(counts.get("neutral",  0) / total * 100, 1),
        "negative_pct":    round(counts.get("negative", 0) / total * 100, 1),
        "avg_pos_score":   round(float(df["pos_score"].mean()), 4),
    }
