# ============================================================
# src/models/topic_model.py — BERTopic-based topic modelling
# ============================================================

import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Union
from loguru import logger

from bertopic import BERTopic
from bertopic.representation import KeyBERTInspired
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP
from hdbscan import HDBSCAN

from configs.config import config, TopicConfig


class TopicModeler:
    """
    BERTopic pipeline with UMAP dimensionality reduction and HDBSCAN clustering.

    The KeyBERTInspired representation layer generates more coherent,
    business-friendly topic labels than vanilla BERTopic.
    """

    def __init__(self, cfg: TopicConfig = config.topic):
        self.cfg = cfg
        self.model: Optional[BERTopic] = None
        self._topics: Optional[List[int]] = None
        self._probs: Optional[np.ndarray] = None

    # ── Public API ────────────────────────────────────────

    def fit(
        self,
        texts: Union[List[str], pd.Series],
        embeddings: Optional[np.ndarray] = None,
    ) -> "TopicModeler":
        """
        Fit BERTopic on review texts.

        Args:
            texts:      list of cleaned review strings
            embeddings: pre-computed embeddings (optional, speeds up fitting)
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()

        logger.info(f"Fitting BERTopic on {len(texts):,} documents …")

        self.model = self._build_model()

        if embeddings is not None:
            self._topics, self._probs = self.model.fit_transform(texts, embeddings)
        else:
            self._topics, self._probs = self.model.fit_transform(texts)

        n_topics = len(set(self._topics)) - (1 if -1 in self._topics else 0)
        logger.success(f"BERTopic fitted: {n_topics} topics discovered")
        return self

    def get_topic_info(self) -> pd.DataFrame:
        """Return a DataFrame of topics with counts and keywords."""
        self._check_fitted()
        return self.model.get_topic_info()

    def get_top_topics(self, n: int = 10) -> List[Dict]:
        """
        Return top N topics as a list of dicts with business-friendly structure.

        Each dict:
            {
                "topic_id":   int,
                "label":      str,          (human readable)
                "count":      int,
                "keywords":   List[str],
                "scores":     List[float]
            }
        """
        self._check_fitted()
        topic_info = self.model.get_topic_info()
        # Exclude topic -1 (noise / outliers)
        topic_info = topic_info[topic_info["Topic"] != -1].head(n)

        result = []
        for _, row in topic_info.iterrows():
            tid = row["Topic"]
            words_scores = self.model.get_topic(tid) or []
            result.append({
                "topic_id": tid,
                "label":    row.get("Name", f"Topic {tid}"),
                "count":    int(row["Count"]),
                "keywords": [w for w, _ in words_scores],
                "scores":   [round(float(s), 4) for _, s in words_scores],
            })
        return result

    def get_document_topics(self, texts: List[str]) -> List[int]:
        """Assign topics to new documents (inference)."""
        self._check_fitted()
        topics, _ = self.model.transform(texts)
        return topics

    def get_topic_documents(
        self,
        df: pd.DataFrame,
        topic_id: int,
        text_col: str = "Text",
        n: int = 5,
    ) -> pd.DataFrame:
        """Return sample reviews for a given topic."""
        self._check_fitted()
        mask = np.array(self._topics) == topic_id
        subset = df[mask]
        return subset[[text_col]].head(n)

    def visualize_topics(self):
        """Return an interactive Plotly figure of the topic landscape."""
        self._check_fitted()
        return self.model.visualize_topics()

    def visualize_barchart(self, top_n_topics: int = 10):
        """Return a bar chart of the top N topics."""
        self._check_fitted()
        return self.model.visualize_barchart(top_n_topics=top_n_topics)

    def save(self, path: Union[str, Path]) -> None:
        """Persist the fitted BERTopic model."""
        self._check_fitted()
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        self.model.save(str(path), serialization="pickle", save_ctfidf=True)
        logger.info(f"TopicModeler saved → {path}")

    def load(self, path: Union[str, Path]) -> "TopicModeler":
        """Load a previously saved model."""
        path = Path(path)
        self.model = BERTopic.load(str(path))
        logger.info(f"TopicModeler loaded from {path}")
        return self

    # ── Private helpers ───────────────────────────────────

    def _build_model(self) -> BERTopic:
        umap_model = UMAP(
            n_neighbors=self.cfg.umap_n_neighbors,
            n_components=5,
            min_dist=self.cfg.umap_min_dist,
            metric="cosine",
            random_state=42,
        )
        hdbscan_model = HDBSCAN(
            min_cluster_size=self.cfg.hdbscan_min_cluster_size,
            metric="euclidean",
            cluster_selection_method="eom",
            prediction_data=True,
        )
        vectorizer_model = CountVectorizer(
            stop_words="english",
            min_df=2,
            ngram_range=(1, 2),
        )
        representation_model = KeyBERTInspired()

        return BERTopic(
            umap_model=umap_model,
            hdbscan_model=hdbscan_model,
            vectorizer_model=vectorizer_model,
            representation_model=representation_model,
            nr_topics=self.cfg.nr_topics,
            top_n_words=self.cfg.top_n_words,
            verbose=True,
        )

    def _check_fitted(self):
        if self.model is None:
            raise RuntimeError("TopicModeler has not been fitted yet. Call .fit() first.")
