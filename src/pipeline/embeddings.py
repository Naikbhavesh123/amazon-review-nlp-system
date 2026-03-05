# ============================================================
# src/pipeline/embeddings.py — Sentence embedding generation
# ============================================================

import numpy as np
import pandas as pd
import torch
from pathlib import Path
from typing import List, Optional, Union
from sentence_transformers import SentenceTransformer
from loguru import logger
from tqdm import tqdm

from configs.config import config, EmbeddingConfig


class EmbeddingGenerator:
    """
    Generates dense sentence embeddings using a Sentence Transformer model.

    The default model (all-MiniLM-L6-v2) produces 384-dim embeddings and
    runs at ~14k sentences/sec on CPU — a practical choice for production.
    """

    def __init__(self, cfg: EmbeddingConfig = config.embedding):
        self.cfg = cfg
        logger.info(f"Loading embedding model: {cfg.model_name}")
        self.model = SentenceTransformer(cfg.model_name)
        self.model.max_seq_length = cfg.max_seq_length
        logger.success("Embedding model loaded")

    # ── Public API ────────────────────────────────────────

    def encode(
        self,
        texts: Union[List[str], pd.Series],
        show_progress: bool = True,
    ) -> np.ndarray:
        """
        Encode a list / Series of texts into an (N, D) float32 array.

        Args:
            texts:          iterable of strings
            show_progress:  show tqdm progress bar

        Returns:
            numpy array of shape (len(texts), embedding_dim)
        """
        if isinstance(texts, pd.Series):
            texts = texts.tolist()

        logger.info(f"Encoding {len(texts):,} texts …")
        embeddings = self.model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.cfg.normalize_embeddings,
            convert_to_numpy=True,
        )
        logger.success(f"Embeddings shape: {embeddings.shape}")
        return embeddings.astype(np.float32)

    def encode_single(self, text: str) -> np.ndarray:
        """Encode a single string → 1-D float32 array."""
        emb = self.model.encode(
            [text],
            normalize_embeddings=self.cfg.normalize_embeddings,
            convert_to_numpy=True,
        )
        return emb[0].astype(np.float32)

    def save_embeddings(self, embeddings: np.ndarray, path: Union[str, Path]) -> None:
        """Persist embeddings to disk as a .npy file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(path), embeddings)
        logger.info(f"Embeddings saved → {path}")

    def load_embeddings(self, path: Union[str, Path]) -> np.ndarray:
        """Load embeddings from a .npy file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Embeddings file not found: {path}")
        embeddings = np.load(str(path)).astype(np.float32)
        logger.info(f"Embeddings loaded from {path}, shape: {embeddings.shape}")
        return embeddings

    @property
    def embedding_dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()
