# ============================================================
# src/database/vector_store.py — FAISS + ChromaDB abstraction
# ============================================================

import numpy as np
import pandas as pd
import faiss
import json
import pickle
from pathlib import Path
from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple, Union
from loguru import logger

from configs.config import config, VectorDBConfig


# ── Abstract interface ────────────────────────────────────

class BaseVectorStore(ABC):
    """Common interface for all vector store backends."""

    @abstractmethod
    def add(self, embeddings: np.ndarray, metadata: List[Dict]) -> None: ...

    @abstractmethod
    def search(self, query_embedding: np.ndarray, top_k: int) -> List[Dict]: ...

    @abstractmethod
    def save(self, path: Union[str, Path]) -> None: ...

    @abstractmethod
    def load(self, path: Union[str, Path]) -> "BaseVectorStore": ...

    @property
    @abstractmethod
    def count(self) -> int: ...


# ── FAISS backend ─────────────────────────────────────────

class FAISSVectorStore(BaseVectorStore):
    """
    High-performance FAISS-based vector store.

    Uses cosine similarity (via normalised inner product) and stores
    review metadata in a companion list in memory.
    """

    def __init__(self, embedding_dim: int = 384, cfg: VectorDBConfig = config.vector_db):
        self.cfg = cfg
        self.embedding_dim = embedding_dim
        self._index: Optional[faiss.Index] = None
        self._metadata: List[Dict] = []
        self._build_index()

    def _build_index(self):
        """Create an IndexFlatIP (inner product) for cosine similarity."""
        self._index = faiss.IndexFlatIP(self.embedding_dim)
        logger.info(f"FAISS IndexFlatIP created (dim={self.embedding_dim})")

    # ── BaseVectorStore interface ─────────────────────────

    def add(self, embeddings: np.ndarray, metadata: List[Dict]) -> None:
        """
        Add embeddings + metadata to the index.

        Args:
            embeddings: float32 array of shape (N, D)
            metadata:   list of dicts (one per embedding)
        """
        assert len(embeddings) == len(metadata), "Embeddings and metadata must have same length"
        embeddings = embeddings.astype(np.float32)
        # Normalise for cosine similarity
        faiss.normalize_L2(embeddings)
        self._index.add(embeddings)
        self._metadata.extend(metadata)
        logger.info(f"Added {len(embeddings):,} vectors. Total: {self.count:,}")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
    ) -> List[Dict]:
        """
        Search for the top_k most similar reviews.

        Returns:
            List of dicts with keys: review metadata + "similarity_score"
        """
        q = query_embedding.astype(np.float32).reshape(1, -1)
        faiss.normalize_L2(q)

        distances, indices = self._index.search(q, min(top_k, self.count))

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            entry = dict(self._metadata[idx])
            entry["similarity_score"] = round(float(dist), 4)
            results.append(entry)

        return results

    def save(self, path: Union[str, Path]) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path / "index.faiss"))
        with open(path / "metadata.pkl", "wb") as f:
            pickle.dump(self._metadata, f)
        logger.info(f"FAISS index saved → {path}")

    def load(self, path: Union[str, Path]) -> "FAISSVectorStore":
        path = Path(path)
        self._index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "metadata.pkl", "rb") as f:
            self._metadata = pickle.load(f)
        self.embedding_dim = self._index.d
        logger.info(f"FAISS index loaded from {path}, {self.count:,} vectors")
        return self

    @property
    def count(self) -> int:
        return self._index.ntotal if self._index else 0


# ── ChromaDB backend ─────────────────────────────────────

class ChromaVectorStore(BaseVectorStore):
    """
    ChromaDB-backed persistent vector store.
    Ideal for development and small-to-medium deployments.
    """

    def __init__(self, cfg: VectorDBConfig = config.vector_db):
        self.cfg = cfg
        try:
            import chromadb
        except ImportError:
            raise ImportError("chromadb not installed. Run: pip install chromadb")

        self._client = chromadb.PersistentClient(path=cfg.chroma_persist_dir)
        self._collection = self._client.get_or_create_collection(
            name=cfg.collection_name,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(f"ChromaDB collection '{cfg.collection_name}' ready ({self.count} docs)")

    def add(self, embeddings: np.ndarray, metadata: List[Dict]) -> None:
        ids = [str(i + self.count) for i in range(len(embeddings))]
        # ChromaDB expects list of floats
        emb_list = embeddings.tolist()
        self._collection.add(embeddings=emb_list, metadatas=metadata, ids=ids)
        logger.info(f"Added {len(embeddings):,} vectors to ChromaDB")

    def search(self, query_embedding: np.ndarray, top_k: int = 10) -> List[Dict]:
        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self.count),
        )
        output = []
        for meta, dist in zip(results["metadatas"][0], results["distances"][0]):
            entry = dict(meta)
            entry["similarity_score"] = round(1 - dist, 4)  # distance → similarity
            output.append(entry)
        return output

    def save(self, path: Union[str, Path] = None) -> None:
        # ChromaDB auto-persists; nothing extra needed
        logger.info("ChromaDB auto-persisted")

    def load(self, path: Union[str, Path] = None) -> "ChromaVectorStore":
        return self  # auto-loaded on init

    @property
    def count(self) -> int:
        return self._collection.count()


# ── Factory ───────────────────────────────────────────────

def get_vector_store(
    backend: str = config.vector_db.backend,
    embedding_dim: int = 384,
    cfg: VectorDBConfig = config.vector_db,
) -> BaseVectorStore:
    """Return the configured vector store backend."""
    if backend == "faiss":
        return FAISSVectorStore(embedding_dim=embedding_dim, cfg=cfg)
    elif backend == "chroma":
        return ChromaVectorStore(cfg=cfg)
    else:
        raise ValueError(f"Unknown vector store backend: {backend}. Choose 'faiss' or 'chroma'.")


def build_vector_store(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    backend: str = "faiss",
    metadata_cols: Optional[List[str]] = None,
) -> BaseVectorStore:
    """
    Convenience function: build and populate a vector store from a DataFrame.

    Args:
        df:            DataFrame with review data
        embeddings:    (N, D) float32 array
        backend:       "faiss" or "chroma"
        metadata_cols: columns to store as metadata (defaults below)
    """
    if metadata_cols is None:
        metadata_cols = ["Id", "Text", "Score", "predicted_sentiment", "ProductId"]
        metadata_cols = [c for c in metadata_cols if c in df.columns]

    # Build metadata list
    metadata = []
    for _, row in df[metadata_cols].iterrows():
        entry = {
            k: (str(v) if not isinstance(v, (str, int, float, bool)) else v)
            for k, v in row.items()
        }
        metadata.append(entry)

    store = get_vector_store(backend=backend, embedding_dim=embeddings.shape[1])
    store.add(embeddings, metadata)
    return store
