# ============================================================
# tests/test_pipeline.py — Unit tests for core modules
# ============================================================

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
import numpy as np
import pandas as pd

from src.pipeline.preprocessor import TextPreprocessor, build_preprocessing_pipeline, _score_to_sentiment
from src.pipeline.embeddings import EmbeddingGenerator
from src.database.vector_store import FAISSVectorStore


# ── Preprocessor tests ────────────────────────────────────

class TestTextPreprocessor:

    def setup_method(self):
        self.pp = TextPreprocessor()

    def test_strip_html(self):
        text = "<p>This product is <b>great</b>!</p>"
        result = self.pp.preprocess_text(text)
        assert "<" not in result
        assert ">" not in result

    def test_lowercase(self):
        text = "This Product Is AMAZING"
        result = self.pp.preprocess_text(text)
        assert result == result.lower()

    def test_empty_string(self):
        assert self.pp.preprocess_text("") == ""
        assert self.pp.preprocess_text("   ") == ""

    def test_non_string(self):
        assert self.pp.preprocess_text(None) == ""

    def test_removes_urls(self):
        text = "Check http://amazon.com for details"
        result = self.pp.preprocess_text(text)
        assert "http" not in result

    def test_stopword_removal(self):
        text = "the product is very good and great"
        result = self.pp.preprocess_text(text)
        assert "the" not in result.split()
        assert "is" not in result.split()

    def test_score_to_sentiment(self):
        assert _score_to_sentiment(5) == "positive"
        assert _score_to_sentiment(4) == "positive"
        assert _score_to_sentiment(3) == "neutral"
        assert _score_to_sentiment(2) == "negative"
        assert _score_to_sentiment(1) == "negative"


# ── Embedding tests ───────────────────────────────────────

class TestEmbeddingGenerator:

    @pytest.fixture(autouse=True)
    def setup(self):
        self.gen = EmbeddingGenerator()

    def test_encode_single_shape(self):
        emb = self.gen.encode_single("This is a test review")
        assert emb.ndim == 1
        assert len(emb) == self.gen.embedding_dim

    def test_encode_batch_shape(self):
        texts = ["First review", "Second review", "Third review"]
        embs = self.gen.encode(texts, show_progress=False)
        assert embs.shape == (3, self.gen.embedding_dim)

    def test_encode_dtype(self):
        emb = self.gen.encode_single("test")
        assert emb.dtype == np.float32

    def test_normalized_embeddings(self):
        emb = self.gen.encode_single("test review")
        norm = np.linalg.norm(emb)
        assert abs(norm - 1.0) < 1e-5  # should be unit-normalized

    def test_save_load_embeddings(self, tmp_path):
        texts = ["hello world", "another review"]
        embs = self.gen.encode(texts, show_progress=False)
        path = tmp_path / "test_embs.npy"
        self.gen.save_embeddings(embs, path)
        loaded = self.gen.load_embeddings(path)
        np.testing.assert_array_almost_equal(embs, loaded)


# ── Vector store tests ────────────────────────────────────

class TestFAISSVectorStore:

    def setup_method(self):
        self.dim = 16
        self.store = FAISSVectorStore(embedding_dim=self.dim)

    def _random_embeddings(self, n):
        embs = np.random.randn(n, self.dim).astype(np.float32)
        # Normalize
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        return embs / norms

    def test_add_and_count(self):
        embs = self._random_embeddings(10)
        meta = [{"id": i, "text": f"review {i}"} for i in range(10)]
        self.store.add(embs, meta)
        assert self.store.count == 10

    def test_search_returns_results(self):
        embs = self._random_embeddings(20)
        meta = [{"id": i, "text": f"review {i}"} for i in range(20)]
        self.store.add(embs, meta)

        query = self._random_embeddings(1)[0]
        results = self.store.search(query, top_k=5)
        assert len(results) == 5
        assert "similarity_score" in results[0]

    def test_search_sorted_by_similarity(self):
        embs = self._random_embeddings(50)
        meta = [{"id": i} for i in range(50)]
        self.store.add(embs, meta)

        query = self._random_embeddings(1)[0]
        results = self.store.search(query, top_k=10)
        scores = [r["similarity_score"] for r in results]
        assert scores == sorted(scores, reverse=True)

    def test_save_load(self, tmp_path):
        embs = self._random_embeddings(5)
        meta = [{"id": i} for i in range(5)]
        self.store.add(embs, meta)
        self.store.save(tmp_path / "index")

        new_store = FAISSVectorStore(embedding_dim=self.dim)
        new_store.load(tmp_path / "index")
        assert new_store.count == 5


# ── Build pipeline test (integration) ────────────────────

class TestBuildPreprocessingPipeline:

    def test_pipeline_adds_columns(self):
        df = pd.DataFrame({
            "Id":    [1, 2, 3],
            "Text":  ["This product is great!", "Terrible quality, very bad.", "It is okay I guess."],
            "Score": [5, 1, 3],
            "Summary": ["Great", "Bad", "Okay"],
        })
        result = build_preprocessing_pipeline(df)
        assert "clean_text" in result.columns
        assert "embedding_text" in result.columns
        assert "sentiment_label" in result.columns

    def test_pipeline_no_empty_text(self):
        df = pd.DataFrame({
            "Id":    [1, 2],
            "Text":  ["This product is great!", "a"],  # second too short to survive
            "Score": [5, 4],
            "Summary": ["s", "s"],
        })
        result = build_preprocessing_pipeline(df)
        assert all(result["clean_text"].str.strip().str.len() > 0)
