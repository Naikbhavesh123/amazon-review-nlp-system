# ============================================================
# configs/config.py — Central configuration for the system
# ============================================================

import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# ── Project Root ──────────────────────────────────────────
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"
LOGS_DIR = ROOT_DIR / "logs"

# Create dirs if missing
for d in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


@dataclass
class DataConfig:
    raw_file: str = str(RAW_DATA_DIR / "Reviews.csv")
    processed_file: str = str(PROCESSED_DATA_DIR / "reviews_processed.parquet")
    sample_size: Optional[int] = 10_000        # None = use full dataset
    min_review_length: int = 20                # chars
    max_review_length: int = 2000              # chars
    random_seed: int = 42


@dataclass
class PreprocessingConfig:
    remove_html: bool = True
    remove_punctuation: bool = True
    remove_stopwords: bool = True
    lowercase: bool = True
    lemmatize: bool = True
    min_token_length: int = 2


@dataclass
class EmbeddingConfig:
    model_name: str = "all-MiniLM-L6-v2"      # fast & accurate
    batch_size: int = 64
    max_seq_length: int = 256
    embedding_dim: int = 384
    normalize_embeddings: bool = True


@dataclass
class SentimentConfig:
    model_name: str = "cardiffnlp/twitter-roberta-base-sentiment-latest"
    batch_size: int = 32
    max_length: int = 512
    labels: list = field(default_factory=lambda: ["negative", "neutral", "positive"])
    device: str = "cpu"                        # "cuda" if GPU available


@dataclass
class TopicConfig:
    nr_topics: int = 15                        # auto-reduce to N topics
    min_topic_size: int = 30
    top_n_words: int = 10
    embedding_model: str = "all-MiniLM-L6-v2"
    umap_n_neighbors: int = 15
    umap_min_dist: float = 0.0
    hdbscan_min_cluster_size: int = 30


@dataclass
class SummarizationConfig:
    model_name: str = "facebook/bart-large-cnn"
    max_input_length: int = 1024
    max_summary_length: int = 150
    min_summary_length: int = 40
    batch_size: int = 4
    num_beams: int = 4


@dataclass
class VectorDBConfig:
    backend: str = "faiss"                     # "faiss" or "chroma"
    index_path: str = str(MODELS_DIR / "faiss_index")
    chroma_persist_dir: str = str(MODELS_DIR / "chroma_db")
    collection_name: str = "reviews"
    top_k: int = 10
    similarity_metric: str = "cosine"


@dataclass
class APIConfig:
    host: str = "0.0.0.0"
    port: int = 8000
    reload: bool = False
    log_level: str = "info"
    cors_origins: list = field(default_factory=lambda: ["*"])


@dataclass
class AppConfig:
    data: DataConfig = field(default_factory=DataConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    embedding: EmbeddingConfig = field(default_factory=EmbeddingConfig)
    sentiment: SentimentConfig = field(default_factory=SentimentConfig)
    topic: TopicConfig = field(default_factory=TopicConfig)
    summarization: SummarizationConfig = field(default_factory=SummarizationConfig)
    vector_db: VectorDBConfig = field(default_factory=VectorDBConfig)
    api: APIConfig = field(default_factory=APIConfig)


# Singleton config instance
config = AppConfig()
