# ============================================================
# scripts/run_pipeline.py — End-to-end data pipeline runner
# ============================================================
"""
Run this script ONCE after downloading the dataset to:
    1. Load & preprocess reviews
    2. Generate sentence embeddings
    3. Run sentiment analysis
    4. Fit topic model
    5. Generate business summaries
    6. Build FAISS vector store
    7. Save all artefacts to disk

Usage:
    python scripts/run_pipeline.py
    python scripts/run_pipeline.py --sample 5000
    python scripts/run_pipeline.py --skip-topic --skip-summary
"""

import sys
import json
import argparse
from pathlib import Path

# Make project importable
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from loguru import logger

from configs.config import config
from src.pipeline.data_loader import ReviewDataLoader
from src.pipeline.preprocessor import build_preprocessing_pipeline
from src.pipeline.embeddings import EmbeddingGenerator
from src.models.sentiment import SentimentAnalyzer, get_sentiment_summary
from src.models.topic_model import TopicModeler
from src.models.summarizer import ReviewSummarizer
from src.database.vector_store import build_vector_store


def parse_args():
    p = argparse.ArgumentParser(description="Run the full NLP pipeline")
    p.add_argument("--sample",        type=int, default=None,  help="Number of reviews to sample")
    p.add_argument("--skip-embed",    action="store_true",     help="Skip embedding generation")
    p.add_argument("--skip-sentiment",action="store_true",     help="Skip sentiment analysis")
    p.add_argument("--skip-topic",    action="store_true",     help="Skip topic modelling")
    p.add_argument("--skip-summary",  action="store_true",     help="Skip summarisation")
    p.add_argument("--skip-index",    action="store_true",     help="Skip vector store build")
    p.add_argument("--backend",       default="faiss",         choices=["faiss", "chroma"])
    return p.parse_args()


def main():
    args = parse_args()
    if args.sample:
        config.data.sample_size = args.sample

    # ── 1. Load data ──────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1 — Loading data")
    loader = ReviewDataLoader()
    df = loader.load()

    # ── 2. Preprocess ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2 — Preprocessing text")
    df = build_preprocessing_pipeline(df)

    # ── 3. Generate embeddings ────────────────────────────
    embeddings = None
    emb_path = Path(config.data.processed_file).parent / "embeddings.npy"

    if not args.skip_embed:
        logger.info("=" * 60)
        logger.info("STEP 3 — Generating sentence embeddings")
        embedder = EmbeddingGenerator()
        embeddings = embedder.encode(df["embedding_text"])
        embedder.save_embeddings(embeddings, emb_path)
    elif emb_path.exists():
        logger.info(f"Loading pre-computed embeddings from {emb_path}")
        embedder = EmbeddingGenerator()
        embeddings = embedder.load_embeddings(emb_path)
    else:
        logger.warning("Embeddings not found. Skipping embedding-dependent steps.")

    # ── 4. Sentiment analysis ─────────────────────────────
    if not args.skip_sentiment:
        logger.info("=" * 60)
        logger.info("STEP 4 — Sentiment analysis")
        analyzer = SentimentAnalyzer()
        df = analyzer.predict_dataframe(df)
        sentiment_summary = get_sentiment_summary(df)
        logger.info(f"Sentiment: {sentiment_summary}")
    else:
        sentiment_summary = {}

    # ── 5. Topic modelling ────────────────────────────────
    topic_info = []
    if not args.skip_topic and embeddings is not None:
        logger.info("=" * 60)
        logger.info("STEP 5 — Topic modelling (BERTopic)")
        topic_model = TopicModeler()
        topic_model.fit(df["clean_text"].tolist(), embeddings=embeddings)
        topic_info = topic_model.get_top_topics(n=15)

        model_dir = Path("models/topic_model")
        topic_model.save(model_dir)

        # Attach topic assignments to df
        df["topic_id"] = topic_model._topics

    # ── 6. Summarisation ──────────────────────────────────
    summaries = {}
    if not args.skip_summary and "predicted_sentiment" in df.columns:
        logger.info("=" * 60)
        logger.info("STEP 6 — Generating summaries")
        summarizer = ReviewSummarizer()

        summaries["by_sentiment"] = summarizer.summarize_by_sentiment(df)
        summaries["issue_report"] = summarizer.generate_issue_report(df)
        logger.info("Summaries generated")

    # ── 7. Build vector store ─────────────────────────────
    if not args.skip_index and embeddings is not None:
        logger.info("=" * 60)
        logger.info("STEP 7 — Building vector store")
        store = build_vector_store(df, embeddings, backend=args.backend)
        store.save(Path(config.vector_db.index_path))

    # ── Save processed data & analytics ───────────────────
    logger.info("=" * 60)
    logger.info("Saving processed dataset …")

    out_path = Path(config.data.processed_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path, index=False)
    logger.info(f"Processed data saved → {out_path}")

    # Save metadata (sentiment summary, topics, summaries)
    meta = {
        "sentiment_summary": sentiment_summary,
        "topic_info": topic_info,
        "summaries": summaries,
    }
    meta_path = out_path.parent / "analytics_meta.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2, default=str)
    logger.info(f"Analytics metadata saved → {meta_path}")

    logger.success("=" * 60)
    logger.success("Pipeline complete! All artefacts saved.")
    logger.success(f"  Processed reviews : {len(df):,}")
    logger.success(f"  Sentiment summary : {sentiment_summary}")
    logger.success(f"  Topics found      : {len(topic_info)}")
    logger.success("Run the dashboard:  streamlit run src/dashboard/app.py")
    logger.success("Run the API:        python src/api/main.py")


if __name__ == "__main__":
    main()
