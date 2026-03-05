# ============================================================
# src/pipeline/data_loader.py — Load & validate raw reviews
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
from loguru import logger

from configs.config import config, DataConfig


class ReviewDataLoader:
    """
    Loads the Amazon Fine Food Reviews dataset.

    Expected CSV columns (Kaggle dataset):
        Id, ProductId, UserId, ProfileName, HelpfulnessNumerator,
        HelpfulnessDenominator, Score, Time, Summary, Text
    """

    REQUIRED_COLUMNS = ["Id", "Score", "Summary", "Text"]

    def __init__(self, cfg: DataConfig = config.data):
        self.cfg = cfg

    # ── Public API ────────────────────────────────────────

    def load(self) -> pd.DataFrame:
        """Load raw CSV and return a clean, validated DataFrame."""
        path = Path(self.cfg.raw_file)
        if not path.exists():
            raise FileNotFoundError(
                f"Dataset not found at {path}.\n"
                "Download it from https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews "
                "and place Reviews.csv in data/raw/"
            )

        logger.info(f"Loading dataset from {path} …")
        df = pd.read_csv(path, low_memory=False)
        logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

        df = self._validate_columns(df)
        df = self._basic_clean(df)

        if self.cfg.sample_size and self.cfg.sample_size < len(df):
            df = df.sample(n=self.cfg.sample_size, random_state=self.cfg.random_seed)
            logger.info(f"Sampled {self.cfg.sample_size:,} reviews")

        logger.success(f"Dataset ready: {len(df):,} rows")
        return df.reset_index(drop=True)

    # ── Private helpers ───────────────────────────────────

    def _validate_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing expected columns: {missing}")
        return df

    def _basic_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop duplicates, nulls, and out-of-range records."""
        initial = len(df)

        # Drop rows with null review text
        df = df.dropna(subset=["Text", "Score"])

        # Keep only integer scores 1-5
        df["Score"] = pd.to_numeric(df["Score"], errors="coerce")
        df = df[df["Score"].between(1, 5)]

        # Remove duplicates by text
        df = df.drop_duplicates(subset=["Text"])

        # Filter by length
        df = df[df["Text"].str.len().between(
            self.cfg.min_review_length, self.cfg.max_review_length
        )]

        logger.info(f"Removed {initial - len(df):,} rows during basic cleaning")
        return df
