# ============================================================
# src/pipeline/preprocessor.py — Text cleaning & normalisation
# ============================================================

import re
import string
import pandas as pd
import nltk
from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from typing import List, Optional
from loguru import logger
from tqdm import tqdm

from configs.config import config, PreprocessingConfig

# Download NLTK resources on first run
_NLTK_RESOURCES = ["punkt", "stopwords", "wordnet", "omw-1.4", "punkt_tab"]

def _ensure_nltk_resources():
    for resource in _NLTK_RESOURCES:
        try:
            nltk.data.find(f"tokenizers/{resource}")
        except LookupError:
            try:
                nltk.data.find(f"corpora/{resource}")
            except LookupError:
                logger.info(f"Downloading NLTK resource: {resource}")
                nltk.download(resource, quiet=True)

_ensure_nltk_resources()


class TextPreprocessor:
    """
    Production-grade text cleaner for Amazon reviews.

    Steps (all configurable):
        1. HTML tag removal
        2. URL / email stripping
        3. Lowercase
        4. Punctuation removal
        5. Stopword removal
        6. Lemmatization
        7. Short-token filtering
    """

    def __init__(self, cfg: PreprocessingConfig = config.preprocessing):
        self.cfg = cfg
        self._stop_words = set(stopwords.words("english"))
        self._lemmatizer = WordNetLemmatizer()

    # ── Public API ────────────────────────────────────────

    def preprocess_series(self, series: pd.Series, desc: str = "Preprocessing") -> pd.Series:
        """Vectorised preprocessing over a pandas Series."""
        tqdm.pandas(desc=desc)
        return series.progress_apply(self.preprocess_text)

    def preprocess_text(self, text: str) -> str:
        """Clean and normalise a single review string."""
        if not isinstance(text, str) or not text.strip():
            return ""

        # 1. Strip HTML
        if self.cfg.remove_html:
            text = self._strip_html(text)

        # 2. Remove URLs & emails
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"\S+@\S+", " ", text)

        # 3. Lowercase
        if self.cfg.lowercase:
            text = text.lower()

        # 4. Remove punctuation & special characters (keep apostrophes for contractions)
        if self.cfg.remove_punctuation:
            text = re.sub(r"[^a-zA-Z\s']", " ", text)
            text = re.sub(r"'", "", text)   # remove remaining apostrophes

        # 5. Tokenise
        tokens = word_tokenize(text)

        # 6. Remove stopwords
        if self.cfg.remove_stopwords:
            tokens = [t for t in tokens if t not in self._stop_words]

        # 7. Lemmatize
        if self.cfg.lemmatize:
            tokens = [self._lemmatizer.lemmatize(t) for t in tokens]

        # 8. Filter short tokens
        tokens = [t for t in tokens if len(t) >= self.cfg.min_token_length]

        return " ".join(tokens)

    def get_clean_text_for_embedding(self, text: str) -> str:
        """
        Lighter preprocessing for embedding — keeps full sentence structure
        so the transformer can encode meaning more accurately.
        """
        if not isinstance(text, str):
            return ""
        text = self._strip_html(text)
        text = re.sub(r"http\S+|www\.\S+", " ", text)
        text = re.sub(r"\s+", " ", text)
        return text.strip()

    # ── Helpers ───────────────────────────────────────────

    @staticmethod
    def _strip_html(text: str) -> str:
        return BeautifulSoup(text, "html.parser").get_text(separator=" ")


# ── Standalone pipeline function ──────────────────────────

def build_preprocessing_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply all preprocessing steps and return an enriched DataFrame.

    Adds columns:
        clean_text          — fully normalised text (for topic modelling / TF-IDF)
        embedding_text      — lightly cleaned text (for sentence embeddings)
        sentiment_label     — score-based ground-truth label
    """
    logger.info("Starting preprocessing pipeline …")
    preprocessor = TextPreprocessor()

    # Clean text for ML tasks
    df["clean_text"] = preprocessor.preprocess_series(df["Text"], "Cleaning text")

    # Lightly cleaned text — better for transformer embeddings
    df["embedding_text"] = df["Text"].apply(
        preprocessor.get_clean_text_for_embedding
    )

    # Derive a ground-truth sentiment label from star rating
    df["sentiment_label"] = df["Score"].apply(_score_to_sentiment)

    # Drop rows where cleaning produced empty strings
    before = len(df)
    df = df[df["clean_text"].str.strip().str.len() > 0]
    logger.info(f"Dropped {before - len(df):,} empty rows after cleaning")

    logger.success(f"Preprocessing complete: {len(df):,} usable reviews")
    return df.reset_index(drop=True)


def _score_to_sentiment(score: float) -> str:
    if score >= 4:
        return "positive"
    elif score == 3:
        return "neutral"
    else:
        return "negative"
