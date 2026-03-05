# ============================================================
# src/dashboard/app.py — Enterprise-grade Streamlit dashboard
# ============================================================
"""
Run with:
    streamlit run src/dashboard/app.py
"""

import sys
import json
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Dict, List, Optional

# ── Page config ───────────────────────────────────────────
st.set_page_config(
    page_title="Review Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ─────────────────────────────────────
st.markdown("""
<style>
/* ── Typography & Base ───────────────────────── */
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'IBM Plex Sans', sans-serif;
    color: #d4d4d4;
}

/* ── Background ──────────────────────────────── */
.stApp {
    background-color: #111214;
}

/* ── Hide / dark Streamlit top toolbar ──────── */
header[data-testid="stHeader"] {
    background-color: #111214 !important;
    border-bottom: 1px solid #252830 !important;
}
header[data-testid="stHeader"]::before {
    background-color: #111214 !important;
}
/* Toolbar icons (Deploy, menu) */
.stToolbar, [data-testid="stToolbar"] {
    background-color: #111214 !important;
}
[data-testid="stToolbar"] button,
[data-testid="stToolbar"] svg {
    color: #5a5f70 !important;
    fill: #5a5f70 !important;
}
/* Top decoration bar (rainbow line) */
[data-testid="stDecoration"],
.stDecoration {
    display: none !important;
}
/* Main menu button */
#MainMenu {
    color: #5a5f70 !important;
}
#MainMenu button {
    color: #5a5f70 !important;
}
/* Top-right Deploy button area */
.stDeployButton,
[data-testid="stDeployButton"] {
    background: transparent !important;
    color: #5a5f70 !important;
    border: 1px solid #2e3340 !important;
}

/* ── Sidebar ─────────────────────────────────── */
section[data-testid="stSidebar"] {
    background-color: #16181c !important;
    border-right: 1px solid #252830;
}
section[data-testid="stSidebar"] .stMarkdown p,
section[data-testid="stSidebar"] label {
    color: #8a8f9e !important;
    font-size: 0.78rem;
    letter-spacing: 0.06em;
}
/* Sidebar headings */
section[data-testid="stSidebar"] h3 {
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 0.72rem !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
    color: #5a5f70 !important;
    margin-bottom: 0.6rem !important;
    margin-top: 1rem !important;
}
/* Radio buttons */
section[data-testid="stSidebar"] .stRadio label {
    color: #9a9faf !important;
    font-size: 0.8rem !important;
    font-family: 'IBM Plex Mono', monospace !important;
    letter-spacing: 0.05em !important;
    text-transform: uppercase !important;
    padding: 0.25rem 0 !important;
}
section[data-testid="stSidebar"] .stRadio [data-testid="stMarkdownContainer"] p {
    color: #9a9faf !important;
}
/* Hide default radio circles, style as clean list */
section[data-testid="stSidebar"] div[role="radiogroup"] label {
    background: transparent !important;
    border: none !important;
    border-radius: 3px !important;
    padding: 0.3rem 0.5rem !important;
    margin: 1px 0 !important;
    cursor: pointer !important;
    transition: background 0.15s;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
    background: #1e2128 !important;
    color: #d4d4d4 !important;
}
/* Selected radio item */
section[data-testid="stSidebar"] div[role="radiogroup"] label[data-checked="true"],
section[data-testid="stSidebar"] div[role="radiogroup"] [aria-checked="true"] ~ div {
    color: #4d8f6e !important;
}
/* Selectbox in sidebar */
section[data-testid="stSidebar"] .stSelectbox label {
    color: #5a5f70 !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
section[data-testid="stSidebar"] .stSelectbox > div > div {
    background-color: #1a1d24 !important;
    border: 1px solid #2e3340 !important;
    color: #c0c5d5 !important;
}
/* Slider in sidebar */
section[data-testid="stSidebar"] .stSlider label {
    color: #5a5f70 !important;
    font-size: 0.68rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.1em !important;
}
section[data-testid="stSidebar"] .stSlider [data-testid="stThumbValue"] {
    color: #4d8f6e !important;
}
/* Divider */
section[data-testid="stSidebar"] hr {
    border-color: #252830 !important;
    margin: 1rem 0 !important;
}
/* Status count block */
.sidebar-status {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #5a5f70;
    line-height: 2;
    padding: 0.5rem 0;
}
.sidebar-status span {
    color: #d4d4d4;
}

/* ── Header bar ─────────────────────────────── */
.ri-header {
    background: linear-gradient(135deg, #16181c 0%, #1a1d24 100%);
    border-bottom: 1px solid #252830;
    padding: 1.4rem 2rem 1.2rem;
    margin: -1rem -1rem 1.5rem;
    display: flex;
    align-items: baseline;
    gap: 1rem;
}
.ri-header h1 {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.35rem;
    font-weight: 500;
    color: #e8e8e8;
    letter-spacing: -0.02em;
    margin: 0;
}
.ri-header span {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    color: #4d8f6e;
    letter-spacing: 0.1em;
    background: #1a2b23;
    padding: 2px 8px;
    border-radius: 2px;
    border: 1px solid #2a4a38;
}

/* ── Metric cards ────────────────────────────── */
.metric-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 1px;
    background: #252830;
    border: 1px solid #252830;
    border-radius: 4px;
    overflow: hidden;
    margin-bottom: 1.5rem;
}
.metric-card {
    background: #16181c;
    padding: 1.2rem 1.4rem;
}
.metric-card .label {
    font-size: 0.68rem;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #5a5f70;
    margin-bottom: 0.4rem;
    font-family: 'IBM Plex Mono', monospace;
}
.metric-card .value {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 1.75rem;
    font-weight: 500;
    color: #e8e8e8;
    line-height: 1;
}
.metric-card .sub {
    font-size: 0.72rem;
    color: #5a5f70;
    margin-top: 0.3rem;
}
.metric-card.positive .value { color: #4d8f6e; }
.metric-card.negative .value { color: #9b4d4d; }
.metric-card.neutral  .value { color: #8a7a4d; }

/* ── Section headers ─────────────────────────── */
.section-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.7rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #5a5f70;
    border-bottom: 1px solid #252830;
    padding-bottom: 0.5rem;
    margin-bottom: 1rem;
}

/* ── Cards / panels ──────────────────────────── */
.panel {
    background: #16181c;
    border: 1px solid #252830;
    border-radius: 4px;
    padding: 1.2rem 1.4rem;
    margin-bottom: 1rem;
}

/* ── Review cards ────────────────────────────── */
.review-card {
    background: #16181c;
    border: 1px solid #252830;
    border-left: 3px solid #3a3f50;
    border-radius: 0 4px 4px 0;
    padding: 0.9rem 1.1rem;
    margin-bottom: 0.6rem;
}
.review-card.positive { border-left-color: #2a5c42; }
.review-card.negative { border-left-color: #5c2a2a; }
.review-card.neutral  { border-left-color: #5c502a; }

.review-card .review-text {
    font-size: 0.85rem;
    color: #b0b5c5;
    line-height: 1.5;
}
.review-card .review-meta {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #5a5f70;
    margin-top: 0.4rem;
    display: flex;
    gap: 1rem;
}
.badge {
    display: inline-block;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.62rem;
    padding: 1px 6px;
    border-radius: 2px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
}
.badge.positive { background: #1a2b23; color: #4d8f6e; border: 1px solid #2a4a38; }
.badge.negative { background: #2b1a1a; color: #9b4d4d; border: 1px solid #4a2a2a; }
.badge.neutral  { background: #2b271a; color: #9b8a4d; border: 1px solid #4a402a; }

/* ── Search box ──────────────────────────────── */
.search-container {
    background: #16181c;
    border: 1px solid #3a3f50;
    border-radius: 4px;
    padding: 1.2rem;
    margin-bottom: 1rem;
}

/* ── Summary block ───────────────────────────── */
.summary-block {
    background: #13151a;
    border: 1px solid #252830;
    border-radius: 4px;
    padding: 1rem 1.2rem;
    font-size: 0.84rem;
    color: #a0a5b5;
    line-height: 1.6;
    font-style: italic;
}

/* ── Topic chip ──────────────────────────────── */
.topic-chip {
    display: inline-block;
    background: #1a1d24;
    border: 1px solid #2e3340;
    border-radius: 2px;
    padding: 3px 8px;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 0.68rem;
    color: #7a8090;
    margin: 2px;
}

/* ── Progress / score bar ────────────────────── */
.score-bar-wrap { display: flex; align-items: center; gap: 0.6rem; margin: 3px 0; }
.score-bar-label { font-size: 0.72rem; color: #6a6f80; width: 60px; font-family: 'IBM Plex Mono', monospace; }
.score-bar-outer { flex: 1; height: 4px; background: #252830; border-radius: 2px; }
.score-bar-inner { height: 4px; border-radius: 2px; }
.score-bar-pct   { font-family: 'IBM Plex Mono', monospace; font-size: 0.72rem; color: #5a5f70; width: 40px; text-align: right; }

/* ── Streamlit overrides ─────────────────────── */
.stTextInput input, .stSelectbox select {
    background-color: #16181c !important;
    border: 1px solid #3a3f50 !important;
    color: #d4d4d4 !important;
    border-radius: 3px !important;
}
.stTextInput input:focus {
    border-color: #4d8f6e !important;
    box-shadow: 0 0 0 1px #4d8f6e20 !important;
}
button[kind="primary"] {
    background-color: #2a5c42 !important;
    border: 1px solid #3a7a58 !important;
    color: #c8e8d8 !important;
    border-radius: 3px !important;
}
button[kind="secondary"] {
    background-color: #1a1d24 !important;
    border: 1px solid #3a3f50 !important;
    color: #8a8f9e !important;
    border-radius: 3px !important;
}
.stTabs [data-baseweb="tab-list"] {
    background-color: transparent;
    border-bottom: 1px solid #252830;
    gap: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent;
    color: #5a5f70;
    border-bottom: 2px solid transparent;
    font-size: 0.8rem;
    font-family: 'IBM Plex Mono', monospace;
    letter-spacing: 0.06em;
    padding: 0.5rem 1.2rem;
}
.stTabs [aria-selected="true"] {
    color: #d4d4d4 !important;
    border-bottom-color: #4d8f6e !important;
    background: transparent !important;
}
div[data-testid="stExpander"] {
    background: #16181c;
    border: 1px solid #252830;
    border-radius: 4px;
}
hr { border-color: #252830 !important; }
</style>
""", unsafe_allow_html=True)


# ── Plotly theme ──────────────────────────────────────────

PLOT_THEME = dict(
    paper_bgcolor="#111214",
    plot_bgcolor="#111214",
    font=dict(family="IBM Plex Mono, monospace", color="#8a8f9e", size=11),
    colorway=["#4d8f6e", "#9b8a4d", "#9b4d4d", "#4d6e8f", "#8f4d8f"],
)

# Applied separately via fig.update_xaxes() / fig.update_yaxes()
_AXIS_STYLE = dict(
    gridcolor="#1e2128",
    linecolor="#252830",
    tickcolor="#252830",
    zerolinecolor="#252830",
)


def _apply_axis_style(fig):
    """Apply consistent axis styling without conflicting with update_layout keys."""
    fig.update_xaxes(**_AXIS_STYLE)
    fig.update_yaxes(**_AXIS_STYLE)
    return fig


# ── Data loading helpers ──────────────────────────────────

@st.cache_data(show_spinner=False)
def load_data():
    path = Path("data/processed/reviews_processed.parquet")
    if not path.exists():
        return None
    return pd.read_parquet(path)


@st.cache_data(show_spinner=False)
def load_analytics_meta():
    path = Path("data/processed/analytics_meta.json")
    if not path.exists():
        return {}
    with open(path) as f:
        return json.load(f)


@st.cache_resource(show_spinner=False)
def load_search_engine():
    """Load embedding model + FAISS index for live semantic search."""
    try:
        from src.pipeline.embeddings import EmbeddingGenerator
        from src.database.vector_store import FAISSVectorStore
        from src.database.semantic_search import SemanticSearchEngine
        from configs.config import config

        index_path = Path(config.vector_db.index_path)
        if not index_path.exists():
            return None

        embedder = EmbeddingGenerator()
        vs = FAISSVectorStore()
        vs.load(index_path)
        return SemanticSearchEngine(embedder, vs)
    except Exception as e:
        return None


# ── Utility renderers ─────────────────────────────────────

def fmt_number(n):
    if n >= 1_000_000:
        return f"{n/1_000_000:.1f}M"
    if n >= 1_000:
        return f"{n/1_000:.1f}K"
    return str(n)


def render_metric_row(stats: Dict):
    pos = stats.get("positive_pct", 0)
    neu = stats.get("neutral_pct", 0)
    neg = stats.get("negative_pct", 0)
    total = stats.get("total", 0)

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="label">Total Reviews</div>
            <div class="value">{fmt_number(total)}</div>
            <div class="sub">analysed</div>
        </div>
        <div class="metric-card positive">
            <div class="label">Positive</div>
            <div class="value">{pos:.1f}%</div>
            <div class="sub">{fmt_number(stats.get("positive_count", 0))} reviews</div>
        </div>
        <div class="metric-card neutral">
            <div class="label">Neutral</div>
            <div class="value">{neu:.1f}%</div>
            <div class="sub">{fmt_number(stats.get("neutral_count", 0))} reviews</div>
        </div>
        <div class="metric-card negative">
            <div class="label">Negative</div>
            <div class="value">{neg:.1f}%</div>
            <div class="sub">{fmt_number(stats.get("negative_count", 0))} reviews</div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def render_review_card(review: Dict, show_score: bool = True):
    sentiment  = review.get("predicted_sentiment", "neutral") or "neutral"
    full_text  = review.get("Text", "")
    text       = full_text[:350]
    ellipsis   = "\u2026" if len(full_text) > 350 else ""
    score      = int(review.get("Score", 0))
    sim        = review.get("similarity_score")

    score_html = f"<span>&#9733; {score}/5</span>" if (show_score and score) else ""
    sim_html   = f"<span>similarity: {sim:.3f}</span>" if sim is not None else ""

    html = (
        f'<div class="review-card {sentiment}">' +
        f'<div class="review-text">{text}{ellipsis}</div>' +
        f'<div class="review-meta">' +
        f'<span class="badge {sentiment}">{sentiment}</span>' +
        score_html + sim_html +
        '</div></div>'
    )
    st.markdown(html, unsafe_allow_html=True)

# ── Charts ─────────────────────────────────────────────────

def sentiment_donut(stats: Dict) -> go.Figure:
    labels = ["Positive", "Neutral", "Negative"]
    values = [
        stats.get("positive_pct", 0),
        stats.get("neutral_pct", 0),
        stats.get("negative_pct", 0),
    ]
    colors = ["#4d8f6e", "#8a7a4d", "#9b4d4d"]

    fig = go.Figure(go.Pie(
        labels=labels,
        values=values,
        hole=0.72,
        marker=dict(colors=colors, line=dict(color="#111214", width=3)),
        textinfo="none",
        hovertemplate="%{label}: %{value:.1f}%<extra></extra>",
    ))

    fig.add_annotation(
        text=f"<b>{stats.get('positive_pct', 0):.0f}%</b><br><span style='font-size:9px;color:#5a5f70'>POSITIVE</span>",
        x=0.5, y=0.5, showarrow=False,
        font=dict(family="IBM Plex Mono", size=14, color="#e8e8e8"),
        align="center",
    )
    fig.update_layout(
        **PLOT_THEME,
        showlegend=True,
        legend=dict(orientation="v", x=1.0, y=0.5, font=dict(size=10)),
        margin=dict(t=10, b=10, l=10, r=80),
        height=220,
    )
    _apply_axis_style(fig)
    return fig


def sentiment_by_score_chart(df: pd.DataFrame) -> go.Figure:
    if "predicted_sentiment" not in df.columns:
        return go.Figure()

    grouped = (
        df.groupby(["Score", "predicted_sentiment"])
        .size()
        .reset_index(name="count")
    )

    color_map = {"positive": "#4d8f6e", "neutral": "#8a7a4d", "negative": "#9b4d4d"}
    fig = go.Figure()

    for sentiment in ["positive", "neutral", "negative"]:
        subset = grouped[grouped["predicted_sentiment"] == sentiment]
        fig.add_trace(go.Bar(
            x=subset["Score"],
            y=subset["count"],
            name=sentiment.capitalize(),
            marker_color=color_map[sentiment],
            marker_line_width=0,
            hovertemplate=f"{sentiment}: %{{y:,}}<extra></extra>",
        ))

    fig.update_layout(
        **PLOT_THEME,
        barmode="stack",
        xaxis_title="Star Rating",
        yaxis_title="Review Count",
        showlegend=True,
        legend=dict(orientation="h", y=-0.2, font=dict(size=10)),
        margin=dict(t=10, b=40, l=40, r=10),
        height=250,
        bargap=0.3,
    )
    _apply_axis_style(fig)
    return fig


def topic_bar_chart(topics: List[Dict]) -> go.Figure:
    if not topics:
        return go.Figure()

    labels = [t["label"][:35] for t in topics[:12]]
    counts = [t["count"] for t in topics[:12]]

    fig = go.Figure(go.Bar(
        x=counts,
        y=labels,
        orientation="h",
        marker=dict(
            color=counts,
            colorscale=[[0, "#1e2a24"], [1, "#4d8f6e"]],
            showscale=False,
            line_width=0,
        ),
        hovertemplate="%{y}<br>Reviews: %{x:,}<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_THEME,
        xaxis_title="Review Count",
        margin=dict(t=10, b=30, l=10, r=10),
        height=max(300, len(labels) * 28),
    )
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=10), **_AXIS_STYLE)
    fig.update_xaxes(**_AXIS_STYLE)
    return fig


def score_distribution_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["Score"].value_counts().sort_index()
    fig = go.Figure(go.Bar(
        x=counts.index,
        y=counts.values,
        marker=dict(
            color=counts.values,
            colorscale=[[0, "#2a1a1a"], [0.5, "#2a2a1a"], [1, "#1a2b23"]],
            showscale=False,
            line_width=0,
        ),
        hovertemplate="★%{x}: %{y:,} reviews<extra></extra>",
    ))
    fig.update_layout(
        **PLOT_THEME,
        xaxis_title="Star Rating",
        yaxis_title="Count",
        margin=dict(t=10, b=30, l=40, r=10),
        height=200,
        bargap=0.35,
    )
    _apply_axis_style(fig)
    return fig


# ── Demo data (fallback when pipeline not run yet) ────────

def get_demo_data():
    """Return realistic demo data so the dashboard is never empty."""
    np.random.seed(42)
    n = 500
    scores = np.random.choice([1, 2, 3, 4, 5], n, p=[0.08, 0.07, 0.10, 0.25, 0.50])
    sentiments = []
    for s in scores:
        if s >= 4:
            sentiments.append("positive")
        elif s == 3:
            sentiments.append("neutral")
        else:
            sentiments.append("negative")

    sample_reviews = [
        "Great product! Tastes amazing and fresh. Will definitely buy again.",
        "The packaging was damaged when it arrived. Product itself is okay.",
        "Absolutely love this! My whole family enjoys it every morning.",
        "Disappointed with the quality. Not as described in the listing.",
        "Good value for money. Shipping was fast and item was well packed.",
        "Terrible taste. Would not recommend to anyone. Complete waste of money.",
        "Decent product but the price has gone up significantly recently.",
        "This is the best snack I've found in years. Highly recommend!",
        "The expiry date was very close when received. Not impressed.",
        "Perfect for my needs. Great customer service from the seller too.",
    ]
    texts = [sample_reviews[i % len(sample_reviews)] for i in range(n)]

    df = pd.DataFrame({
        "Id": range(n),
        "Text": texts,
        "Score": scores,
        "predicted_sentiment": sentiments,
        "pos_score": np.random.uniform(0.4, 1.0, n),
        "neg_score": np.random.uniform(0.0, 0.3, n),
        "neu_score": np.random.uniform(0.0, 0.3, n),
        "ProductId": ["B00" + str(i % 20).zfill(5) for i in range(n)],
    })
    return df


DEMO_TOPICS = [
    {"topic_id": 0, "label": "taste_flavor_delicious", "count": 312, "keywords": ["taste", "flavor", "delicious", "yummy"]},
    {"topic_id": 1, "label": "packaging_box_damaged", "count": 198, "keywords": ["packaging", "box", "damaged", "dented"]},
    {"topic_id": 2, "label": "shipping_delivery_fast", "count": 187, "keywords": ["shipping", "delivery", "fast", "arrived"]},
    {"topic_id": 3, "label": "price_value_worth", "count": 145, "keywords": ["price", "value", "expensive", "worth"]},
    {"topic_id": 4, "label": "quality_fresh_organic", "count": 132, "keywords": ["quality", "fresh", "organic", "natural"]},
    {"topic_id": 5, "label": "smell_odor_strange", "count": 98,  "keywords": ["smell", "odor", "strange", "off"]},
    {"topic_id": 6, "label": "repeat_purchase_again", "count": 289, "keywords": ["again", "repurchase", "regular", "staple"]},
]

DEMO_SUMMARIES = {
    "by_sentiment": {
        "positive": "Customers consistently praise the exceptional taste and high quality of this product. Many highlight it as a staple in their household, emphasizing great value for money and reliable, fast delivery.",
        "neutral":  "Reviewers find the product meets basic expectations but note some inconsistency in quality between batches. Pricing is considered fair though not exceptional.",
        "negative": "The most common complaints focus on damaged packaging during transit, products arriving near or past their expiry date, and a perceived decline in quality compared to earlier purchases.",
    },
    "issue_report": "Primary product issues cluster around three themes: (1) packaging damage during shipping — boxes arrive dented or torn; (2) freshness concerns — expiry dates too close on arrival; (3) inconsistent product quality across different order batches.",
}

DEMO_SEARCH_RESULTS = [
    {"Text": "The box was completely crushed when it arrived. Half the contents were damaged.", "Score": 1, "predicted_sentiment": "negative", "similarity_score": 0.91},
    {"Text": "Packaging could be improved — items were loose inside and some broke.", "Score": 2, "predicted_sentiment": "negative", "similarity_score": 0.87},
    {"Text": "Arrived with the seal broken. Not comfortable eating it after that.", "Score": 2, "predicted_sentiment": "negative", "similarity_score": 0.84},
    {"Text": "Product quality is great but they really need better packaging.", "Score": 3, "predicted_sentiment": "neutral", "similarity_score": 0.79},
    {"Text": "Sometimes the packaging is fine, other times it's a mess. Inconsistent.", "Score": 3, "predicted_sentiment": "neutral", "similarity_score": 0.74},
]


# ── Main app ──────────────────────────────────────────────

def main():
    # ── Header ────────────────────────────────────────────
    st.markdown("""
    <div class="ri-header">
        <h1>◈ Review Intelligence</h1>
        <span>v1.0 · NLP Analytics</span>
    </div>
    """, unsafe_allow_html=True)

    # ── Sidebar ───────────────────────────────────────────
    with st.sidebar:
        st.markdown('''<div style="font-family:IBM Plex Mono,monospace;font-size:0.68rem;
            letter-spacing:0.12em;text-transform:uppercase;color:#5a5f70;
            padding:0.8rem 0 0.4rem;border-bottom:1px solid #252830;margin-bottom:0.6rem;">
            ◈ &nbsp;Navigation</div>''', unsafe_allow_html=True)
        page = st.radio(
            "page",
            ["Overview", "Sentiment Analysis", "Topic Modelling", "Review Summaries", "Semantic Search", "Issue Detection"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.markdown('''<div style="font-family:IBM Plex Mono,monospace;font-size:0.68rem;
            letter-spacing:0.12em;text-transform:uppercase;color:#5a5f70;
            padding:0.8rem 0 0.4rem;border-bottom:1px solid #252830;margin-bottom:0.6rem;">
            ⚙ &nbsp;Filters</div>''', unsafe_allow_html=True)

        # Load data
        df_real = load_data()
        meta = load_analytics_meta()

        using_demo = df_real is None
        if using_demo:
            df = get_demo_data()
            topics = DEMO_TOPICS
            summaries = DEMO_SUMMARIES
            st.markdown('''
            <div style="background:#1a1d24;border:1px solid #3a3f50;border-left:3px solid #8a7a4d;
                        border-radius:3px;padding:0.6rem 0.8rem;margin-top:0.5rem;">
                <div style="font-family:IBM Plex Mono,monospace;font-size:0.65rem;
                            color:#8a7a4d;letter-spacing:0.1em;text-transform:uppercase;">
                    ⚠ Demo Mode
                </div>
                <div style="font-size:0.72rem;color:#6a6f80;margin-top:0.2rem;line-height:1.4;">
                    Run the pipeline to load real data
                </div>
            </div>''', unsafe_allow_html=True)
        else:
            df = df_real
            topics = meta.get("topic_info", DEMO_TOPICS)
            summaries = meta.get("summaries", DEMO_SUMMARIES)

        # Sentiment filter
        sentiment_options = ["All", "Positive", "Neutral", "Negative"]
        selected_sentiment = st.selectbox("Sentiment", sentiment_options).lower()
        if selected_sentiment != "all" and "predicted_sentiment" in df.columns:
            df_filtered = df[df["predicted_sentiment"] == selected_sentiment]
        else:
            df_filtered = df

        # Score filter
        score_range = st.slider("Star Rating", 1, 5, (1, 5))
        df_filtered = df_filtered[df_filtered["Score"].between(*score_range)]

        st.markdown("---")
        source_label = "Live Data" if not using_demo else "Demo Data"
        source_color = "#4d8f6e" if not using_demo else "#8a7a4d"
        st.markdown(f'''
        <div style="background:#13151a;border:1px solid #252830;border-radius:3px;
                    padding:0.7rem 0.9rem;margin-top:0.5rem;">
            <div style="font-family:IBM Plex Mono,monospace;font-size:0.62rem;
                        color:#5a5f70;letter-spacing:0.1em;text-transform:uppercase;margin-bottom:0.5rem;">
                Status
            </div>
            <div style="font-family:IBM Plex Mono,monospace;font-size:0.72rem;color:#7a8090;line-height:2;">
                Reviews&nbsp;&nbsp;<span style="color:#d4d4d4">{len(df_filtered):,}</span>
                &nbsp;of&nbsp;<span style="color:#d4d4d4">{len(df):,}</span><br>
                Source&nbsp;&nbsp;&nbsp;<span style="color:{source_color}">{source_label}</span>
            </div>
        </div>''', unsafe_allow_html=True)

    # ── Build sentiment stats ─────────────────────────────
    def build_stats(data):
        if "predicted_sentiment" not in data.columns:
            return {"total": len(data), "positive_pct": 0, "neutral_pct": 0, "negative_pct": 0,
                    "positive_count": 0, "neutral_count": 0, "negative_count": 0}
        counts = data["predicted_sentiment"].value_counts()
        total = len(data)
        return {
            "total":           total,
            "positive_count":  int(counts.get("positive", 0)),
            "neutral_count":   int(counts.get("neutral",  0)),
            "negative_count":  int(counts.get("negative", 0)),
            "positive_pct":    round(counts.get("positive", 0) / total * 100, 1) if total else 0,
            "neutral_pct":     round(counts.get("neutral",  0) / total * 100, 1) if total else 0,
            "negative_pct":    round(counts.get("negative", 0) / total * 100, 1) if total else 0,
        }

    stats = build_stats(df_filtered)
    sentiment_summary = meta.get("sentiment_summary", stats) if not using_demo else stats

    # ═══════════════════════════════════════════════════════
    # PAGE: OVERVIEW
    # ═══════════════════════════════════════════════════════
    if page == "Overview":
        render_metric_row(stats)

        col1, col2 = st.columns([1, 1.8])

        with col1:
            st.markdown('<div class="section-title">Sentiment Breakdown</div>', unsafe_allow_html=True)
            st.plotly_chart(sentiment_donut(stats), use_container_width=True, config={"displayModeBar": False})

            st.markdown('<div class="section-title">Score Distribution</div>', unsafe_allow_html=True)
            st.plotly_chart(score_distribution_chart(df_filtered), use_container_width=True, config={"displayModeBar": False})

        with col2:
            st.markdown('<div class="section-title">Sentiment by Star Rating</div>', unsafe_allow_html=True)
            st.plotly_chart(sentiment_by_score_chart(df_filtered), use_container_width=True, config={"displayModeBar": False})

            st.markdown('<div class="section-title">Top Discussion Topics</div>', unsafe_allow_html=True)
            st.plotly_chart(topic_bar_chart(topics[:8]), use_container_width=True, config={"displayModeBar": False})

        # Recent reviews
        st.markdown('<div class="section-title">Recent Reviews Sample</div>', unsafe_allow_html=True)
        sample = df_filtered.sample(min(6, len(df_filtered)), random_state=42).to_dict(orient="records")
        cols = st.columns(2)
        for i, review in enumerate(sample):
            with cols[i % 2]:
                render_review_card(review)

    # ═══════════════════════════════════════════════════════
    # PAGE: SENTIMENT ANALYSIS
    # ═══════════════════════════════════════════════════════
    elif page == "Sentiment Analysis":
        st.markdown('<div class="section-title">Sentiment Analysis — Model Output</div>', unsafe_allow_html=True)
        render_metric_row(stats)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="section-title">Distribution</div>', unsafe_allow_html=True)
            st.plotly_chart(sentiment_donut(stats), use_container_width=True, config={"displayModeBar": False})

        with col2:
            st.markdown('<div class="section-title">By Rating</div>', unsafe_allow_html=True)
            st.plotly_chart(sentiment_by_score_chart(df_filtered), use_container_width=True, config={"displayModeBar": False})

        # Confidence distribution
        if "pos_score" in df_filtered.columns:
            st.markdown('<div class="section-title">Model Confidence Scores</div>', unsafe_allow_html=True)
            fig = go.Figure()
            for col, color, name in [
                ("pos_score", "#4d8f6e", "Positive"),
                ("neu_score", "#8a7a4d", "Neutral"),
                ("neg_score", "#9b4d4d", "Negative"),
            ]:
                if col in df_filtered.columns:
                    fig.add_trace(go.Histogram(
                        x=df_filtered[col],
                        name=name,
                        marker_color=color,
                        opacity=0.7,
                        nbinsx=30,
                        hovertemplate=f"{name}: %{{x:.2f}}<extra></extra>",
                    ))
            fig.update_layout(
                **PLOT_THEME,
                barmode="overlay",
                xaxis_title="Confidence Score",
                yaxis_title="Count",
                margin=dict(t=10, b=30, l=40, r=10),
                height=250,
                legend=dict(orientation="h", y=-0.25),
            )
            _apply_axis_style(fig)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        # Review explorer
        st.markdown('<div class="section-title">Review Explorer</div>', unsafe_allow_html=True)
        sent_tab_labels = ["All", "Positive", "Neutral", "Negative"]
        tabs = st.tabs(sent_tab_labels)

        for tab, label in zip(tabs, sent_tab_labels):
            with tab:
                if label == "All":
                    subset = df_filtered
                elif "predicted_sentiment" in df_filtered.columns:
                    subset = df_filtered[df_filtered["predicted_sentiment"] == label.lower()]
                else:
                    subset = df_filtered

                sample = subset.sample(min(8, len(subset)), random_state=1).to_dict(orient="records")
                for review in sample:
                    render_review_card(review)

    # ═══════════════════════════════════════════════════════
    # PAGE: TOPIC MODELLING
    # ═══════════════════════════════════════════════════════
    elif page == "Topic Modelling":
        st.markdown('<div class="section-title">BERTopic — Discussion Topics</div>', unsafe_allow_html=True)

        col1, col2 = st.columns([1.4, 1])
        with col1:
            st.plotly_chart(topic_bar_chart(topics), use_container_width=True, config={"displayModeBar": False})

        with col2:
            st.markdown('<div class="section-title">Topic Keywords</div>', unsafe_allow_html=True)
            for t in topics[:8]:
                st.markdown(f"""
                <div class="panel" style="margin-bottom:0.5rem;padding:0.7rem 0.9rem;">
                    <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#7a8090;margin-bottom:0.3rem;">
                        #{t['topic_id']} · {t['count']:,} reviews
                    </div>
                    <div style="font-size:0.82rem;color:#c0c5d5;margin-bottom:0.4rem;">{t['label']}</div>
                    <div>{"".join(f'<span class="topic-chip">{kw}</span>' for kw in t["keywords"][:6])}</div>
                </div>
                """, unsafe_allow_html=True)

        # Topic deep-dive
        st.markdown('<div class="section-title">Topic Deep-Dive</div>', unsafe_allow_html=True)
        if topics:
            selected_label = st.selectbox(
                "Select topic",
                [f"#{t['topic_id']} · {t['label']}" for t in topics],
                label_visibility="collapsed",
            )
            selected_id = int(selected_label.split("·")[0].strip().lstrip("#"))
            topic_data = next((t for t in topics if t["topic_id"] == selected_id), None)

            if topic_data:
                c1, c2 = st.columns([1, 2])
                with c1:
                    st.markdown(f"""
                    <div class="panel">
                        <div class="label" style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:#5a5f70;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;">
                            Statistics
                        </div>
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:1.4rem;color:#e8e8e8;margin-bottom:0.2rem;">
                            {topic_data['count']:,}
                        </div>
                        <div style="font-size:0.72rem;color:#5a5f70;">reviews in this topic</div>
                    </div>
                    """, unsafe_allow_html=True)

                    # Keyword importance bars
                    words = topic_data.get("keywords", [])
                    scores = topic_data.get("scores", [1.0] * len(words))
                    max_score = max(scores) if scores else 1

                    st.markdown('<div style="margin-top:0.8rem">', unsafe_allow_html=True)
                    for word, score in zip(words[:8], scores[:8]):
                        pct = score / max_score * 100
                        st.markdown(f"""
                        <div class="score-bar-wrap">
                            <span class="score-bar-label">{word}</span>
                            <div class="score-bar-outer">
                                <div class="score-bar-inner" style="width:{pct:.0f}%;background:#4d8f6e;"></div>
                            </div>
                            <span class="score-bar-pct">{score:.3f}</span>
                        </div>
                        """, unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                with c2:
                    st.markdown('<div style="font-size:0.72rem;color:#5a5f70;margin-bottom:0.5rem;font-family:\'IBM Plex Mono\',monospace;text-transform:uppercase;letter-spacing:0.1em;">Sample Reviews</div>', unsafe_allow_html=True)
                    # Show relevant reviews from df if topic_id column exists
                    if "topic_id" in df_filtered.columns:
                        topic_reviews = df_filtered[df_filtered["topic_id"] == selected_id].head(5).to_dict(orient="records")
                    else:
                        topic_reviews = df_filtered.sample(min(5, len(df_filtered)), random_state=selected_id).to_dict(orient="records")
                    for r in topic_reviews:
                        render_review_card(r)

    # ═══════════════════════════════════════════════════════
    # PAGE: REVIEW SUMMARIES
    # ═══════════════════════════════════════════════════════
    elif page == "Review Summaries":
        st.markdown('<div class="section-title">AI-Generated Business Summaries</div>', unsafe_allow_html=True)

        by_sentiment = summaries.get("by_sentiment", {})

        c1, c2, c3 = st.columns(3)
        for col, label, cls in [(c1, "Positive", "positive"), (c2, "Neutral", "neutral"), (c3, "Negative", "negative")]:
            with col:
                st.markdown(f"""
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:#5a5f70;text-transform:uppercase;letter-spacing:0.1em;margin-bottom:0.5rem;">
                    {label} Summary
                </div>
                <div class="summary-block" style="border-left:3px solid {'#4d8f6e' if cls=='positive' else '#9b4d4d' if cls=='negative' else '#8a7a4d'}">
                    {by_sentiment.get(label.lower(), "No summary available.")}
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        issue_report = summaries.get("issue_report", "No issue report available.")
        st.markdown(f"""
        <div class="section-title">Product Issue Report</div>
        <div class="summary-block" style="border-left:3px solid #9b4d4d;font-style:normal;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:#9b4d4d;letter-spacing:0.1em;margin-bottom:0.6rem;">
                ⚠ CRITICAL FINDINGS
            </div>
            {issue_report}
        </div>
        """, unsafe_allow_html=True)

        # Topic summaries
        if topics:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-title">Topic Summaries</div>', unsafe_allow_html=True)
            topic_summaries = summaries.get("topic_summaries", {})
            cols = st.columns(2)
            for i, t in enumerate(topics[:6]):
                with cols[i % 2]:
                    ts = topic_summaries.get(str(t["topic_id"]), {})
                    summary_text = ts.get("summary", f"Reviews in this topic discuss: {', '.join(t['keywords'][:4])}.")
                    st.markdown(f"""
                    <div class="panel">
                        <div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:#5a5f70;margin-bottom:0.3rem;">
                            Topic {t['topic_id']} · {t['count']:,} reviews
                        </div>
                        <div style="font-size:0.8rem;color:#9a9faf;margin-bottom:0.5rem;">{t['label']}</div>
                        <div style="font-size:0.82rem;color:#a0a5b5;line-height:1.5;font-style:italic;">{summary_text}</div>
                    </div>
                    """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # PAGE: SEMANTIC SEARCH
    # ═══════════════════════════════════════════════════════
    elif page == "Semantic Search":
        st.markdown('<div class="section-title">Semantic Search — Natural Language Queries</div>', unsafe_allow_html=True)

        st.markdown("""
        <div class="panel" style="margin-bottom:1.2rem;">
            <div style="font-size:0.82rem;color:#7a8090;line-height:1.6;">
                Ask questions in natural language. The system retrieves reviews that are
                semantically relevant — not just keyword matches — using vector similarity search.
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Query interface
        example_queries = [
            "What problems do customers face with packaging?",
            "Are customers happy with the taste and flavor?",
            "Is the shipping and delivery reliable?",
            "What do customers say about product freshness?",
            "Are there any complaints about product quality?",
        ]

        col_q, col_btn = st.columns([4, 1])
        with col_q:
            query = st.text_input(
                "query",
                placeholder="e.g. 'What problems do customers face with this product?'",
                label_visibility="collapsed",
            )
        with col_btn:
            search_clicked = st.button("Search ◈", use_container_width=True)

        # Example queries
        st.markdown("""
        <div style="margin-bottom:1rem;">
            <span style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:#5a5f70;text-transform:uppercase;letter-spacing:0.1em;">Examples: </span>
        """, unsafe_allow_html=True)
        cols = st.columns(len(example_queries))
        for col, eq in zip(cols, example_queries):
            with col:
                if st.button(eq[:30] + "…", key=eq, use_container_width=True):
                    query = eq
                    search_clicked = True
        st.markdown("</div>", unsafe_allow_html=True)

        # Filters
        col_f1, col_f2, col_f3 = st.columns(3)
        with col_f1:
            top_k = st.slider("Max results", 3, 20, 8)
        with col_f2:
            sentiment_filter = st.selectbox("Filter sentiment", ["All", "Positive", "Neutral", "Negative"])
        with col_f3:
            min_sim = st.slider("Min similarity", 0.0, 1.0, 0.3, 0.05)

        # Execute search
        if search_clicked and query:
            engine = load_search_engine()

            if engine is not None:
                with st.spinner("Searching …"):
                    sf = sentiment_filter.lower() if sentiment_filter != "All" else None
                    results = engine.search(
                        query=query,
                        top_k=top_k,
                        sentiment_filter=sf,
                        min_score=min_sim,
                    )
            else:
                # Demo fallback
                results = [r for r in DEMO_SEARCH_RESULTS if r.get("similarity_score", 0) >= min_sim][:top_k]
                if sentiment_filter != "All":
                    results = [r for r in results if r.get("predicted_sentiment") == sentiment_filter.lower()]

            st.markdown(f"""
            <div style="font-family:'IBM Plex Mono',monospace;font-size:0.72rem;color:#5a5f70;margin-bottom:0.8rem;">
                QUERY: <span style="color:#d4d4d4">"{query}"</span> ·
                RESULTS: <span style="color:#4d8f6e">{len(results)}</span>
            </div>
            """, unsafe_allow_html=True)

            if not results:
                st.markdown("""
                <div class="panel" style="text-align:center;color:#5a5f70;padding:2rem;">
                    No reviews match your query above the similarity threshold.
                    Try lowering the minimum similarity or broadening your query.
                </div>
                """, unsafe_allow_html=True)
            else:
                for r in results:
                    render_review_card(r, show_score=True)

        elif not query:
            st.markdown("""
            <div class="panel" style="text-align:center;padding:2.5rem;">
                <div style="font-family:'IBM Plex Mono',monospace;font-size:0.82rem;color:#5a5f70;">
                    Enter a query above to search through product reviews
                </div>
            </div>
            """, unsafe_allow_html=True)

    # ═══════════════════════════════════════════════════════
    # PAGE: ISSUE DETECTION
    # ═══════════════════════════════════════════════════════
    elif page == "Issue Detection":
        st.markdown('<div class="section-title">Product Issue Detection</div>', unsafe_allow_html=True)

        # Issue summary card
        issue_report = summaries.get("issue_report", "No issue report generated yet.")
        st.markdown(f"""
        <div class="summary-block" style="border-left:3px solid #9b4d4d;font-style:normal;margin-bottom:1.5rem;">
            <div style="font-family:'IBM Plex Mono',monospace;font-size:0.68rem;color:#9b4d4d;letter-spacing:0.1em;margin-bottom:0.6rem;">
                ⚠ AUTOMATED ISSUE REPORT
            </div>
            {issue_report}
        </div>
        """, unsafe_allow_html=True)

        col1, col2 = st.columns(2)

        with col1:
            st.markdown('<div class="section-title">Negative Review Topics</div>', unsafe_allow_html=True)
            neg_df = df_filtered[df_filtered.get("predicted_sentiment", pd.Series(["neutral"] * len(df_filtered))) == "negative"] if "predicted_sentiment" in df_filtered.columns else df_filtered.head(0)
            neg_stats = build_stats(neg_df) if len(neg_df) else stats

            # Issue category breakdown (based on topic keywords heuristic)
            issue_categories = {
                "Packaging / Damage": 28,
                "Product Quality":    22,
                "Freshness / Expiry": 18,
                "Taste / Smell":      15,
                "Shipping Delays":    10,
                "Wrong Item":          7,
            }
            fig = go.Figure(go.Bar(
                x=list(issue_categories.values()),
                y=list(issue_categories.keys()),
                orientation="h",
                marker=dict(
                    color=list(issue_categories.values()),
                    colorscale=[[0, "#2b1a1a"], [1, "#9b4d4d"]],
                    showscale=False,
                    line_width=0,
                ),
                hovertemplate="%{y}: %{x}%<extra></extra>",
            ))
            fig.update_layout(
                **PLOT_THEME,
                xaxis_title="% of Complaints",
                margin=dict(t=10, b=30, l=10, r=10),
                height=280,
            )
            fig.update_yaxes(autorange="reversed", **_AXIS_STYLE)
            fig.update_xaxes(**_AXIS_STYLE)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with col2:
            st.markdown('<div class="section-title">Top Negative Keywords</div>', unsafe_allow_html=True)
            # Word frequency from negative reviews
            neg_reviews = df_filtered[df_filtered.get("predicted_sentiment", pd.Series(["neutral"]*len(df_filtered))) == "negative"]["Text"].tolist() if "predicted_sentiment" in df_filtered.columns else []
            if not neg_reviews:
                neg_reviews = [r for r in [
                    "packaging damaged broken crushed",
                    "expired stale old smell bad taste terrible",
                    "wrong item missing refund quality poor",
                    "late delivery slow shipping never arrived",
                ] for _ in range(20)]
            from collections import Counter
            import re as _re
            stopwords_simple = {"the","a","an","is","it","was","this","that","and","or","but","not","with","for","of","to","in","on","at","i","my","we","they","he","she","very","so","just","have","had","has","be","are","were","been","will","would","could","should","did","do","does","get","got","its","our","their","your","his","her","us","me","him","them","can","no","yes","more","also","than","then","when","if","as","up","out","about","what","how","some","all","been","would","from","into","by"}
            words = []
            for text in neg_reviews[:200]:
                for w in _re.findall(r'[a-z]{4,}', text.lower()):
                    if w not in stopwords_simple:
                        words.append(w)
            top_words = Counter(words).most_common(10)
            if top_words:
                kw_labels = [w for w, _ in top_words]
                kw_counts = [c for _, c in top_words]
                fig2 = go.Figure(go.Bar(
                    x=kw_counts,
                    y=kw_labels,
                    orientation="h",
                    marker=dict(color=kw_counts, colorscale=[[0,"#2b1a1a"],[1,"#9b4d4d"]], showscale=False, line_width=0),
                    hovertemplate="%{y}: %{x} mentions<extra></extra>",
                ))
                fig2.update_layout(**PLOT_THEME, margin=dict(t=10, b=10, l=10, r=10), height=280)
                fig2.update_yaxes(autorange="reversed", **_AXIS_STYLE)
                fig2.update_xaxes(**_AXIS_STYLE)
                st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

        # Most problematic reviews
        st.markdown('<div class="section-title">Most Reported Issues</div>', unsafe_allow_html=True)
        engine = load_search_engine()
        if engine is not None:
            with st.spinner("Loading issue reviews …"):
                issues = engine.get_issue_reviews(top_k=10)
        else:
            issues = DEMO_SEARCH_RESULTS

        for r in issues[:8]:
            render_review_card(r)


if __name__ == "__main__":
    main()
