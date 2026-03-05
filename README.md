# ◈ Customer Review Intelligence System

> NLP-powered Amazon product review analysis — sentiment analysis, topic modelling, summarization, and semantic search.

---

## Architecture

```
Data Pipeline → NLP Models → Vector Database → FastAPI → Streamlit Dashboard
```

```
customer_review_intelligence/
├── configs/
│   └── config.py               # Central configuration (all parameters)
├── data/
│   ├── raw/                    # Place Reviews.csv here
│   └── processed/              # Generated parquet files + metadata
├── models/                     # Saved model artefacts (FAISS index, BERTopic)
├── scripts/
│   └── run_pipeline.py         # Full end-to-end pipeline runner
├── src/
│   ├── pipeline/
│   │   ├── data_loader.py      # Load & validate raw CSV
│   │   ├── preprocessor.py     # Text cleaning & normalisation
│   │   └── embeddings.py       # Sentence Transformer embeddings
│   ├── models/
│   │   ├── sentiment.py        # RoBERTa sentiment classifier
│   │   ├── topic_model.py      # BERTopic topic modelling
│   │   └── summarizer.py       # BART summarization
│   ├── database/
│   │   ├── vector_store.py     # FAISS / ChromaDB abstraction
│   │   └── semantic_search.py  # Natural language search engine
│   ├── api/
│   │   └── main.py             # FastAPI REST backend
│   └── dashboard/
│       └── app.py              # Streamlit enterprise dashboard
├── tests/
│   └── test_pipeline.py        # Unit + integration tests
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & install

```bash
git clone <repo-url>
cd customer_review_intelligence

python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download the dataset

Download **Amazon Fine Food Reviews** from Kaggle:
https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews

Place `Reviews.csv` inside `data/raw/`.

### 3. Run the NLP pipeline

```bash
# Full pipeline (all steps, 10,000 reviews sampled by default)
python scripts/run_pipeline.py

# Custom sample size
python scripts/run_pipeline.py --sample 5000

# Skip slow steps during development
python scripts/run_pipeline.py --skip-topic --skip-summary
```

Pipeline steps:
1. Load & clean data
2. Preprocess text
3. Generate sentence embeddings (Sentence Transformers)
4. Run sentiment analysis (RoBERTa)
5. Fit topic model (BERTopic)
6. Generate summaries (BART)
7. Build FAISS vector index

### 4. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

Open http://localhost:8501 in your browser.

### 5. Launch the API (optional)

```bash
python src/api/main.py
# or
uvicorn src.api.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

---

## Configuration

All parameters are centralised in `configs/config.py`:

| Section | Key Setting | Default |
|---|---|---|
| Data | `sample_size` | 10,000 |
| Embedding | `model_name` | `all-MiniLM-L6-v2` |
| Sentiment | `model_name` | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Topics | `nr_topics` | 15 |
| Summarization | `model_name` | `facebook/bart-large-cnn` |
| Vector DB | `backend` | `faiss` |

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/health` | System health check |
| POST | `/search` | Semantic search over reviews |
| GET | `/sentiment/summary` | Aggregated sentiment stats |
| GET | `/sentiment/distribution` | Per-score breakdown |
| GET | `/topics` | Discovered topics |
| GET | `/summaries` | AI-generated summaries |
| GET | `/issues` | Product issue reports |
| GET | `/reviews/sample` | Sample reviews |

---

## Dashboard Features

| Page | Description |
|---|---|
| Overview | KPI cards, sentiment donut, topic bar chart |
| Sentiment Analysis | Distribution, confidence scores, review explorer |
| Topic Modelling | BERTopic results, keyword importance bars |
| Review Summaries | Per-sentiment + per-topic BART summaries |
| Semantic Search | Natural language query interface |
| Issue Detection | Negative review clustering, issue report |

---

## Technology Stack

| Component | Technology |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` |
| Topic Modelling | `BERTopic` + UMAP + HDBSCAN |
| Summarization | `facebook/bart-large-cnn` |
| Vector DB | `FAISS` (or `ChromaDB`) |
| API | `FastAPI` + `uvicorn` |
| Dashboard | `Streamlit` + `Plotly` |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## Notes

- The dashboard runs in **demo mode** with synthetic data if the pipeline hasn't been run yet — you can explore the UI immediately.
- For GPU acceleration, set `SentimentConfig.device = "cuda"` and install `torch` with CUDA support.
- To use ChromaDB instead of FAISS: `python scripts/run_pipeline.py --backend chroma`
