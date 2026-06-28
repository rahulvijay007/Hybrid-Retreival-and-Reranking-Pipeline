# User Guide

## Prerequisites

- Python 3.11
- An NVIDIA GPU (optional but recommended — the pipeline runs on CPU too)
- An Anthropic API key (for the generation stage)

## Installation

**1. Create and activate a virtual environment**

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

**2. Install PyTorch with CUDA support (for GPU acceleration)**

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

If you don't have a GPU, skip this step — the next step installs a CPU version automatically.

**3. Install all other dependencies**

```bash
pip install -r requirements.txt
```

**4. Set your Anthropic API key**

Copy `.env.example` to `.env` and fill in your key:

```bash
cp .env.example .env
# Edit .env and replace "your_anthropic_api_key_here" with your real key
```

## Step 1: Ingest Documents

Place your documents (`.txt` or `.md` files) in `data/raw/`, then run:

```bash
python scripts/ingest.py --input data/raw/
```

This will:
1. Clean and chunk every document
2. Build a vector index (ChromaDB)
3. Build a keyword index (BM25)

You'll see a summary like:
```
Done. 5 docs → 247 chunks in 12.4s
```

## Step 2: Ask a Question

```python
from src.pipeline import RAGPipeline

pipeline = RAGPipeline()
result = pipeline.query("What is Reciprocal Rank Fusion?")

print(result.answer)
# → "Reciprocal Rank Fusion combines ranked lists from multiple retrieval
#    systems by scoring each document as 1/(k + rank). [1] Documents
#    appearing in multiple lists receive a higher combined score. [2]"

print(result.latency.total_s)
# → 1.43
```

## Step 3: Evaluate Performance

**Run the curated evaluation set:**
```bash
python scripts/evaluate.py --set curated
```

**Run all evaluation sets:**
```bash
python scripts/evaluate.py --set all
```

**Generate synthetic QA pairs from your indexed documents:**
```bash
python scripts/generate_synthetic_eval.py --n 3 --max-chunks 30
```
This creates `data/eval/synthetic.json` automatically.

## Step 4: Interpret Results

The evaluation prints a table like:

```
┌─────────────────────────────────────────────┐
│ Eval Report — all (52 items)                │
├────────────────────────┬────────────────────┤
│ Faithfulness           │ 0.914              │
│ Context Recall         │ 0.782              │
│ Retrieval Precision    │ 0.641              │
│ Latency — Retrieval    │ 0.183s             │
│ Latency — Reranking    │ 0.312s             │
│ Latency — Generation   │ 0.847s             │
│ Latency — Total        │ 1.342s             │
└────────────────────────┴────────────────────┘
```

See `docs/technical/evaluation.md` for how to interpret and improve these numbers.

## Configuration

Edit `src/config.py` or set environment variables to tune the pipeline:

| Variable | Default | What it controls |
|---|---|---|
| `CHUNK_SIZE` | 400 | Tokens per chunk |
| `CHUNK_OVERLAP` | 50 | Overlap between chunks |
| `BM25_TOP_K` | 20 | Candidates from BM25 search |
| `VECTOR_TOP_K` | 20 | Candidates from vector search |
| `RERANK_TOP_K` | 5 | Chunks passed to generation |
| `MIN_SIMILARITY_THRESHOLD` | 0.3 | Minimum vector similarity to keep a chunk |
| `ANTHROPIC_MODEL` | claude-haiku-4-5 | Model for generation |

## Running Tests

```bash
pytest tests/ -v
```

Tests run without a GPU (fall back to CPU) and without an API key (generation is mocked).
