# Hybrid Retrieval and Reranking Pipeline

A production-grade RAG pipeline that combines BM25 sparse retrieval, dense vector search, Reciprocal Rank Fusion, cross-encoder reranking, and grounded generation with inline citations — designed to fix the three core failure modes of naive retrieval systems.

---

## Pipeline

```
Documents
   │
   ▼
[Cleaner] ──► [Chunker (400 tok, 50 overlap)]
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
   [Embedder]                   [BM25 Index]
   (all-MiniLM-L6-v2)           (bm25s)
          │                           │
          ▼                           │
   [VectorStore]                      │
   (ChromaDB)                         │
          │                           │
          └──────────┬────────────────┘
                     ▼
            [Hybrid Search — RRF]
            (BM25 + Vector → fused)
                     │
                     ▼
            [Cross-Encoder Reranker]
            (ms-marco-MiniLM-L-6-v2)
                     │
                     ▼
            [Grounded Generator]
            (claude-haiku-4-5 API)
                     │
                     ▼
            Answer + Citations + Latency
```

---

## Hardware Requirements

| Component | Spec |
|---|---|
| GPU | NVIDIA RTX 4050 (6GB VRAM) or any CUDA-capable GPU |
| RAM | 8GB minimum, 16GB recommended |
| Python | 3.11 |

Local model VRAM footprint: ~400MB total (embedder + reranker). Generation is API-based (no local VRAM).

---

## Quickstart

```bash
# 1. Create venv
python -m venv .venv && .venv\Scripts\activate  # Windows
# or: source .venv/bin/activate                  # macOS/Linux

# 2. Install PyTorch with CUDA (skip if CPU-only)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set API key
cp .env.example .env  # then edit .env with your ANTHROPIC_API_KEY

# 5. Ingest documents
python scripts/ingest.py --input data/raw/

# 6. Query
python -c "
from src.pipeline import RAGPipeline
p = RAGPipeline()
r = p.query('What is Reciprocal Rank Fusion?')
print(r.answer)
print(f'Total latency: {r.latency.total_s:.2f}s')
"
```

---

## Project Structure

```
src/
├── config.py               # All tuneable parameters (Pydantic BaseSettings)
├── pipeline.py             # RAGPipeline: ingest() and query()
├── preprocessing/
│   ├── cleaner.py          # HTML strip, unicode normalisation
│   └── chunker.py          # Token-aware chunking with overlap
├── retrieval/
│   ├── embedder.py         # Bi-encoder (sentence-transformers)
│   ├── vector_store.py     # ChromaDB persistent store
│   ├── bm25_retriever.py   # BM25 sparse index (bm25s)
│   └── hybrid_search.py    # RRF fusion + dedup
├── reranking/
│   └── cross_encoder.py    # Cross-encoder reranker
├── generation/
│   └── generator.py        # Anthropic API + citation prompt
└── evaluation/
    ├── metrics.py          # Faithfulness, recall, precision, latency
    ├── eval_sets.py        # Curated / synthetic / adversarial loaders
    └── runner.py           # Eval orchestrator + rich table output

scripts/
├── ingest.py               # CLI ingest tool
├── evaluate.py             # CLI eval runner
└── generate_synthetic_eval.py  # Auto-generate QA pairs

data/eval/
├── curated.json            # Hand-verified QA pairs
├── synthetic.json          # LLM-generated QA pairs
└── adversarial.json        # Out-of-scope / misleading queries

docs/
├── technical/              # Architecture, chunking, search, reranking, generation, evaluation
└── non_technical/          # Plain-language overview and user guide
```

---

## Evaluation

```bash
# Run all eval sets
python scripts/evaluate.py --set all

# Generate synthetic QA pairs from indexed content
python scripts/generate_synthetic_eval.py --n 3 --max-chunks 30
```

**Target metrics:**

| Metric | Target |
|---|---|
| Faithfulness | > 0.85 |
| Context Recall | > 0.75 |
| Retrieval Precision | > 0.60 |
| End-to-end latency | < 2.0s |

---

## Running Tests

```bash
pytest tests/ -v
```

All tests run without GPU and without an API key (generation is mocked).

---

## Key Configuration Knobs

| Config Key | Default | Description |
|---|---|---|
| `CHUNK_SIZE` | 400 | Tokens per chunk |
| `CHUNK_OVERLAP` | 50 | Token overlap between chunks |
| `BM25_TOP_K` | 20 | BM25 candidate count |
| `VECTOR_TOP_K` | 20 | Vector search candidate count |
| `RRF_K` | 60 | RRF smoothing constant |
| `RERANK_TOP_K` | 5 | Chunks passed to generation |
| `MIN_SIMILARITY_THRESHOLD` | 0.3 | Min cosine similarity to keep a chunk |
| `ANTHROPIC_MODEL` | claude-haiku-4-5 | Generation model |

---

## Documentation

- [Architecture](docs/technical/architecture.md)
- [Chunking Strategy](docs/technical/chunking.md)
- [Hybrid Search & RRF](docs/technical/hybrid_search.md)
- [Reranking](docs/technical/reranking.md)
- [Grounded Generation](docs/technical/generation.md)
- [Evaluation Framework](docs/technical/evaluation.md)
- [Plain Language Overview](docs/non_technical/overview.md)
- [User Guide](docs/non_technical/user_guide.md)
