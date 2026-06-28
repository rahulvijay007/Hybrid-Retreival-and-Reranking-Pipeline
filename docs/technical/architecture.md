# Architecture

## System Overview

The pipeline transforms raw documents and user queries into grounded, cited answers through four stages. Each stage has a single responsibility and a well-defined data contract with its neighbours.

```
┌─────────────────────────────────────────────────────────────────────┐
│                         INGESTION PATH                              │
│                                                                     │
│  Raw Docs  ──►  Cleaner  ──►  Chunker  ──►  Embedder  ──►  VectorStore │
│                                         │                           │
│                                         └──────────────►  BM25Index │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                          QUERY PATH                                 │
│                                                                     │
│  User Query                                                         │
│      │                                                              │
│      ├──► Embedder ──► VectorStore.search() ──────────────────┐    │
│      │                                                         │    │
│      └──────────────► BM25.search() ─────────────────────┐    │    │
│                                                           ▼    ▼    │
│                                                    HybridSearcher   │
│                                                   (RRF Fusion)      │
│                                                         │           │
│                                                         ▼           │
│                                                    CrossEncoder     │
│                                                    Reranker         │
│                                                         │           │
│                                                         ▼           │
│                                                    Generator        │
│                                                  (Anthropic API)    │
│                                                         │           │
│                                                         ▼           │
│                                                   Grounded Answer   │
│                                                   + Citations       │
└─────────────────────────────────────────────────────────────────────┘
```

## Component Responsibilities

| Component | File | Responsibility |
|---|---|---|
| `Cleaner` | `src/preprocessing/cleaner.py` | Strip HTML, normalize unicode, collapse whitespace |
| `Chunker` | `src/preprocessing/chunker.py` | Split text into token-bounded chunks with overlap |
| `Embedder` | `src/retrieval/embedder.py` | Encode text to dense L2-normalized vectors (bi-encoder) |
| `VectorStore` | `src/retrieval/vector_store.py` | Persist and query chunk embeddings via ChromaDB |
| `BM25Retriever` | `src/retrieval/bm25_retriever.py` | Sparse keyword retrieval with on-disk persistence |
| `HybridSearcher` | `src/retrieval/hybrid_search.py` | Fuse BM25 + vector results via RRF; deduplicate |
| `Reranker` | `src/reranking/cross_encoder.py` | Score (query, chunk) pairs with a cross-encoder |
| `Generator` | `src/generation/generator.py` | Grounded generation via Anthropic Messages API |
| `RAGPipeline` | `src/pipeline.py` | Orchestrate all stages; expose `ingest()` and `query()` |
| `EvalRunner` | `src/evaluation/runner.py` | Execute eval sets and aggregate metrics |

## Data Contracts

**`Chunk`** (the universal data unit between stages):
```python
@dataclass
class Chunk:
    text: str
    metadata: dict  # source, section_title, creation_date, chunk_index, total_chunks
```

**`QueryResult`** (what `pipeline.query()` returns):
```python
@dataclass
class QueryResult:
    query: str
    answer: str
    reranked_chunks: list[tuple[Chunk, float]]
    cited_chunk_ids: list[str]
    latency: LatencyBreakdown
    input_tokens: int
    output_tokens: int
```

## Configuration

All tuneable parameters live in `src/config.py` and are loaded from environment variables or `.env`. No magic numbers in pipeline code.

Key knobs:
- `CHUNK_SIZE` / `CHUNK_OVERLAP` — control information density per prompt slot
- `BM25_TOP_K` / `VECTOR_TOP_K` — candidate pool size before reranking
- `RRF_K` — smoothing constant (60 is empirically well-calibrated)
- `RERANK_TOP_K` — how many chunks enter the generation prompt
- `MIN_SIMILARITY_THRESHOLD` — floor on vector similarity to suppress irrelevant BM25 hits
