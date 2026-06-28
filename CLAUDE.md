# CLAUDE.md — Developer Notes

## Environment

**Python version:** 3.11 (required — type hints and dataclass features used throughout)

**Activate venv:**
```bash
# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate
```

**Install with CUDA (RTX 4050 — CUDA 12.1):**
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

**Set API key:** Copy `.env.example` to `.env` and add `ANTHROPIC_API_KEY`.

---

## Module Dependency Graph

```
src/config.py                   ← no internal imports
src/preprocessing/cleaner.py    ← no internal imports
src/preprocessing/chunker.py    ← no internal imports
src/retrieval/embedder.py       ← config
src/retrieval/vector_store.py   ← config, chunker
src/retrieval/bm25_retriever.py ← config, chunker
src/retrieval/hybrid_search.py  ← config, embedder, vector_store, bm25_retriever, chunker
src/reranking/cross_encoder.py  ← config, chunker
src/generation/generator.py     ← config, chunker
src/evaluation/metrics.py       ← no internal imports
src/evaluation/eval_sets.py     ← config
src/evaluation/runner.py        ← config, metrics, eval_sets, pipeline (type hint only)
src/pipeline.py                 ← all of the above
```

`config` is a module-level singleton — import it as `from src.config import config`.

---

## Coding Conventions

- **Data contracts via dataclasses** — `Chunk`, `QueryResult`, `IngestResult`, `EvalItem`, `EvalReport`. No raw dicts between pipeline stages.
- **Logging via `loguru`** — `from loguru import logger`. No `print()` inside `src/`. Scripts may use `rich.Console`.
- **All config values from `src.config.config`** — no hardcoded thresholds or model names in pipeline code.
- **GPU fallback is automatic** — `config.device` resolves to `"cuda"` or `"cpu"` at startup. Never check `torch.cuda.is_available()` outside config.
- **Tests mock external calls** — `VectorStore`, `Embedder`, `CrossEncoder`, and `Generator` are patched in tests. Tests never need a GPU or API key.

---

## Common Commands

```bash
# Run all tests
pytest tests/ -v

# Ingest documents from data/raw/
python scripts/ingest.py --input data/raw/

# Run evaluation
python scripts/evaluate.py --set all

# Generate synthetic QA pairs
python scripts/generate_synthetic_eval.py --n 3 --max-chunks 20

# Format code
black src/ tests/ scripts/
ruff check src/ tests/ scripts/
```

---

## Config Knobs Reference

| Key | Default | Notes |
|---|---|---|
| `CHUNK_SIZE` | 400 | Increase for denser context; beware prompt budget |
| `CHUNK_OVERLAP` | 50 | ~12% of chunk size; don't go below 25 |
| `BM25_TOP_K` | 20 | Candidates from sparse search |
| `VECTOR_TOP_K` | 20 | Candidates from dense search |
| `RRF_K` | 60 | Smoothing constant — don't tune without benchmarking |
| `RERANK_TOP_K` | 5 | Prompt slots; each slot costs ~400 tokens |
| `MIN_SIMILARITY_THRESHOLD` | 0.3 | Too high → misses BM25-only hits; too low → noise |
| `DEDUP_COSINE_THRESHOLD` | 0.95 | Near-duplicate cutoff |
| `ANTHROPIC_MODEL` | claude-haiku-4-5 | Swap to `claude-sonnet-4-6` for higher quality |

---

## Adding a New Document Type

1. Add a parser to `scripts/ingest.py` under `SUPPORTED_EXTENSIONS`
2. Return a `dict` with `"text"` and `"source"` keys
3. Optionally add `"section_title"` and `"creation_date"`

The rest of the pipeline is agnostic to document format.

---

## Adding a New Metric

1. Add a pure function to `src/evaluation/metrics.py`
2. Call it in `src/evaluation/runner.py` inside `EvalRunner.run()`
3. Add the result field to `EvalReport` dataclass
4. Add a row to `_print_report()`
