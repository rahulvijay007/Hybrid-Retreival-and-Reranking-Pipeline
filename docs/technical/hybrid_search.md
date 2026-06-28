# Hybrid Search

## The Dual-Failure Problem

**Semantic-only search** fails on exact terminology (product codes, names, technical jargon). A query for "GPT-4o" may not find a document that says "GPT-4o" if the embedding model maps it to a representation far from the query embedding.

**Keyword-only search (BM25)** fails on semantic similarity. A query for "fast car" won't find a document that only mentions "high-speed automobile."

Hybrid search combines both to catch what either system alone would miss.

## BM25 — Sparse Retrieval

BM25 (Best Match 25) scores documents based on term frequency and inverse document frequency with document-length normalisation:

```
score(D, Q) = Σ IDF(qᵢ) · (f(qᵢ, D) · (k1 + 1)) / (f(qᵢ, D) + k1 · (1 - b + b · |D|/avgdl))
```

Where:
- `f(qᵢ, D)` = term frequency of query term `qᵢ` in document `D`
- `IDF(qᵢ)` = inverse document frequency (penalises common words)
- `k1 = 1.5`, `b = 0.75` are standard hyperparameters
- `|D|/avgdl` = document length normalisation

BM25 excels at exact keyword matching and is extremely fast (no GPU required).

## Dense Vector Search — Semantic Retrieval

The embedding model (`all-MiniLM-L6-v2`) encodes both the query and each chunk into 384-dimensional dense vectors using a bi-encoder. Relevance is measured by cosine similarity:

```
similarity(q, d) = (q · d) / (||q|| · ||d||)
```

Since embeddings are L2-normalised at encode time, this reduces to a dot product, which ChromaDB's HNSW index handles efficiently.

Dense search captures paraphrase, synonyms, and conceptual similarity.

## Reciprocal Rank Fusion (RRF)

RRF merges the two ranked lists without requiring their scores to be on the same scale (BM25 scores are unbounded; cosine similarity is in [-1, 1]):

```
RRF_score(d) = Σᵢ  1 / (k + rankᵢ(d))
```

Where:
- `k = 60` (smoothing constant — prevents top-ranked documents from dominating)
- `rankᵢ(d)` = 1-based rank of document `d` in retrieval system `i`

**Worked Example:**

| Document | BM25 Rank | Vector Rank | RRF Score (k=60) |
|---|---|---|---|
| doc_A | 1 | 1 | 1/61 + 1/61 = **0.0328** |
| doc_B | 2 | 5 | 1/62 + 1/65 = **0.0315** |
| doc_C | 10 | 2 | 1/70 + 1/62 = **0.0304** |
| doc_D | 3 | — | 1/63 = **0.0159** |

doc_A wins because it ranked first in both systems.

## Post-Fusion Filtering

After RRF merging:
1. **Minimum similarity threshold**: chunks whose vector cosine similarity is below `MIN_SIMILARITY_THRESHOLD` (default: 0.3) are dropped. BM25-only hits (not in the vector results at all) pass through — the reranker will decide their fate.
2. **Near-duplicate removal**: if two chunks have cosine similarity > `DEDUP_COSINE_THRESHOLD` (default: 0.95), the lower-ranked one is dropped to avoid wasting prompt space with repeated content.
