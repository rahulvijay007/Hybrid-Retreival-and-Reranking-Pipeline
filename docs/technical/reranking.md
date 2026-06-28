# Reranking

## Bi-Encoder vs Cross-Encoder

The embedding model used in retrieval is a **bi-encoder**: it encodes the query and each document **independently** into fixed-size vectors. The relevance score is computed afterward as a simple dot product. This is fast (one forward pass per query regardless of corpus size) but the model never sees query-document interactions during scoring.

A **cross-encoder** processes the query and document **together** in a single forward pass, with full self-attention across both. This allows the model to model nuanced interactions — whether a specific phrase in the document directly answers the question — at the cost of O(n) inference passes.

| | Bi-Encoder | Cross-Encoder |
|---|---|---|
| **Speed** | O(1) query encoding | O(n) per candidate |
| **Accuracy** | Good (coarse ranking) | High (fine-grained) |
| **Use case** | First-stage retrieval over millions of docs | Second-stage reranking over tens of docs |

This pipeline uses the bi-encoder for retrieval (20+20 candidates) and the cross-encoder for reranking (top 5). The latency cost of the cross-encoder is bounded because it only sees the small candidate set.

## Model: `cross-encoder/ms-marco-MiniLM-L-6-v2`

Trained on the MS MARCO passage ranking dataset (530k+ query-passage pairs with click-through labels from Bing). It outputs a single relevance logit per (query, passage) pair.

- Parameters: ~22M
- VRAM: ~300MB at float32
- Latency on RTX 4050: ~50-100ms for 20 candidates

## VRAM Budget

Both local models fit comfortably within 6GB:

| Model | VRAM |
|---|---|
| all-MiniLM-L6-v2 (embedder) | ~100 MB |
| ms-marco-MiniLM-L-6-v2 (reranker) | ~300 MB |
| **Total** | **~400 MB** |

The LLM for generation runs via Anthropic API — no VRAM consumed locally.

## Parameters

| Parameter | Default | Effect |
|---|---|---|
| `RERANK_TOP_K` | 5 | Chunks passed to generation prompt. Increase for higher recall; decreases prompt efficiency. |
