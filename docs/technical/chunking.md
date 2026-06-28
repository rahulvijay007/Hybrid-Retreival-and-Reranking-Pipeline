# Chunking Strategy

## Why Chunk?

Language models have a fixed context window. Feeding entire documents into a prompt is wasteful (high cost, low signal-to-noise) and impossible for long documents. Chunking solves this by breaking documents into self-contained passages that can be retrieved and inserted individually.

## Token-Aware Chunking

We use `tiktoken` with the `cl100k_base` encoding (the same BPE tokenizer used by GPT-4 and compatible with Claude's tokenizer family). This ensures:

- Chunk size in tokens is **exact**, not an approximation based on word count.
- Token boundaries are respected — we never cut mid-token.
- The chunk size you set in `config.py` is the actual token budget consumed in the prompt.

### Why Not Character-Based Chunking?

A character split of 2000 characters might produce 400 tokens for dense technical text but only 280 tokens for conversational text. Token-aware chunking gives consistent prompt budget usage regardless of writing style.

## Overlap

Each chunk overlaps with the next by `CHUNK_OVERLAP` tokens (default: 50). This ensures that ideas spanning a chunk boundary appear intact in at least one chunk.

Without overlap, a sentence like:
```
...end of chunk A. | Beginning of chunk B has the key claim...
```
…would be split across chunks and neither chunk would contain the full thought. With 50-token overlap, the first sentence of chunk B also appears at the end of chunk A.

## Metadata Schema

Every chunk carries structured metadata for filtering and citation:

| Field | Description |
|---|---|
| `source` | Filename or URL — used in citations and metadata filtering |
| `section_title` | Section heading if available (empty string if not) |
| `creation_date` | ISO date string — enables date-range filtering |
| `chunk_index` | Position within the source document (0-indexed) |
| `total_chunks` | Total chunks in this document — allows reconstructing document order |
| `token_start` | Starting token offset in the original document |
| `token_end` | Ending token offset |

## Parameters

| Parameter | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | 400 | Tokens per chunk. Increase for denser context; decrease if top-k is limited. |
| `CHUNK_OVERLAP` | 50 | Overlap in tokens. ~10-15% of chunk size is a good heuristic. |
