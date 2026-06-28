from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import tiktoken


@dataclass
class Chunk:
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        source = self.metadata.get("source", "unknown")
        idx = self.metadata.get("chunk_index", 0)
        return f"{source}_chunk_{idx}"


def chunk_document(
    text: str,
    metadata: dict[str, Any],
    chunk_size: int = 400,
    overlap: int = 50,
) -> list[Chunk]:
    """
    Split text into token-aware chunks with overlap.

    Uses cl100k_base (the GPT-4 / Claude tokenizer) so chunk sizes are
    meaningful when inserted into a prompt that uses the same tokenizer family.
    Overlap ensures ideas crossing a boundary appear intact in at least one chunk.
    """
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(text)

    if not tokens:
        return []

    step = chunk_size - overlap
    chunks: list[Chunk] = []
    start = 0

    while start < len(tokens):
        end = min(start + chunk_size, len(tokens))
        chunk_tokens = tokens[start:end]
        chunk_text = enc.decode(chunk_tokens)

        chunk_meta = {
            **metadata,
            "chunk_index": len(chunks),
            "token_start": start,
            "token_end": end,
        }
        chunks.append(Chunk(text=chunk_text, metadata=chunk_meta))

        if end == len(tokens):
            break
        start += step

    # Backfill total_chunks now that we know the count
    total = len(chunks)
    for c in chunks:
        c.metadata["total_chunks"] = total

    return chunks
