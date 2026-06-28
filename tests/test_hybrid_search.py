from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest

from src.preprocessing.chunker import Chunk
from src.retrieval.hybrid_search import HybridSearcher


def _make_chunk(source: str, idx: int, text: str = "") -> Chunk:
    return Chunk(
        text=text or f"Document content about {source} number {idx}.",
        metadata={"source": source, "chunk_index": idx},
    )


def _mock_embedder(embeddings: dict[str, np.ndarray]) -> MagicMock:
    """Return an Embedder mock that returns known embeddings by text content index."""
    mock = MagicMock()
    # encode() returns a stacked array of whatever we pass
    def encode(texts, **kwargs):
        # Return orthogonal unit vectors so dedup never triggers
        n = len(texts)
        result = np.eye(n, 384)
        return result
    mock.encode.side_effect = encode
    return mock


def _mock_vector_store(results: list[tuple[Chunk, float]]) -> MagicMock:
    mock = MagicMock()
    mock.search.return_value = results
    return mock


def _mock_bm25(results: list[tuple[Chunk, float]]) -> MagicMock:
    mock = MagicMock()
    mock.search.return_value = results
    return mock


def test_rrf_rewards_documents_in_both_lists():
    chunk_a = _make_chunk("a", 0, "alpha content here for testing retrieval")
    chunk_b = _make_chunk("b", 0, "beta content here for testing retrieval")
    chunk_c = _make_chunk("c", 0, "gamma content that only bm25 sees in test")

    # chunk_a appears in both lists (rank 1 each) — should get highest RRF score
    # chunk_c appears only in BM25
    bm25_results = [(chunk_a, 10.0), (chunk_c, 5.0)]
    vector_results = [(chunk_a, 0.9), (chunk_b, 0.7)]

    searcher = HybridSearcher(
        embedder=_mock_embedder({}),
        vector_store=_mock_vector_store(vector_results),
        bm25_retriever=_mock_bm25(bm25_results),
    )

    # Patch min_similarity_threshold to 0 so all chunks pass
    import src.retrieval.hybrid_search as hs_module
    original = hs_module.config.min_similarity_threshold
    hs_module.config.min_similarity_threshold = 0.0

    results = searcher.search("test query")
    hs_module.config.min_similarity_threshold = original

    ids = [c.id for c, _ in results]
    assert ids[0] == chunk_a.id, "chunk_a (top both lists) should be ranked first"
    assert chunk_b.id in ids
    assert chunk_c.id in ids


def test_returns_chunks_sorted_by_rrf_score():
    chunks = [_make_chunk("doc", i, f"text sample number {i} for retrieval") for i in range(5)]
    bm25_results = list(zip(chunks, [9.0, 7.0, 5.0, 3.0, 1.0]))
    vector_results = [(chunks[0], 0.95), (chunks[1], 0.85)]

    searcher = HybridSearcher(
        embedder=_mock_embedder({}),
        vector_store=_mock_vector_store(vector_results),
        bm25_retriever=_mock_bm25(bm25_results),
    )

    import src.retrieval.hybrid_search as hs_module
    hs_module.config.min_similarity_threshold = 0.0

    results = searcher.search("query")
    hs_module.config.min_similarity_threshold = 0.3

    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True), "Results not sorted by RRF score"


def test_empty_results_from_both_sources():
    searcher = HybridSearcher(
        embedder=_mock_embedder({}),
        vector_store=_mock_vector_store([]),
        bm25_retriever=_mock_bm25([]),
    )
    results = searcher.search("query")
    assert results == []
