from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.preprocessing.chunker import Chunk
from src.reranking.cross_encoder import Reranker


def _make_chunks(n: int) -> list[Chunk]:
    return [
        Chunk(
            text=f"Chunk {i}: relevant information about the query topic.",
            metadata={"source": "test", "chunk_index": i},
        )
        for i in range(n)
    ]


@patch("src.reranking.cross_encoder.CrossEncoder")
def test_reranker_returns_top_k(mock_ce_class):
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.1, 0.9, 0.5, 0.3, 0.8])
    mock_ce_class.return_value = mock_model

    reranker = Reranker()
    chunks = _make_chunks(5)
    results = reranker.rerank("test query", chunks, top_k=3)

    assert len(results) == 3


@patch("src.reranking.cross_encoder.CrossEncoder")
def test_reranker_sorts_descending(mock_ce_class):
    scores = [0.1, 0.9, 0.5, 0.3, 0.8]
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array(scores)
    mock_ce_class.return_value = mock_model

    reranker = Reranker()
    chunks = _make_chunks(5)
    results = reranker.rerank("test query", chunks, top_k=5)

    returned_scores = [s for _, s in results]
    assert returned_scores == sorted(returned_scores, reverse=True)


@patch("src.reranking.cross_encoder.CrossEncoder")
def test_reranker_empty_input(mock_ce_class):
    mock_ce_class.return_value = MagicMock()
    reranker = Reranker()
    results = reranker.rerank("query", [], top_k=3)
    assert results == []


@patch("src.reranking.cross_encoder.CrossEncoder")
def test_reranker_scores_are_floats(mock_ce_class):
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([0.7, 0.4])
    mock_ce_class.return_value = mock_model

    reranker = Reranker()
    chunks = _make_chunks(2)
    results = reranker.rerank("query", chunks)

    for _, score in results:
        assert isinstance(score, float)
