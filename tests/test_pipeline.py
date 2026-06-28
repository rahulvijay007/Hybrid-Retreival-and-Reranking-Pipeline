from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.preprocessing.chunker import Chunk
from src.evaluation.metrics import LatencyBreakdown


SAMPLE_DOCS = [
    {
        "text": (
            "The BM25 algorithm ranks documents by term frequency and inverse document frequency. "
            "It is a probabilistic retrieval model widely used in search engines. "
            "BM25 stands for Best Match 25 and was developed in the 1990s. "
            "It considers document length normalisation to prevent long documents from dominating results."
        ),
        "source": "bm25_doc",
    },
    {
        "text": (
            "Reciprocal Rank Fusion combines ranked lists from multiple retrieval systems. "
            "Each document receives a score based on its rank in each list. "
            "The formula is: score = 1 / (k + rank), where k is typically 60. "
            "RRF is parameter-light and robust across different retrieval domains."
        ),
        "source": "rrf_doc",
    },
    {
        "text": (
            "Cross-encoders process query and document together in a single forward pass. "
            "This differs from bi-encoders which encode query and document independently. "
            "Cross-encoders achieve higher accuracy at the cost of increased inference time. "
            "They are ideal for reranking a small set of candidate documents."
        ),
        "source": "cross_encoder_doc",
    },
]


@patch("src.pipeline.Generator")
@patch("src.pipeline.Reranker")
@patch("src.pipeline.HybridSearcher")
@patch("src.pipeline.BM25Retriever")
@patch("src.pipeline.VectorStore")
@patch("src.pipeline.Embedder")
def test_ingest_returns_chunk_count(
    mock_emb, mock_vs, mock_bm25, mock_hs, mock_rr, mock_gen
):
    mock_emb.return_value.encode.return_value = np.zeros((10, 384))
    mock_vs.return_value = MagicMock()
    mock_bm25.return_value = MagicMock()
    mock_hs.return_value = MagicMock()
    mock_rr.return_value = MagicMock()
    mock_gen.return_value = MagicMock()

    from src.pipeline import RAGPipeline
    pipeline = RAGPipeline()
    result = pipeline.ingest(SAMPLE_DOCS)

    assert result.n_documents == 3
    assert result.n_chunks >= 3  # At least 1 chunk per document


@patch("src.pipeline.Generator")
@patch("src.pipeline.Reranker")
@patch("src.pipeline.HybridSearcher")
@patch("src.pipeline.BM25Retriever")
@patch("src.pipeline.VectorStore")
@patch("src.pipeline.Embedder")
def test_query_returns_answer_and_latency(
    mock_emb, mock_vs, mock_bm25, mock_hs, mock_rr, mock_gen
):
    chunk = Chunk(
        text="BM25 is a ranking algorithm.",
        metadata={"source": "test", "chunk_index": 0},
    )
    mock_hs.return_value.search.return_value = [(chunk, 0.8)]
    mock_rr.return_value.rerank.return_value = [(chunk, 5.2)]

    gen_result = MagicMock()
    gen_result.answer = "BM25 is a ranking algorithm. [1]"
    gen_result.cited_chunk_ids = [chunk.id]
    gen_result.input_tokens = 100
    gen_result.output_tokens = 20
    mock_gen.return_value.generate.return_value = gen_result

    from src.pipeline import RAGPipeline
    pipeline = RAGPipeline()
    result = pipeline.query("What is BM25?")

    assert result.answer == "BM25 is a ranking algorithm. [1]"
    assert result.latency.retrieval_s >= 0.0
    assert result.latency.reranking_s >= 0.0
    assert result.latency.generation_s >= 0.0
    assert result.latency.total_s >= 0.0
    assert result.input_tokens == 100
    assert result.output_tokens == 20
