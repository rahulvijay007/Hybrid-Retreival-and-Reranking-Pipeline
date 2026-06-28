from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from loguru import logger

from src.config import Config, config as _default_config
from src.evaluation.metrics import LatencyBreakdown
from src.generation.generator import GenerationResult, Generator
from src.preprocessing.chunker import Chunk, chunk_document
from src.preprocessing.cleaner import clean_text
from src.reranking.cross_encoder import Reranker
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedder import Embedder
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.vector_store import VectorStore


@dataclass
class IngestResult:
    n_documents: int
    n_chunks: int
    elapsed_s: float


@dataclass
class QueryResult:
    query: str
    answer: str
    reranked_chunks: list[tuple[Chunk, float]]
    cited_chunk_ids: list[str]
    latency: LatencyBreakdown
    input_tokens: int = 0
    output_tokens: int = 0


class RAGPipeline:
    """
    End-to-end Hybrid Retrieval and Reranking Pipeline.

    Stages:
      ingest: clean → chunk → embed → index (vector + BM25)
      query:  embed query → hybrid search (BM25 + vector + RRF)
              → cross-encoder rerank → grounded generation
    """

    def __init__(self, cfg: Config | None = None) -> None:
        self._cfg = cfg or _default_config
        logger.info("Initialising RAGPipeline components...")

        self._embedder = Embedder()
        self._vector_store = VectorStore()
        self._bm25 = BM25Retriever()
        self._searcher = HybridSearcher(self._embedder, self._vector_store, self._bm25)
        self._reranker = Reranker()
        self._generator = Generator()

        logger.info("RAGPipeline ready.")

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, documents: list[dict[str, Any]]) -> IngestResult:
        """
        Ingest a list of document dicts into the pipeline.

        Each document dict must have:
          - "text": str  — the raw document body
          - "source": str — a unique identifier (filename, URL, etc.)
        Optional keys: "section_title", "creation_date".
        """
        t0 = time.perf_counter()
        all_chunks: list[Chunk] = []

        for doc in documents:
            text = clean_text(doc.get("text", ""))
            if not text:
                logger.warning(f"Skipping empty document: {doc.get('source', '?')}")
                continue

            metadata = {
                "source": doc.get("source", "unknown"),
                "section_title": doc.get("section_title", ""),
                "creation_date": doc.get("creation_date", ""),
            }
            chunks = chunk_document(
                text,
                metadata=metadata,
                chunk_size=self._cfg.chunk_size,
                overlap=self._cfg.chunk_overlap,
            )
            all_chunks.extend(chunks)

        if all_chunks:
            embeddings = self._embedder.encode([c.text for c in all_chunks])
            self._vector_store.add(all_chunks, embeddings)
            self._bm25.index(all_chunks)

        elapsed = time.perf_counter() - t0
        logger.info(
            f"Ingested {len(documents)} documents → {len(all_chunks)} chunks in {elapsed:.2f}s"
        )
        return IngestResult(
            n_documents=len(documents),
            n_chunks=len(all_chunks),
            elapsed_s=elapsed,
        )

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(self, query: str) -> QueryResult:
        """
        Run a user query through the full pipeline.

        Returns the grounded answer, the top reranked chunks, cited chunk ids,
        and a per-stage latency breakdown.
        """
        latency = LatencyBreakdown()

        # Stage 1: Hybrid retrieval
        t0 = time.perf_counter()
        candidates = self._searcher.search(query)
        latency.retrieval_s = time.perf_counter() - t0

        # Stage 2: Cross-encoder reranking
        t1 = time.perf_counter()
        reranked = self._reranker.rerank(query, [c for c, _ in candidates])
        latency.reranking_s = time.perf_counter() - t1

        # Stage 3: Grounded generation
        t2 = time.perf_counter()
        gen: GenerationResult = self._generator.generate(query, reranked)
        latency.generation_s = time.perf_counter() - t2

        logger.info(
            f"Query complete | retrieval={latency.retrieval_s:.2f}s "
            f"rerank={latency.reranking_s:.2f}s "
            f"gen={latency.generation_s:.2f}s "
            f"total={latency.total_s:.2f}s"
        )

        return QueryResult(
            query=query,
            answer=gen.answer,
            reranked_chunks=reranked,
            cited_chunk_ids=gen.cited_chunk_ids,
            latency=latency,
            input_tokens=gen.input_tokens,
            output_tokens=gen.output_tokens,
        )
