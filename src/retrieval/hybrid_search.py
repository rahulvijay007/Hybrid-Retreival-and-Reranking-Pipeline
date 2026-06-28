from __future__ import annotations

import numpy as np
from loguru import logger

from src.config import config
from src.preprocessing.chunker import Chunk
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.embedder import Embedder
from src.retrieval.vector_store import VectorStore


class HybridSearcher:
    """
    Fuses BM25 sparse retrieval and dense vector retrieval via Reciprocal Rank Fusion.

    RRF score: score(d) = Σ_i  1 / (k + rank_i(d))
    where k=60 is a smoothing constant that reduces the impact of high ranks.
    Documents appearing in both lists get rewarded, catching both exact keyword
    matches and semantic similarity.
    """

    def __init__(
        self,
        embedder: Embedder,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
    ) -> None:
        self._embedder = embedder
        self._vector_store = vector_store
        self._bm25 = bm25_retriever

    def search(
        self,
        query: str,
        bm25_top_k: int | None = None,
        vector_top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        bm25_k = bm25_top_k or config.bm25_top_k
        vec_k = vector_top_k or config.vector_top_k
        rrf_k = config.rrf_k

        query_embedding = self._embedder.encode([query])[0]

        bm25_results = self._bm25.search(query, top_k=bm25_k)
        vector_results = self._vector_store.search(query_embedding, top_k=vec_k)

        # Build a similarity lookup keyed by chunk id for threshold filtering
        vector_sim: dict[str, float] = {c.id: sim for c, sim in vector_results}

        # Collect all candidate chunks (deduplicated by id, keeping text + meta)
        candidates: dict[str, Chunk] = {}
        for chunk, _ in bm25_results + vector_results:
            if chunk.id not in candidates:
                candidates[chunk.id] = chunk

        # Compute RRF scores
        rrf_scores: dict[str, float] = {cid: 0.0 for cid in candidates}

        for rank, (chunk, _) in enumerate(bm25_results, start=1):
            rrf_scores[chunk.id] += 1.0 / (rrf_k + rank)

        for rank, (chunk, _) in enumerate(vector_results, start=1):
            rrf_scores[chunk.id] += 1.0 / (rrf_k + rank)

        # Filter out chunks below minimum similarity threshold
        filtered = {
            cid: score
            for cid, score in rrf_scores.items()
            if vector_sim.get(cid, 0.0) >= config.min_similarity_threshold
            or cid not in vector_sim  # BM25-only hits pass through; reranker decides
        }

        # Sort by RRF score descending
        ranked = sorted(filtered.items(), key=lambda x: x[1], reverse=True)

        # Near-duplicate removal: drop chunks whose embedding is very close to
        # an already-accepted chunk (cosine > dedup_cosine_threshold)
        accepted: list[tuple[Chunk, float]] = []
        accepted_embeddings: list[np.ndarray] = []

        chunk_texts = [candidates[cid].text for cid, _ in ranked]
        if chunk_texts:
            all_embeddings = self._embedder.encode(chunk_texts)
        else:
            all_embeddings = np.empty((0, 384))

        for i, (cid, score) in enumerate(ranked):
            emb = all_embeddings[i]
            is_duplicate = False
            for prev_emb in accepted_embeddings:
                if float(np.dot(emb, prev_emb)) >= config.dedup_cosine_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                accepted.append((candidates[cid], score))
                accepted_embeddings.append(emb)

        logger.debug(
            f"HybridSearch: {len(bm25_results)} BM25 + {len(vector_results)} vector "
            f"→ {len(accepted)} unique candidates after dedup"
        )
        return accepted
