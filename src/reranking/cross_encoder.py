from __future__ import annotations

from loguru import logger
from sentence_transformers import CrossEncoder

from src.config import config
from src.preprocessing.chunker import Chunk


class Reranker:
    """
    Cross-encoder reranker: reads query and document together to produce
    fine-grained relevance scores. Unlike the bi-encoder which encodes
    query and document independently, the cross-encoder can model their
    interaction — this buys significant precision at the cost of O(n)
    forward passes (one per candidate).
    """

    def __init__(self) -> None:
        logger.info(f"Loading reranker '{config.reranker_model}'")
        self._model = CrossEncoder(
            config.reranker_model,
            device=config.device,
            max_length=512,
        )

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        top_k: int | None = None,
    ) -> list[tuple[Chunk, float]]:
        """
        Score all (query, chunk) pairs and return top_k sorted by relevance descending.
        """
        if not chunks:
            return []

        k = top_k or config.rerank_top_k
        pairs = [(query, chunk.text) for chunk in chunks]
        scores: list[float] = self._model.predict(pairs).tolist()

        ranked = sorted(zip(chunks, scores), key=lambda x: x[1], reverse=True)
        result = [(chunk, float(score)) for chunk, score in ranked[:k]]

        logger.debug(
            f"Reranker: {len(chunks)} candidates → top {len(result)} "
            f"(best score: {result[0][1]:.4f})"
        )
        return result
