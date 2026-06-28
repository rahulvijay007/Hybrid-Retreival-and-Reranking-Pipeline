from __future__ import annotations

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import config


class Embedder:
    """Wraps a sentence-transformers bi-encoder for batched GPU encoding."""

    def __init__(self) -> None:
        logger.info(f"Loading embedding model '{config.embedding_model}' on {config.device}")
        self._model = SentenceTransformer(config.embedding_model, device=config.device)

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode texts into L2-normalized embeddings.
        Normalization makes dot product equivalent to cosine similarity.
        """
        return self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
