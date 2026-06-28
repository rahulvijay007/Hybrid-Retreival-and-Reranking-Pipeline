from __future__ import annotations

import numpy as np
import chromadb
from chromadb.config import Settings
from loguru import logger

from src.config import config
from src.preprocessing.chunker import Chunk


COLLECTION_NAME = "documents"


class VectorStore:
    """ChromaDB persistent store for chunk embeddings."""

    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(
            path=config.chroma_db_path,
            settings=Settings(anonymized_telemetry=False),
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            f"VectorStore ready: {self._collection.count()} chunks in '{COLLECTION_NAME}'"
        )

    def add(self, chunks: list[Chunk], embeddings: np.ndarray) -> None:
        if not chunks:
            return
        self._collection.upsert(
            ids=[c.id for c in chunks],
            embeddings=embeddings.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[c.metadata for c in chunks],
        )
        logger.debug(f"Upserted {len(chunks)} chunks into vector store")

    def search(
        self, query_embedding: np.ndarray, top_k: int
    ) -> list[tuple[Chunk, float]]:
        results = self._collection.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, self._collection.count() or 1),
            include=["documents", "metadatas", "distances"],
        )
        output: list[tuple[Chunk, float]] = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            # ChromaDB cosine distance ∈ [0, 2]; convert to similarity ∈ [-1, 1]
            similarity = 1.0 - dist
            output.append((Chunk(text=doc, metadata=meta), float(similarity)))
        return output

    @property
    def count(self) -> int:
        return self._collection.count()

    def reset(self) -> None:
        self._client.delete_collection(COLLECTION_NAME)
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.warning("Vector store collection reset")
