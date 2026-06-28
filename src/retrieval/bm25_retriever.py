from __future__ import annotations

import json
import os
import re

import bm25s
import numpy as np
from loguru import logger

from src.config import config
from src.preprocessing.chunker import Chunk


_INDEX_FILE = "bm25_index.pkl"
_CORPUS_FILE = "bm25_corpus.json"


def _tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric, filter empty tokens."""
    return [t for t in re.split(r"\W+", text.lower()) if t]


class BM25Retriever:
    """BM25 sparse retriever backed by bm25s with on-disk persistence."""

    def __init__(self) -> None:
        self._retriever: bm25s.BM25 | None = None
        self._chunks: list[Chunk] = []
        self._load_if_exists()

    def _index_path(self, filename: str) -> str:
        return os.path.join(config.bm25_index_path, filename)

    def _load_if_exists(self) -> None:
        index_file = self._index_path(_INDEX_FILE)
        corpus_file = self._index_path(_CORPUS_FILE)
        if os.path.exists(index_file) and os.path.exists(corpus_file):
            try:
                self._retriever = bm25s.BM25.load(
                    self._index_path(""), mmap=False
                )
                with open(corpus_file, encoding="utf-8") as f:
                    raw = json.load(f)
                self._chunks = [
                    Chunk(text=r["text"], metadata=r["metadata"]) for r in raw
                ]
                logger.info(f"BM25 index loaded: {len(self._chunks)} chunks")
            except Exception as exc:
                logger.warning(f"Failed to load BM25 index: {exc}. Will rebuild on next ingest.")
                self._retriever = None
                self._chunks = []

    def index(self, chunks: list[Chunk]) -> None:
        self._chunks = chunks
        corpus_tokens = bm25s.tokenize(
            [c.text for c in chunks], stopwords="en", stemmer=None
        )
        self._retriever = bm25s.BM25()
        self._retriever.index(corpus_tokens)

        os.makedirs(config.bm25_index_path, exist_ok=True)
        self._retriever.save(self._index_path(""))
        corpus_data = [
            {"text": c.text, "metadata": c.metadata} for c in chunks
        ]
        with open(self._index_path(_CORPUS_FILE), "w", encoding="utf-8") as f:
            json.dump(corpus_data, f, ensure_ascii=False)
        logger.info(f"BM25 index built and saved: {len(chunks)} chunks")

    def search(self, query: str, top_k: int) -> list[tuple[Chunk, float]]:
        if self._retriever is None or not self._chunks:
            logger.warning("BM25 index is empty — returning no results")
            return []

        query_tokens = bm25s.tokenize(query, stopwords="en", stemmer=None)
        results, scores = self._retriever.retrieve(
            query_tokens, corpus=None, k=min(top_k, len(self._chunks))
        )
        output: list[tuple[Chunk, float]] = []
        for idx, score in zip(results[0], scores[0]):
            output.append((self._chunks[int(idx)], float(score)))
        return output
