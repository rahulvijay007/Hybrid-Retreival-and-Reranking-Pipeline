from __future__ import annotations

import torch
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- API ---
    anthropic_api_key: str = Field(default="", alias="ANTHROPIC_API_KEY")

    # --- Models ---
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    anthropic_model: str = "claude-haiku-4-5"

    # --- Device: auto-detect CUDA, fall back to CPU ---
    device: str = Field(default="auto")

    @field_validator("device", mode="after")
    @classmethod
    def resolve_device(cls, v: str) -> str:
        if v == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return v

    # --- Chunking ---
    chunk_size: int = 400
    chunk_overlap: int = 50

    # --- Retrieval ---
    bm25_top_k: int = 20
    vector_top_k: int = 20
    rrf_k: int = 60
    min_similarity_threshold: float = 0.3
    dedup_cosine_threshold: float = 0.95

    # --- Reranking ---
    rerank_top_k: int = 5

    # --- Paths ---
    chroma_db_path: str = "data/chroma_db"
    bm25_index_path: str = "data/bm25_index"
    processed_data_path: str = "data/processed"
    eval_data_path: str = "data/eval"


config = Config()
