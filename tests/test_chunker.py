import pytest
import tiktoken

from src.preprocessing.chunker import Chunk, chunk_document


ENC = tiktoken.get_encoding("cl100k_base")

SAMPLE_TEXT = " ".join([f"word{i}" for i in range(1200)])


def test_chunk_sizes_within_limit():
    chunks = chunk_document(SAMPLE_TEXT, metadata={"source": "test"}, chunk_size=400, overlap=50)
    for chunk in chunks:
        token_count = len(ENC.encode(chunk.text))
        assert token_count <= 400, f"Chunk exceeded limit: {token_count} tokens"


def test_chunk_overlap_preserves_boundary_content():
    # Build a text where we can verify overlap: two clearly distinct sections
    section_a = " ".join([f"alpha{i}" for i in range(400)])
    section_b = " ".join([f"beta{i}" for i in range(400)])
    text = section_a + " " + section_b
    chunks = chunk_document(text, metadata={"source": "test"}, chunk_size=400, overlap=50)
    # The boundary chunk should contain tokens from both sections or at minimum
    # adjacent chunks should share some tokens (overlap)
    assert len(chunks) >= 2
    # Check that token spans overlap
    c0_end = chunks[0].metadata["token_end"]
    c1_start = chunks[1].metadata["token_start"]
    assert c0_end > c1_start, "No token overlap between consecutive chunks"


def test_metadata_attached_to_all_chunks():
    chunks = chunk_document(
        SAMPLE_TEXT,
        metadata={"source": "myfile", "section_title": "Intro", "creation_date": "2025-01-01"},
        chunk_size=400,
        overlap=50,
    )
    for chunk in chunks:
        assert chunk.metadata["source"] == "myfile"
        assert chunk.metadata["section_title"] == "Intro"
        assert "chunk_index" in chunk.metadata
        assert "total_chunks" in chunk.metadata


def test_total_chunks_correct():
    chunks = chunk_document(SAMPLE_TEXT, metadata={"source": "test"}, chunk_size=400, overlap=50)
    expected_total = len(chunks)
    for chunk in chunks:
        assert chunk.metadata["total_chunks"] == expected_total


def test_empty_text_returns_no_chunks():
    chunks = chunk_document("", metadata={"source": "empty"})
    assert chunks == []


def test_chunk_ids_are_unique():
    chunks = chunk_document(SAMPLE_TEXT, metadata={"source": "test"}, chunk_size=400, overlap=50)
    ids = [c.id for c in chunks]
    assert len(ids) == len(set(ids)), "Chunk IDs are not unique"
