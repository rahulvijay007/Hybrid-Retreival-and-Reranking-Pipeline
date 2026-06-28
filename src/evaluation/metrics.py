from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class LatencyBreakdown:
    retrieval_s: float = 0.0
    reranking_s: float = 0.0
    generation_s: float = 0.0

    @property
    def total_s(self) -> float:
        return self.retrieval_s + self.reranking_s + self.generation_s


@dataclass
class RetrievalMetrics:
    faithfulness: float
    context_recall: float
    retrieval_precision: float
    latency: LatencyBreakdown
    query: str = ""
    answer: str = ""
    notes: str = ""


def faithfulness_score(answer: str, retrieved_chunks: list[str]) -> float:
    """
    Heuristic faithfulness: fraction of answer sentences that share at least
    one non-trivial token (>3 chars) with the retrieved context.

    A production system would use an NLI model here; this lightweight version
    is sufficient for catching obvious hallucinations during development.
    """
    sentences = [s.strip() for s in re.split(r"[.!?]", answer) if len(s.strip()) > 10]
    if not sentences:
        return 1.0  # Empty or trivially short answers are not hallucinations

    combined_context = " ".join(retrieved_chunks).lower()
    context_tokens = set(re.findall(r"\b\w{4,}\b", combined_context))

    grounded = 0
    for sentence in sentences:
        sentence_tokens = set(re.findall(r"\b\w{4,}\b", sentence.lower()))
        if sentence_tokens & context_tokens:
            grounded += 1

    return grounded / len(sentences)


def context_recall(retrieved_ids: list[str], expected_ids: list[str]) -> float:
    """Fraction of expected chunks that were retrieved. |R ∩ E| / |E|"""
    if not expected_ids:
        return 1.0
    retrieved_set = set(retrieved_ids)
    expected_set = set(expected_ids)
    return len(retrieved_set & expected_set) / len(expected_set)


def retrieval_precision(retrieved_ids: list[str], relevant_ids: list[str]) -> float:
    """Fraction of retrieved chunks that are relevant. |R ∩ E| / |R|"""
    if not retrieved_ids:
        return 0.0
    retrieved_set = set(retrieved_ids)
    relevant_set = set(relevant_ids)
    return len(retrieved_set & relevant_set) / len(retrieved_set)
