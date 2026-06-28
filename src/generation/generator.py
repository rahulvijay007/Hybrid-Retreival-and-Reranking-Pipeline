from __future__ import annotations

from dataclasses import dataclass

import anthropic
from loguru import logger

from src.config import config
from src.preprocessing.chunker import Chunk

_SYSTEM_PROMPT = """\
You are a precise, grounded assistant. Follow these rules without exception:

1. Answer using ONLY the information in the numbered context chunks below.
2. After each factual claim, cite the chunk number in square brackets, e.g. [1] or [2].
3. If the answer cannot be found in the provided context, respond with exactly:
   "I cannot find this in the provided documents."
4. Do not speculate, infer beyond the context, or draw on external knowledge.
"""


@dataclass
class GenerationResult:
    answer: str
    cited_chunk_ids: list[str]
    input_tokens: int
    output_tokens: int


class Generator:
    """Grounded generation via Anthropic Messages API with structured citation prompt."""

    def __init__(self) -> None:
        if not config.anthropic_api_key:
            raise ValueError(
                "ANTHROPIC_API_KEY is not set. Add it to your .env file."
            )
        self._client = anthropic.Anthropic(api_key=config.anthropic_api_key)

    def generate(self, query: str, chunks: list[tuple[Chunk, float]]) -> GenerationResult:
        context_blocks = "\n\n".join(
            f"[{i + 1}] {chunk.text}\n"
            f"    (Source: {chunk.metadata.get('source', 'unknown')}, "
            f"Section: {chunk.metadata.get('section_title', 'N/A')})"
            for i, (chunk, _) in enumerate(chunks)
        )

        user_message = f"Context:\n{context_blocks}\n\nQuestion: {query}"

        logger.debug(f"Sending {len(chunks)} context chunks to {config.anthropic_model}")

        response = self._client.messages.create(
            model=config.anthropic_model,
            max_tokens=1024,
            system=_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_message}],
        )

        answer = response.content[0].text

        # Extract cited chunk indices from answer text [1], [2], etc.
        import re
        cited_indices = {int(m) - 1 for m in re.findall(r"\[(\d+)\]", answer)}
        cited_chunk_ids = [
            chunks[i][0].id
            for i in sorted(cited_indices)
            if 0 <= i < len(chunks)
        ]

        return GenerationResult(
            answer=answer,
            cited_chunk_ids=cited_chunk_ids,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
