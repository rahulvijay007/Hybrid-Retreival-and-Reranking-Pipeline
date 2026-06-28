"""
Generate synthetic evaluation QA pairs from indexed chunks using Claude.

Usage:
    python scripts/generate_synthetic_eval.py --n 50 --output data/eval/synthetic.json
"""
from __future__ import annotations

import json
import os
import random
import sys

import anthropic
import click
from loguru import logger
from rich.console import Console

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.config import config
from src.retrieval.bm25_retriever import BM25Retriever

console = Console()

_PROMPT_TEMPLATE = """\
Read the following document excerpt and generate {n} question-answer pairs.
Each pair must satisfy:
  - The question can ONLY be answered using this excerpt.
  - The answer is a direct, factual statement drawn from the excerpt.
  - The question should sound like something a real user would ask.

Excerpt:
{text}

Respond with a JSON array (no markdown wrapper), each object having keys:
  "question": str
  "answer": str
"""


@click.command()
@click.option("--n", default=3, show_default=True, help="Questions per chunk.")
@click.option("--max-chunks", default=20, show_default=True, help="Max chunks to sample from.")
@click.option(
    "--output", default="data/eval/synthetic.json",
    show_default=True, help="Output path for synthetic eval set.",
)
def main(n: int, max_chunks: int, output: str) -> None:
    bm25 = BM25Retriever()
    if not bm25._chunks:
        console.print("[red]No indexed chunks found. Run ingest.py first.[/red]")
        sys.exit(1)

    sample_chunks = random.sample(
        bm25._chunks, min(max_chunks, len(bm25._chunks))
    )

    client = anthropic.Anthropic(api_key=config.anthropic_api_key)
    synthetic: list[dict] = []

    for i, chunk in enumerate(sample_chunks, 1):
        console.print(f"Generating from chunk {i}/{len(sample_chunks)}...")
        try:
            resp = client.messages.create(
                model=config.anthropic_model,
                max_tokens=512,
                messages=[{
                    "role": "user",
                    "content": _PROMPT_TEMPLATE.format(n=n, text=chunk.text[:1500]),
                }],
            )
            pairs = json.loads(resp.content[0].text)
            for pair in pairs:
                synthetic.append({
                    "query": pair["question"],
                    "expected_answer": pair["answer"],
                    "expected_chunk_ids": [chunk.id],
                    "notes": f"auto-generated from {chunk.id}",
                })
        except Exception as exc:
            logger.warning(f"Failed on chunk {chunk.id}: {exc}")
            continue

    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, "w", encoding="utf-8") as f:
        json.dump(synthetic, f, indent=2, ensure_ascii=False)

    console.print(f"[green]Saved {len(synthetic)} synthetic QA pairs to {output}[/green]")


if __name__ == "__main__":
    main()
