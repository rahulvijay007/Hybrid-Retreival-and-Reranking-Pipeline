"""
Ingest documents from a directory into the RAG pipeline.

Usage:
    python scripts/ingest.py --input data/raw/ --source my_corpus
    python scripts/ingest.py --input data/raw/doc.txt
"""
from __future__ import annotations

import os
import sys

import click
from loguru import logger
from rich.console import Console

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.pipeline import RAGPipeline

console = Console()
SUPPORTED_EXTENSIONS = {".txt", ".md"}


@click.command()
@click.option(
    "--input", "-i", "input_path", required=True,
    help="Path to a file or directory of documents to ingest.",
)
@click.option(
    "--source", "-s", default=None,
    help="Source label for all documents (defaults to filename).",
)
def main(input_path: str, source: str | None) -> None:
    documents: list[dict] = []

    if os.path.isfile(input_path):
        paths = [input_path]
    elif os.path.isdir(input_path):
        paths = [
            os.path.join(input_path, f)
            for f in os.listdir(input_path)
            if os.path.splitext(f)[1].lower() in SUPPORTED_EXTENSIONS
        ]
    else:
        console.print(f"[red]Path not found: {input_path}[/red]")
        sys.exit(1)

    if not paths:
        console.print(f"[yellow]No supported files found in {input_path}[/yellow]")
        sys.exit(0)

    for path in paths:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        doc_source = source or os.path.splitext(os.path.basename(path))[0]
        documents.append({"text": text, "source": doc_source})
        logger.info(f"Loaded: {path} ({len(text)} chars)")

    console.print(f"[cyan]Ingesting {len(documents)} document(s)...[/cyan]")
    pipeline = RAGPipeline()
    result = pipeline.ingest(documents)

    console.print(
        f"[green]Done.[/green] "
        f"{result.n_documents} docs → {result.n_chunks} chunks in {result.elapsed_s:.2f}s"
    )


if __name__ == "__main__":
    main()
