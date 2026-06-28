"""
Run the evaluation suite against indexed documents.

Usage:
    python scripts/evaluate.py --set all
    python scripts/evaluate.py --set curated
    python scripts/evaluate.py --set adversarial
"""
from __future__ import annotations

import os
import sys

import click
from rich.console import Console

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.evaluation.eval_sets import load_adversarial, load_all, load_curated, load_synthetic
from src.evaluation.runner import EvalRunner
from src.pipeline import RAGPipeline

console = Console()

_LOADERS = {
    "curated": load_curated,
    "synthetic": load_synthetic,
    "adversarial": load_adversarial,
    "all": load_all,
}


@click.command()
@click.option(
    "--set", "-s", "eval_set",
    default="all",
    type=click.Choice(list(_LOADERS.keys())),
    show_default=True,
    help="Which evaluation set to run.",
)
def main(eval_set: str) -> None:
    items = _LOADERS[eval_set]()
    if not items:
        console.print(
            f"[yellow]No items found for eval set '{eval_set}'. "
            f"Populate data/eval/{eval_set}.json first.[/yellow]"
        )
        sys.exit(0)

    console.print(f"[cyan]Running '{eval_set}' eval ({len(items)} items)...[/cyan]")
    pipeline = RAGPipeline()
    runner = EvalRunner(pipeline)
    runner.run(items, set_label=eval_set)


if __name__ == "__main__":
    main()
