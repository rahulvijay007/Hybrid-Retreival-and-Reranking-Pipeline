from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass
from datetime import datetime

from loguru import logger
from rich.console import Console
from rich.table import Table

from src.evaluation.eval_sets import EvalItem
from src.evaluation.metrics import (
    LatencyBreakdown,
    RetrievalMetrics,
    context_recall,
    faithfulness_score,
    retrieval_precision,
)

console = Console()


@dataclass
class EvalReport:
    set_type: str
    n_items: int
    mean_faithfulness: float
    mean_context_recall: float
    mean_retrieval_precision: float
    mean_latency_retrieval_s: float
    mean_latency_reranking_s: float
    mean_latency_generation_s: float
    mean_latency_total_s: float
    per_item: list[RetrievalMetrics]


class EvalRunner:
    """Runs evaluation items through the pipeline and aggregates metrics."""

    def __init__(self, pipeline: "RAGPipeline") -> None:  # type: ignore[name-defined]
        self._pipeline = pipeline

    def run(self, items: list[EvalItem], set_label: str = "eval") -> EvalReport:
        if not items:
            logger.warning(f"No items in eval set '{set_label}'")
            return EvalReport(
                set_type=set_label,
                n_items=0,
                mean_faithfulness=0.0,
                mean_context_recall=0.0,
                mean_retrieval_precision=0.0,
                mean_latency_retrieval_s=0.0,
                mean_latency_reranking_s=0.0,
                mean_latency_generation_s=0.0,
                mean_latency_total_s=0.0,
                per_item=[],
            )

        results: list[RetrievalMetrics] = []
        for i, item in enumerate(items, 1):
            logger.info(f"[{set_label}] Item {i}/{len(items)}: {item.query[:60]}...")
            result = self._pipeline.query(item.query)

            retrieved_ids = [c.id for c, _ in result.reranked_chunks]
            faith = faithfulness_score(
                result.answer, [c.text for c, _ in result.reranked_chunks]
            )
            recall = context_recall(retrieved_ids, item.expected_chunk_ids)
            precision = retrieval_precision(retrieved_ids, item.expected_chunk_ids)

            results.append(
                RetrievalMetrics(
                    faithfulness=faith,
                    context_recall=recall,
                    retrieval_precision=precision,
                    latency=result.latency,
                    query=item.query,
                    answer=result.answer,
                )
            )

        def _mean(vals: list[float]) -> float:
            return sum(vals) / len(vals) if vals else 0.0

        report = EvalReport(
            set_type=set_label,
            n_items=len(results),
            mean_faithfulness=_mean([r.faithfulness for r in results]),
            mean_context_recall=_mean([r.context_recall for r in results]),
            mean_retrieval_precision=_mean([r.retrieval_precision for r in results]),
            mean_latency_retrieval_s=_mean([r.latency.retrieval_s for r in results]),
            mean_latency_reranking_s=_mean([r.latency.reranking_s for r in results]),
            mean_latency_generation_s=_mean([r.latency.generation_s for r in results]),
            mean_latency_total_s=_mean([r.latency.total_s for r in results]),
            per_item=results,
        )

        self._print_report(report)
        self._save_report(report)
        return report

    def _print_report(self, report: EvalReport) -> None:
        table = Table(title=f"Eval Report — {report.set_type} ({report.n_items} items)")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")

        table.add_row("Faithfulness", f"{report.mean_faithfulness:.3f}")
        table.add_row("Context Recall", f"{report.mean_context_recall:.3f}")
        table.add_row("Retrieval Precision", f"{report.mean_retrieval_precision:.3f}")
        table.add_row("Latency — Retrieval", f"{report.mean_latency_retrieval_s:.3f}s")
        table.add_row("Latency — Reranking", f"{report.mean_latency_reranking_s:.3f}s")
        table.add_row("Latency — Generation", f"{report.mean_latency_generation_s:.3f}s")
        table.add_row("Latency — Total", f"{report.mean_latency_total_s:.3f}s")

        console.print(table)

    def _save_report(self, report: EvalReport) -> None:
        from src.config import config
        os.makedirs(config.eval_data_path, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(config.eval_data_path, f"results_{report.set_type}_{ts}.json")

        serializable = asdict(report)
        # Convert LatencyBreakdown objects within per_item
        with open(path, "w", encoding="utf-8") as f:
            json.dump(serializable, f, indent=2, default=str)
        logger.info(f"Eval report saved to {path}")
