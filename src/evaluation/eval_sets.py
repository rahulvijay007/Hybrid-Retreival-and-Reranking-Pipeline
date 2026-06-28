from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from src.config import config


@dataclass
class EvalItem:
    query: str
    expected_answer: str
    expected_chunk_ids: list[str] = field(default_factory=list)
    set_type: str = "curated"
    notes: str = ""


def _load(filename: str, set_type: str) -> list[EvalItem]:
    path = os.path.join(config.eval_data_path, filename)
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        raw: list[dict] = json.load(f)
    return [
        EvalItem(
            query=r["query"],
            expected_answer=r.get("expected_answer", ""),
            expected_chunk_ids=r.get("expected_chunk_ids", []),
            set_type=set_type,
            notes=r.get("notes", ""),
        )
        for r in raw
    ]


def load_curated() -> list[EvalItem]:
    return _load("curated.json", "curated")


def load_synthetic() -> list[EvalItem]:
    return _load("synthetic.json", "synthetic")


def load_adversarial() -> list[EvalItem]:
    return _load("adversarial.json", "adversarial")


def load_all() -> list[EvalItem]:
    return load_curated() + load_synthetic() + load_adversarial()
