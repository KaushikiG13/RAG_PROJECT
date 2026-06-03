from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.generation.rag_chain import RAGPipeline


def load_eval_dataset(path: str | Path = "tests/eval_dataset.json") -> list[dict]:
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def run_baseline_eval(
    pipeline: RAGPipeline,
    dataset_path: str | Path = "tests/eval_dataset.json",
) -> list[dict[str, Any]]:
    dataset = load_eval_dataset(dataset_path)
    results: list[dict[str, Any]] = []

    print(f"[eval] Running baseline evaluation on {len(dataset)} questions …")

    for sample in dataset:
        question = sample["question"]
        ground_truth = sample["ground_truth"]

        response = pipeline.query(question)

        results.append(
            {
                "phase": sample.get("phase", "unknown"),
                "question": question,
                "ground_truth": ground_truth,
                "answer": response["answer"],
                "contexts": [s["snippet"] for s in response["sources"]],
                "sources": response["sources"],
            }
        )

    return results


def save_eval_results(
    results: list[dict],
    out_path: str | Path = "tests/eval_results.json",
) -> None:
    out_path = Path(out_path)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[eval] Saved evaluation results → {out_path}")