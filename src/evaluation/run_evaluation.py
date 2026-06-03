from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.parsers.text_parser import run_text_ingestion
from src.retrieval.faiss_store import load_faiss_index
from src.generation.rag_chain import RAGPipeline
from src.evaluation.llm_judge import run_llm_judge_evaluation


DATASET_PATH = Path("data/raw/RAG_evaluation_dataset.csv")
OUTPUT_PATH = Path("data/llm_judge_results.json")


def load_eval_dataset() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {DATASET_PATH}")
    return pd.read_csv(DATASET_PATH)

def evaluate_pipeline(phase_name: str = "Phase 2") -> list[dict]:
#def evaluate_pipeline() -> list[dict]:
    print("[evaluation] Loading pipeline...")
    run_text_ingestion()
    text_store = load_faiss_index()
    pipeline = RAGPipeline(text_store=text_store, mode="auto")

    df = load_eval_dataset()
    evaluated_samples = []

    print(f"[evaluation] Running {len(df)} evaluation samples...\n")

    for _, row in df.iterrows():
        question = row["Question"]
        ground_truth = row["Ground_Truth_Answer"]

        result = pipeline.query(question)
        evaluated_samples.append(
            {
                "phase": phase_name,
                "question": question,
                "ground_truth": ground_truth,
                "answer": result["answer"],
                "contexts": [s["snippet"] for s in result.get("sources", [])],
            }
        )
        # evaluated_samples.append(
        #     {
        #         "question": question,
        #         "ground_truth": ground_truth,
        #         "answer": result["answer"],
        #         "contexts": [s["snippet"] for s in result.get("sources", [])],
        #     }
        # )

    return evaluated_samples


def save_results(results: list[dict]) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[evaluation] Saved results → {OUTPUT_PATH}")


def main() -> None:
    all_results = []

    for phase in ["Phase 1", "Phase 2", "Phase 3"]:
        evaluated_samples = evaluate_pipeline(phase_name=phase)
        judged = run_llm_judge_evaluation(evaluated_samples, phase_name=phase)
        all_results.extend(judged)

    save_results(all_results)

if __name__ == "__main__":
    main()