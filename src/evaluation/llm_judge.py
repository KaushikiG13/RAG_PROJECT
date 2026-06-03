from __future__ import annotations

import json
import re
from typing import Any

from src.utils.vertex_init import get_gemini_client


def judge_answer(
    question: str,
    answer: str,
    ground_truth: str,
    context_snippets: list[str],
    client: Any | None = None,
) -> dict:
    client = client or get_gemini_client()
    context_str = "\n\n".join(context_snippets[:4])

    prompt = f"""You are an expert evaluator assessing a RAG system's answer quality.

QUESTION: {question}
GROUND TRUTH: {ground_truth}
GENERATED ANSWER: {answer}
RETRIEVED CONTEXT: {context_str}

Score the answer on four dimensions (0.0 = worst, 1.0 = best):
- correctness
- completeness
- groundedness
- clarity
- overall
- rationale
- verdict (excellent, good, acceptable, poor)

Respond ONLY with valid JSON. Example:
{{"correctness": 0.8, "completeness": 0.7, "groundedness": 0.9, "clarity": 0.8, "overall": 0.8, "rationale": "...", "verdict": "good"}}"""

    response = client.generate_content(
        prompt,
        generation_config={"temperature": 0.1, "max_output_tokens": 400},
    )

    raw = response.text.strip()
    raw = re.sub(r"^```json\s*", "", raw)
    raw = re.sub(r"^```\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)

    try:
        scores = json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if match:
            try:
                scores = json.loads(match.group())
            except json.JSONDecodeError:
                scores = _default_scores(f"Parse error: {raw[:200]}")
        else:
            scores = _default_scores(f"No JSON found: {raw[:200]}")

    scores["question"] = question
    scores["answer"] = answer
    scores["ground_truth"] = ground_truth
    return scores


def _default_scores(rationale: str) -> dict:
    return {
        "correctness": 0.0,
        "completeness": 0.0,
        "groundedness": 0.0,
        "clarity": 0.0,
        "overall": 0.0,
        "rationale": rationale,
        "verdict": "poor",
    }


def run_llm_judge_evaluation(
    evaluated_samples: list[dict],
    phase_name: str = "Phase 2",
) -> list[dict]:
    client = get_gemini_client()
    all_scores = []

    print(f"[llm_judge] Running LLM-as-Judge: {phase_name}")

    for sample in evaluated_samples:
        print(f"  Judging: {sample['question'][:60]}…")
        scores = judge_answer(
            question=sample["question"],
            answer=sample["answer"],
            ground_truth=sample["ground_truth"],
            context_snippets=sample.get("contexts", []),
            client=client,
        )
        scores["phase"] = phase_name
        all_scores.append(scores)

    metrics = ["correctness", "completeness", "groundedness", "clarity", "overall"]
    print(f"\nAggregate scores for {phase_name}:")
    for m in metrics:
        avg = sum(s.get(m, 0) for s in all_scores) / max(len(all_scores), 1)
        print(f"  {m:15s}: {avg:.4f}")

    return all_scores