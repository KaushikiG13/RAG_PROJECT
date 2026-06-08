from __future__ import annotations

import json
import re
from typing import Any

from src.utils.vertex_init import get_gemini_client


def _extract_json_from_text(raw: str) -> dict | None:
    """Try to recover a JSON object from noisy LLM output.

    Strategy:
    - Try direct json.loads
    - Search for the first '{' and then try progressively larger suffixes ending at subsequent '}' positions
    - As a last resort, try to fix common issues (smart quotes -> straight) and retry
    Returns parsed dict or None.
    """
    try:
        return json.loads(raw)
    except Exception:
        pass

    # Find the first '{'
    start = raw.find("{")
    if start == -1:
        return None

    # Try closing brace positions from right to left for a likely complete JSON
    ends = [m.start() for m in re.finditer(r"\}", raw)]
    for end_idx in ends[::-1]:
        if end_idx <= start:
            continue
        candidate = raw[start:end_idx + 1]
        try:
            return json.loads(candidate)
        except Exception:
            # try simple fixes: smart quotes and trailing commas
            fixed = candidate.replace("“", '"').replace("”", '"').replace("'", '"')
            fixed = re.sub(r",\s*\}", "}", fixed)
            fixed = re.sub(r",\s*\]", "]", fixed)
            try:
                return json.loads(fixed)
            except Exception:
                continue

    return None

def judge_answer(
    question: str,
    answer: str,
    ground_truth: str,
    context_snippets: list[str],
    client: Any | None = None,
) -> dict:
    client = client or get_gemini_client()
    context_str = "\n\n".join(context_snippets[:4])

    prompt = f"""
You are an expert evaluator assessing a RAG system's answer quality.

QUESTION: {question}
GROUND TRUTH:
{ground_truth}

GENERATED ANSWER:
{answer}

RETRIEVED CONTEXT:
{context_str}

Evaluate the generated answer against the ground truth and retrieved context.

Score each metric from 0.0 to 1.0:

- correctness
- completeness
- groundedness
- clarity
- overall

Also provide:
- rationale
- verdict (excellent, good, acceptable, poor)

Return ONLY a valid JSON object.

Do not include:
- markdown
- explanations
- code fences
- text before JSON
- text after JSON

Required format:

{{
  "correctness": 0.0,
  "completeness": 0.0,
  "groundedness": 0.0,
  "clarity": 0.0,
  "overall": 0.0,
  "rationale": "string",
  "verdict": "excellent"
}}
"""

    response = client.generate_content(
        prompt,
        generation_config={
            "temperature": 0.1,
            "max_output_tokens": 400,
        },
    )

    raw = response.text.strip()

    # Remove common markdown fences
    raw = raw.replace("```json", "")
    raw = raw.replace("```", "").strip()

    scores = _extract_json_from_text(raw)
    if scores is None:
        scores = _default_scores(f"No JSON could be recovered from judge output: {raw[:400]}")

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