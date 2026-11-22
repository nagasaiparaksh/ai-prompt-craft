"""Generate -> evaluate -> refine, plus the optimisation loop that chains them."""
from __future__ import annotations

import json
from typing import Optional, Sequence

from .evaluator import evaluate
from .llm import BaseLLM, LLMError
from .schemas import Evaluation, PromptSpec, TestCase

GENERATE_SYSTEM = (
    "You are a world-class prompt engineer. Write ONE complete, ready-to-use prompt that makes an "
    "LLM perform the requested task. It must include: a role, the task, relevant context, explicit "
    "constraints, the exact output format, and one short example. Do not answer the task yourself. "
    'Respond with JSON only: {"prompt": "<the prompt>"}'
)

REFINE_SYSTEM = (
    "You are a world-class prompt engineer. Improve the prompt by fixing every listed weakness while "
    "keeping its intent and everything that already works. Return the full improved prompt, not a "
    'diff. Respond with JSON only: {"prompt": "<the improved prompt>"}'
)


def _extract_prompt(raw: dict) -> str:
    text = raw.get("prompt")
    if not isinstance(text, str) or len(text.strip()) < 10:
        raise LLMError("model returned no usable 'prompt' field")
    return text.strip()


def generate_prompt(spec: PromptSpec, llm: BaseLLM) -> str:
    raw = llm.chat_json("generate", GENERATE_SYSTEM, f"<spec>{spec.model_dump_json()}</spec>", temperature=0.4)
    return _extract_prompt(raw)


def refine_prompt(
    prompt: str, evaluation: Evaluation, llm: BaseLLM,
    feedback: Optional[str] = None, spec: Optional[PromptSpec] = None,
) -> str:
    suggestions = [s.model_dump() for s in evaluation.suggestions]
    user = f"<prompt>{json.dumps(prompt)}</prompt>\n<suggestions>{json.dumps(suggestions)}</suggestions>"
    if spec:
        user += f"\n<spec>{spec.model_dump_json()}</spec>"
    if feedback:
        user += f"\nHuman feedback to apply: {feedback}"
    return _extract_prompt(llm.chat_json("refine", REFINE_SYSTEM, user, temperature=0.3))


def optimize(
    spec: PromptSpec, llm: BaseLLM, target: float, max_rounds: int,
    test_cases: Sequence[TestCase] = (),
) -> list[tuple[str, Evaluation]]:
    """Return every (prompt, evaluation) tried. The last entry is the best one found."""
    prompt = generate_prompt(spec, llm)
    evaluation = evaluate(prompt, llm, test_cases)
    history = [(prompt, evaluation)]
    for _ in range(max_rounds):
        if evaluation.overall >= target:
            break
        candidate = refine_prompt(prompt, evaluation, llm, spec=spec)
        cand_eval = evaluate(candidate, llm, test_cases)
        history.append((candidate, cand_eval))
        if cand_eval.overall <= evaluation.overall:  # no progress: stop instead of burning tokens
            break
        prompt, evaluation = candidate, cand_eval
    best = max(history, key=lambda h: h[1].overall)
    history = [h for h in history if h is not best] + [best]  # best last
    return history
