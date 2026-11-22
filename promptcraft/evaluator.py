"""Prompt evaluation: transparent heuristics + an LLM judge + optional test cases."""
from __future__ import annotations

import re
from typing import Sequence

from .llm import BaseLLM, LLMError
from .schemas import Evaluation, Suggestion, TestCase, TestResult

CRITERIA = ["role", "clarity", "context", "constraints", "output_format", "examples"]

ADVICE = {
    "role": "Open with a role for the model, e.g. 'You are an expert ...'.",
    "clarity": "State the task in specific, unambiguous sentences; avoid vague words like 'stuff' or 'etc'.",
    "context": "Add context: who the audience is and what input the model will receive.",
    "constraints": "Add explicit constraints (what the model must, must not, and should avoid doing).",
    "output_format": "Specify the exact output format (structure, length, JSON/markdown/bullets).",
    "examples": "Include at least one short input/output example.",
}

_ROLE = re.compile(r"\b(you are|act as|your role is|as an? (expert|senior|experienced))\b", re.I)
_CONTEXT = re.compile(r"\b(context|background|audience|the reader|you will be given|the user (will|has) provide)", re.I)
_CONSTRAINT = re.compile(r"\b(must|do not|don't|never|only|at most|at least|no more than|avoid|exactly|limit)\b", re.I)
_FORMAT = re.compile(r"(output format|respond with|return (a|an|the|only)|format:|in json|as json|bullet|markdown|table)", re.I)
_EXAMPLE = re.compile(r"(\bexamples?\b|e\.g\.|for instance|\binput:|\boutput:)", re.I)
_VAGUE = re.compile(r"\b(stuff|things?|etc|somehow|whatever|good|nice)\b", re.I)


def heuristic_scores(prompt: str) -> dict[str, float]:
    n = len(prompt.strip())
    length_score = 2.0 if n < 40 else 6.0 if n < 120 else 10.0
    if n > 3000:
        length_score = 6.0
    clarity = max(0.0, length_score - 2.0 * len(_VAGUE.findall(prompt)))
    constraint_hits = len(_CONSTRAINT.findall(prompt))
    return {
        "role": 10.0 if _ROLE.search(prompt) else 0.0,
        "clarity": clarity,
        "context": 10.0 if _CONTEXT.search(prompt) else 0.0,
        "constraints": 10.0 if constraint_hits >= 2 else 6.0 if constraint_hits == 1 else 0.0,
        "output_format": 10.0 if _FORMAT.search(prompt) else 0.0,
        "examples": 10.0 if _EXAMPLE.search(prompt) else 0.0,
    }


JUDGE_SYSTEM = (
    "You are a strict prompt-engineering reviewer. Score the prompt on each criterion from 0 to 10: "
    "role, clarity, context, constraints, output_format, examples. Respond with JSON only: "
    '{"scores": {"role": n, "clarity": n, "context": n, "constraints": n, "output_format": n, '
    '"examples": n}, "suggestions": [{"criterion": "<name>", "advice": "<one sentence>"}]}'
)


def _judge(prompt: str, llm: BaseLLM) -> tuple[dict[str, float], list[dict]]:
    try:
        raw = llm.chat_json("judge", JUDGE_SYSTEM, f"<prompt>{prompt}</prompt>", temperature=0.0)
    except LLMError:
        return {}, []  # a failed judge degrades to heuristics-only rather than failing the request
    scores = {}
    for key, value in (raw.get("scores") or {}).items():
        if key in CRITERIA:
            try:
                scores[key] = max(0.0, min(10.0, float(value)))
            except (TypeError, ValueError):
                continue
    suggestions = [s for s in raw.get("suggestions", []) if isinstance(s, dict) and s.get("criterion") in CRITERIA]
    return scores, suggestions


def run_test_cases(prompt: str, cases: Sequence[TestCase], llm: BaseLLM) -> list[TestResult]:
    results = []
    for case in cases:
        output = llm.complete(prompt, case.input, temperature=0.0)
        missing = [s for s in case.expected_contains if s.lower() not in output.lower()]
        results.append(TestResult(input=case.input, output=output, passed=not missing, missing=missing))
    return results


def evaluate(prompt: str, llm: BaseLLM, test_cases: Sequence[TestCase] = ()) -> Evaluation:
    heur = heuristic_scores(prompt)
    judged, judge_suggestions = _judge(prompt, llm)
    criteria = {c: round(0.4 * heur[c] + 0.6 * judged[c], 1) if c in judged else heur[c] for c in CRITERIA}
    overall = sum(criteria.values()) / len(CRITERIA)

    tests = run_test_cases(prompt, test_cases, llm) if test_cases else []
    if tests:
        pass_rate = sum(t.passed for t in tests) / len(tests)
        overall = 0.8 * overall + 0.2 * (pass_rate * 10)

    suggestions = [Suggestion(criterion=c, advice=ADVICE[c]) for c in CRITERIA if criteria[c] < 7]
    seen = {s.criterion for s in suggestions}
    suggestions += [Suggestion(**s) for s in judge_suggestions if s["criterion"] not in seen and "advice" in s]
    for t in tests:
        if not t.passed:
            suggestions.append(Suggestion(
                criterion="clarity", advice=f"Output for {t.input!r} was missing: {', '.join(t.missing)}."))
    return Evaluation(overall=round(overall, 1), criteria=criteria, suggestions=suggestions, test_results=tests)
