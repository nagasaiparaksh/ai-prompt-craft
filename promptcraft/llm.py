"""LLM access: Ollama (open-source models) and a deterministic mock for offline use and tests."""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .config import Settings


class LLMError(RuntimeError):
    pass


def parse_json(text: str) -> dict[str, Any]:
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, re.S)
        if not match:
            raise LLMError(f"model did not return JSON: {text[:120]!r}")
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise LLMError(f"invalid JSON from model: {exc}") from exc
    if not isinstance(data, dict):
        raise LLMError("model JSON must be an object")
    return data


class BaseLLM:
    name = "base"

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.3) -> dict:
        raise NotImplementedError

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        raise NotImplementedError


class OllamaLLM(BaseLLM):
    def __init__(self, host: str, model: str, timeout: float = 180):
        self.host, self.model, self.timeout = host, model, timeout
        self.name = f"ollama:{model}"

    def _chat(self, system: str, user: str, temperature: float, as_json: bool) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "options": {"temperature": temperature},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if as_json:
            payload["format"] = "json"
        try:
            resp = httpx.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Ollama request failed ({exc}). Is `ollama serve` running and "
                f"`ollama pull {self.model}` done?"
            ) from exc

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.3) -> dict:
        return parse_json(self._chat(system, user, temperature, as_json=True))

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        return self._chat(system, user, temperature, as_json=False)


def _tag(text: str, tag: str) -> Any:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.S)
    return json.loads(match.group(1)) if match else None


class MockLLM(BaseLLM):
    """Deterministic stand-in. It writes a deliberately minimal first draft and then adds exactly
    the sections the evaluator asks for, so the generate -> evaluate -> refine loop is demonstrable
    (and testable) without a model."""

    name = "mock"

    def chat_json(self, task: str, system: str, user: str, temperature: float = 0.3) -> dict:
        if task == "judge":
            return {"scores": {}, "suggestions": []}  # heuristics only
        if task == "generate":
            return {"prompt": self._generate(_tag(user, "spec"))}
        if task == "refine":
            return {"prompt": self._refine(_tag(user, "prompt"), _tag(user, "suggestions"), _tag(user, "spec"))}
        raise LLMError(f"mock cannot handle task {task!r}")

    def complete(self, system: str, user: str, temperature: float = 0.2) -> str:
        return f"[mock response] {user}"

    @staticmethod
    def _generate(spec: dict) -> str:
        parts = [f"You are an expert assistant. Your task: {spec['task'].strip()}"]
        if spec.get("audience"):
            parts.append(f"Context: the audience is {spec['audience']}.")
        if spec.get("tone"):
            parts.append(f"Use a {spec['tone']} tone.")
        if spec.get("constraints"):
            parts.append("Constraints:\n" + "\n".join(f"- {c}" for c in spec["constraints"]))
        if spec.get("output_format"):
            parts.append(f"Output format: {spec['output_format']}")
        return "\n\n".join(parts)

    @staticmethod
    def _refine(prompt: str, suggestions: list[dict], spec: dict | None) -> str:
        wanted = {s["criterion"] for s in suggestions or []}
        task = (spec or {}).get("task", "the task above")
        extra = {
            "role": f"You are an expert assistant specialised in: {task}",
            "context": "Context: the reader is a general audience; base your answer only on the "
                       "input the user provides.",
            "constraints": "Constraints:\n- You must stay accurate and never invent facts.\n"
                           "- Do not include information you are unsure about.\n- Keep it concise.",
            "output_format": "Output format: respond with a one-line summary followed by bullet points.",
            "examples": "Example:\nInput: <a short sample input>\nOutput: <a short sample answer>",
        }
        additions = [extra[c] for c in ("context", "constraints", "output_format", "examples") if c in wanted]
        body = prompt if "role" not in wanted else f"{extra['role']}\n\n{prompt}"
        return "\n\n".join([body, *additions])


def build_llm(settings: Settings) -> BaseLLM:
    if settings.backend == "mock":
        return MockLLM()
    if settings.backend == "ollama":
        return OllamaLLM(settings.ollama_host, settings.model)
    raise ValueError(f"Unknown LLM_BACKEND {settings.backend!r} (use 'ollama' or 'mock')")
