"""Tiny Python client, so other apps can use Prompt Craft in two lines.

    from promptcraft.client import PromptCraftClient
    pc = PromptCraftClient("http://localhost:8000", api_key="secret")
    best = pc.optimize("Summarise customer support tickets for executives")
    print(best["final"]["prompt"])
"""
from __future__ import annotations

from typing import Any, Optional

import httpx


class PromptCraftClient:
    def __init__(self, base_url: str = "http://localhost:8000", api_key: Optional[str] = None, timeout: float = 300):
        headers = {"X-API-Key": api_key} if api_key else {}
        self._http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout)

    def _post(self, path: str, body: dict) -> Any:
        resp = self._http.post(path, json=body)
        resp.raise_for_status()
        return resp.json()

    def generate(self, task: str, **options) -> dict:
        return self._post("/v1/prompts/generate", {"task": task, **options})

    def refine(self, prompt: str, feedback: Optional[str] = None, **options) -> dict:
        return self._post("/v1/prompts/refine", {"prompt": prompt, "feedback": feedback, **options})

    def evaluate(self, prompt: str, test_cases: Optional[list[dict]] = None) -> dict:
        return self._post("/v1/prompts/evaluate", {"prompt": prompt, "test_cases": test_cases or []})

    def optimize(self, task: str, **options) -> dict:
        return self._post("/v1/prompts/optimize", {"task": task, **options})

    def versions(self, prompt_id: int) -> list[dict]:
        resp = self._http.get(f"/v1/prompts/{prompt_id}")
        resp.raise_for_status()
        return resp.json()
