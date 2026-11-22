"""Runtime settings, read from environment variables (see .env.example)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class Settings:
    backend: str  # "ollama" (open-source LLMs, local) or "mock" (offline / tests)
    ollama_host: str
    model: str
    db_path: Path
    api_key: Optional[str]  # if set, every /v1 call must send X-API-Key
    target_score: float  # optimizer stops once overall score >= this (0-10)
    max_rounds: int


def get_settings() -> Settings:
    return Settings(
        backend=os.getenv("LLM_BACKEND", "ollama").lower(),
        ollama_host=os.getenv("OLLAMA_HOST", "http://localhost:11434").rstrip("/"),
        model=os.getenv("OLLAMA_MODEL", "llama3.1:8b"),
        db_path=Path(os.getenv("PROMPTCRAFT_DB", "data/promptcraft.db")),
        api_key=os.getenv("PROMPTCRAFT_API_KEY") or None,
        target_score=float(os.getenv("TARGET_SCORE", "8.5")),
        max_rounds=int(os.getenv("MAX_ROUNDS", "3")),
    )
