"""SQLite version history for prompts."""
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from .schemas import Evaluation, PromptVersion

SCHEMA = """
CREATE TABLE IF NOT EXISTS prompts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS versions (
    prompt_id INTEGER NOT NULL REFERENCES prompts(id),
    version INTEGER NOT NULL,
    prompt TEXT NOT NULL,
    evaluation_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (prompt_id, version)
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path: str | Path = "data/promptcraft.db"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def new_prompt(self, task: Optional[str]) -> int:
        cur = self.conn.execute("INSERT INTO prompts (task, created_at) VALUES (?, ?)", (task, _now()))
        self.conn.commit()
        return int(cur.lastrowid)

    def exists(self, prompt_id: int) -> bool:
        return self.conn.execute("SELECT 1 FROM prompts WHERE id=?", (prompt_id,)).fetchone() is not None

    def add_version(self, prompt_id: int, prompt: str, evaluation: Evaluation) -> PromptVersion:
        row = self.conn.execute(
            "SELECT COALESCE(MAX(version), 0) + 1 AS v FROM versions WHERE prompt_id=?", (prompt_id,)
        ).fetchone()
        version = int(row["v"])
        self.conn.execute(
            "INSERT INTO versions (prompt_id, version, prompt, evaluation_json, created_at) VALUES (?,?,?,?,?)",
            (prompt_id, version, prompt, evaluation.model_dump_json(), _now()),
        )
        self.conn.commit()
        return PromptVersion(prompt_id=prompt_id, version=version, prompt=prompt, evaluation=evaluation)

    def versions(self, prompt_id: int) -> list[PromptVersion]:
        rows = self.conn.execute(
            "SELECT * FROM versions WHERE prompt_id=? ORDER BY version", (prompt_id,)
        ).fetchall()
        return [
            PromptVersion(prompt_id=r["prompt_id"], version=r["version"], prompt=r["prompt"],
                          evaluation=Evaluation.model_validate_json(r["evaluation_json"]))
            for r in rows
        ]
