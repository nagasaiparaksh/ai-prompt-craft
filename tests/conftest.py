import pytest
from fastapi.testclient import TestClient

from promptcraft.api import create_app
from promptcraft.config import Settings
from promptcraft.llm import BaseLLM, MockLLM
from promptcraft.store import Store


def make_settings(tmp_path, api_key=None) -> Settings:
    return Settings(backend="mock", ollama_host="", model="mock", db_path=tmp_path / "t.db",
                    api_key=api_key, target_score=8.5, max_rounds=3)


@pytest.fixture
def client(tmp_path):
    settings = make_settings(tmp_path)
    return TestClient(create_app(settings, MockLLM(), Store(settings.db_path)))


class BrokenLLM(BaseLLM):
    name = "broken"

    def chat_json(self, task, system, user, temperature=0.3):
        from promptcraft.llm import LLMError
        raise LLMError("backend down")

    def complete(self, system, user, temperature=0.2):
        return ""
