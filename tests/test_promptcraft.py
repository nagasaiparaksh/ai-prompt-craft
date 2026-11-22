from fastapi.testclient import TestClient

from conftest import BrokenLLM, make_settings
from promptcraft.api import create_app
from promptcraft.engine import optimize
from promptcraft.evaluator import evaluate, heuristic_scores
from promptcraft.llm import BaseLLM, MockLLM, parse_json
from promptcraft.schemas import PromptSpec, TestCase
from promptcraft.store import Store

WEAK = "write something about dogs etc"
STRONG = (
    "You are an expert vet writer.\n\nContext: the audience is first-time dog owners.\n\n"
    "Constraints:\n- You must be accurate.\n- Do not give medical diagnoses.\n\n"
    "Output format: respond with a title and 5 bullet points.\n\nExample:\nInput: puppies\nOutput: ..."
)


def test_heuristics_separate_weak_from_strong():
    weak, strong = heuristic_scores(WEAK), heuristic_scores(STRONG)
    assert sum(strong.values()) > sum(weak.values()) + 30
    assert all(v == 10 for k, v in strong.items() if k != "clarity")
    assert weak["role"] == 0 and weak["examples"] == 0 and weak["clarity"] <= 2


def test_evaluate_suggests_fixes_for_weak_prompt():
    ev = evaluate(WEAK, MockLLM())
    assert ev.overall < 4
    assert {"role", "constraints", "output_format", "examples"} <= {s.criterion for s in ev.suggestions}
    assert evaluate(STRONG, MockLLM()).overall >= 9


def test_optimizer_improves_and_returns_best_last():
    spec = PromptSpec(task="Summarise customer support tickets for executives")
    history = optimize(spec, MockLLM(), target=8.5, max_rounds=3)
    scores = [e.overall for _, e in history]
    assert len(history) >= 2 and scores[-1] == max(scores) and scores[-1] >= 8.5
    assert scores[-1] > scores[0]


def test_optimizer_stops_when_no_progress():
    class Stubborn(MockLLM):
        def chat_json(self, task, system, user, temperature=0.3):
            if task == "refine":
                return {"prompt": "You are an expert assistant. Your task: same as before."}
            return super().chat_json(task, system, user, temperature)

    history = optimize(PromptSpec(task="Translate legal text"), Stubborn(), target=9.5, max_rounds=5)
    assert len(history) == 2  # first draft + one failed refinement, then it stopped


def test_test_cases_affect_score_and_feedback():
    class Echo(MockLLM):
        def complete(self, system, user, temperature=0.2):
            return "Paris is the capital."

    good = evaluate(STRONG, Echo(), [TestCase(input="capital of France?", expected_contains=["paris"])])
    bad = evaluate(STRONG, Echo(), [TestCase(input="capital of Spain?", expected_contains=["madrid"])])
    assert good.test_results[0].passed and not bad.test_results[0].passed
    assert good.overall > bad.overall
    assert any("madrid" in s.advice for s in bad.suggestions)


def test_judge_scores_blend_with_heuristics():
    class Judge(MockLLM):
        def chat_json(self, task, system, user, temperature=0.3):
            if task == "judge":
                return {"scores": {"role": 10, "bogus": 3}, "suggestions": [{"criterion": "clarity", "advice": "Be clearer."}]}
            return super().chat_json(task, system, user, temperature)

    ev = evaluate(WEAK, Judge())
    assert ev.criteria["role"] == 6.0  # 0.4*0 heuristic + 0.6*10 judge
    assert "bogus" not in ev.criteria


def test_api_generate_refine_versions(client):
    gen = client.post("/v1/prompts/generate", json={"task": "Explain Kubernetes to beginners"}).json()
    assert gen["version"] == 1 and "Kubernetes" in gen["prompt"]
    ref = client.post("/v1/prompts/refine", json={"prompt": gen["prompt"], "prompt_id": gen["prompt_id"]}).json()
    assert ref["version"] == 2 and ref["evaluation"]["overall"] > gen["evaluation"]["overall"]
    versions = client.get(f"/v1/prompts/{gen['prompt_id']}").json()
    assert [v["version"] for v in versions] == [1, 2]


def test_api_optimize_and_evaluate(client):
    out = client.post("/v1/prompts/optimize", json={"task": "Draft polite payment reminder emails", "target_score": 8}).json()
    assert out["reached_target"] and out["final"]["version"] == len(out["history"])
    ev = client.post("/v1/prompts/evaluate", json={"prompt": WEAK}).json()
    assert ev["overall"] < 4 and ev["suggestions"]


def test_api_validation_and_404(client):
    assert client.post("/v1/prompts/generate", json={"task": "hi"}).status_code == 422
    assert client.get("/v1/prompts/999").status_code == 404
    assert client.post("/v1/prompts/refine", json={"prompt": WEAK, "prompt_id": 999}).status_code == 404


def test_api_key_enforced(tmp_path):
    settings = make_settings(tmp_path, api_key="s3cret")
    c = TestClient(create_app(settings, MockLLM(), Store(settings.db_path)))
    body = {"prompt": WEAK}
    assert c.post("/v1/prompts/evaluate", json=body).status_code == 401
    assert c.post("/v1/prompts/evaluate", json=body, headers={"X-API-Key": "nope"}).status_code == 401
    assert c.post("/v1/prompts/evaluate", json=body, headers={"X-API-Key": "s3cret"}).status_code == 200
    assert c.get("/health").status_code == 200


def test_llm_outage_is_a_clean_502(tmp_path):
    settings = make_settings(tmp_path)
    c = TestClient(create_app(settings, BrokenLLM(), Store(settings.db_path)))
    r = c.post("/v1/prompts/generate", json={"task": "Explain recursion simply"})
    assert r.status_code == 502 and "backend down" in r.json()["detail"]


def test_parse_json_handles_chatter():
    assert parse_json('Sure! {"prompt": "x"} hope that helps') == {"prompt": "x"}


def test_web_ui_is_served(client):
    page = client.get("/")
    assert page.status_code == 200 and "prompt" in page.text and "Generate" in page.text
    assert client.get("/health").json()["status"] == "ok"
