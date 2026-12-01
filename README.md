
# AI Prompt Craft

Stop writing prompts by trial and error. Describe what you want, and Prompt Craft **generates,
refines and evaluates** a prompt automatically using open-source LLMs. It is packaged as a REST API
(plus a tiny Python client), so other apps and workflows can plug prompt optimisation into their own
products.

**Stack:** Python, Ollama, FastAPI, LLMs

## How it works

```mermaid
flowchart LR
    S[Task spec] --> G[generate]
    G --> E[evaluate<br/>heuristics + LLM judge + test cases]
    E -->|score >= target| D[Best prompt]
    E -->|weaknesses| R[refine]
    R --> E
```

1. **Generate:** a prompt-engineer meta-prompt writes a complete prompt (role, context, constraints,
   output format, example) from your task, audience, tone and constraints.
2. **Evaluate:** each prompt is scored 0-10 on six criteria (role, clarity, context, constraints,
   output format, examples). Transparent heuristics are blended with an LLM judge, and you can add
   **test cases** (`input` plus `expected_contains`) that actually run the prompt through the model.
3. **Refine:** the weaknesses become concrete instructions for an improvement pass.
4. **Optimise:** loops 2-3 until the target score is reached. It stops early if a refinement makes no progress,
   and always returns the best version found. Every version is stored in SQLite.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt

# 1. try it with no model (deterministic mock LLM)
export LLM_BACKEND=mock
python -m promptcraft.cli optimize "Summarise support tickets for executives" --audience "VP of Support"

# 2. run it for real with an open-source model
ollama pull llama3.1:8b
unset LLM_BACKEND
python -m promptcraft.cli optimize "Write SQL from plain-English questions" --format "SQL only"
python -m promptcraft.cli evaluate --file my_prompt.txt
```

## Web UI

```bash
python -m promptcraft.cli serve --port 8000     # open http://localhost:8000
```

Describe a task, set a target score, and watch the versions improve. Click any version to inspect its prompt
and the six criterion scores, copy it, or refine it further with your own feedback. The **Evaluate** tab
scores a prompt you already have. If the server uses `PROMPTCRAFT_API_KEY`, type the key in the header box.

## Use it as an API

```bash
python -m promptcraft.cli serve --port 8000      # docs at http://localhost:8000/docs
# or: docker compose up --build   (starts Ollama + the API)
```

| Endpoint | Purpose |
|---|---|
| `POST /v1/prompts/generate` | task spec -> new prompt (version 1) plus its evaluation |
| `POST /v1/prompts/evaluate` | score any prompt, optionally with `test_cases` |
| `POST /v1/prompts/refine` | improve a prompt (optional human `feedback`, optional `prompt_id` to append a version) |
| `POST /v1/prompts/optimize` | full generate -> evaluate -> refine loop with history |
| `GET /v1/prompts/{id}` | version history |
| `GET /health` | liveness and active LLM |

Set `PROMPTCRAFT_API_KEY` to require an `X-API-Key` header on every `/v1` call. LLM outages return a
clean `502`.

```python
from promptcraft.client import PromptCraftClient

pc = PromptCraftClient("http://localhost:8000")
result = pc.optimize("Draft polite payment reminder emails", target_score=8.5)
print(result["final"]["prompt"], result["final"]["evaluation"]["overall"])
```

## Configuration

See `.env.example`: `LLM_BACKEND`, `OLLAMA_MODEL`, `TARGET_SCORE`, `MAX_ROUNDS`, `PROMPTCRAFT_DB`,
`PROMPTCRAFT_API_KEY`. Run the tests with `pytest`.

## License

MIT
