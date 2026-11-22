"""FastAPI service so any app can plug prompt optimisation into its own workflow."""
from __future__ import annotations

import secrets
import threading
from typing import Optional

from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.staticfiles import StaticFiles

from .config import Settings, get_settings
from .engine import generate_prompt, optimize, refine_prompt
from .evaluator import evaluate
from .llm import BaseLLM, LLMError, build_llm
from .schemas import (
    Evaluation, EvaluateRequest, GenerateRequest, OptimizeRequest, OptimizeResponse,
    PromptSpec, PromptVersion, RefineRequest,
)
from .store import Store


def create_app(
    settings: Optional[Settings] = None, llm: Optional[BaseLLM] = None, store: Optional[Store] = None
) -> FastAPI:
    settings = settings or get_settings()
    llm = llm or build_llm(settings)
    store = store or Store(settings.db_path)
    lock = threading.Lock()  # one shared SQLite connection: serialise store access

    def require_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        if settings.api_key and not secrets.compare_digest(x_api_key or "", settings.api_key):
            raise HTTPException(401, "Missing or invalid X-API-Key")

    app = FastAPI(title="AI Prompt Craft", version="1.0.0")

    @app.exception_handler(LLMError)
    async def llm_error_handler(_request, exc: LLMError):
        from fastapi.responses import JSONResponse

        return JSONResponse(status_code=502, content={"detail": f"LLM backend error: {exc}"})

    @app.get("/health")
    def health():
        return {"status": "ok", "llm": llm.name}

    api = dict(dependencies=[Depends(require_key)])

    @app.post("/v1/prompts/generate", response_model=PromptVersion, **api)
    def generate(req: GenerateRequest):
        spec = PromptSpec(**req.model_dump())
        prompt = generate_prompt(spec, llm)
        evaluation = evaluate(prompt, llm)
        with lock:
            return store.add_version(store.new_prompt(spec.task), prompt, evaluation)

    @app.post("/v1/prompts/evaluate", response_model=Evaluation, **api)
    def evaluate_prompt(req: EvaluateRequest):
        return evaluate(req.prompt, llm, req.test_cases)

    @app.post("/v1/prompts/refine", response_model=PromptVersion, **api)
    def refine(req: RefineRequest):
        with lock:
            if req.prompt_id is not None and not store.exists(req.prompt_id):
                raise HTTPException(404, f"Unknown prompt_id {req.prompt_id}")
        current = evaluate(req.prompt, llm, req.test_cases)
        improved = refine_prompt(req.prompt, current, llm, feedback=req.feedback)
        evaluation = evaluate(improved, llm, req.test_cases)
        with lock:
            pid = req.prompt_id if req.prompt_id is not None else store.new_prompt(None)
            return store.add_version(pid, improved, evaluation)

    @app.post("/v1/prompts/optimize", response_model=OptimizeResponse, **api)
    def optimise(req: OptimizeRequest):
        spec = PromptSpec(**req.model_dump(include=set(PromptSpec.model_fields)))
        target = req.target_score if req.target_score is not None else settings.target_score
        rounds = req.max_rounds if req.max_rounds is not None else settings.max_rounds
        history = optimize(spec, llm, target, rounds, req.test_cases)
        with lock:
            pid = store.new_prompt(spec.task)
            versions = [store.add_version(pid, p, e) for p, e in history]
        final = versions[-1]
        return OptimizeResponse(
            prompt_id=pid, reached_target=final.evaluation.overall >= target, final=final, history=versions
        )

    @app.get("/v1/prompts/{prompt_id}", response_model=list[PromptVersion], **api)
    def versions(prompt_id: int):
        with lock:
            found = store.versions(prompt_id)
        if not found:
            raise HTTPException(404, f"Unknown prompt_id {prompt_id}")
        return found

    app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="ui")
    return app


def app_factory() -> FastAPI:  # uvicorn promptcraft.api:app_factory --factory
    return create_app()
