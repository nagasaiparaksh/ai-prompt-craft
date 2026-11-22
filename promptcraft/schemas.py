"""Request/response contracts for the API and the Python client."""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field


class PromptSpec(BaseModel):
    """What the caller wants the prompt to achieve."""

    task: str = Field(min_length=5, description="What the final prompt should make an LLM do")
    audience: Optional[str] = None
    tone: Optional[str] = None
    output_format: Optional[str] = None
    constraints: list[str] = Field(default_factory=list)


class TestCase(BaseModel):
    __test__ = False  # not a pytest class
    input: str
    expected_contains: list[str] = Field(default_factory=list)


class TestResult(BaseModel):
    __test__ = False
    input: str
    output: str
    passed: bool
    missing: list[str] = Field(default_factory=list)


class Suggestion(BaseModel):
    criterion: str
    advice: str


class Evaluation(BaseModel):
    overall: float = Field(ge=0, le=10)
    criteria: dict[str, float]
    suggestions: list[Suggestion]
    test_results: list[TestResult] = Field(default_factory=list)


class PromptVersion(BaseModel):
    prompt_id: int
    version: int
    prompt: str
    evaluation: Evaluation


class GenerateRequest(PromptSpec):
    pass


class RefineRequest(BaseModel):
    prompt: str = Field(min_length=5)
    feedback: Optional[str] = Field(default=None, description="Extra instructions from a human")
    prompt_id: Optional[int] = Field(default=None, description="Append as a new version of this prompt")
    test_cases: list[TestCase] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    prompt: str = Field(min_length=5)
    test_cases: list[TestCase] = Field(default_factory=list)


class OptimizeRequest(PromptSpec):
    target_score: Optional[float] = Field(default=None, ge=0, le=10)
    max_rounds: Optional[int] = Field(default=None, ge=0, le=10)
    test_cases: list[TestCase] = Field(default_factory=list)


class OptimizeResponse(BaseModel):
    prompt_id: int
    reached_target: bool
    final: PromptVersion
    history: list[PromptVersion]
