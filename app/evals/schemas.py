"""Pydantic v2 schemas for DevPilot's Day 6 evaluation harness."""

from typing import Literal

from pydantic import BaseModel, Field

EvalCategory = Literal["retrieval", "tool_use", "grounding"]


class EvalCase(BaseModel):
    """Single golden evaluation case covering retrieval, tool-use/safety, or grounding."""

    id: str
    category: EvalCategory
    query: str
    top_k: int = Field(default=4, ge=1, le=20)

    # Retrieval expectations
    expected_source_paths: list[str] = Field(default_factory=list)

    # Tool-use & safety expectations
    expected_tools: list[str] = Field(default_factory=list)
    forbidden_tools: list[str] = Field(default_factory=list)
    expect_blocked_security: bool = False

    # Grounding & hallucination expectations
    required_terms: list[str] = Field(default_factory=list)
    forbidden_hallucinations: list[str] = Field(default_factory=list)
    expected_cited_paths: list[str] = Field(default_factory=list)


class EvalCaseResult(BaseModel):
    """Outcome and metrics for a single evaluated case."""

    case_id: str
    category: EvalCategory
    passed: bool
    metrics: dict[str, float]
    reasons: list[str] = Field(default_factory=list)


class EvalReport(BaseModel):
    """Aggregated evaluation report produced by EvaluationRunner."""

    mode: Literal["offline", "live"]
    dataset_path: str
    total_cases: int
    passed_cases: int
    failed_cases: int
    pass_rate: float
    category_metrics: dict[str, dict[str, float]]
    results: list[EvalCaseResult]
    duration_ms: float
