"""Day 6 AI evaluation harness: schemas, deterministic metrics, and CLI runner."""

from app.evals.metrics import (
    citation_coverage,
    evaluate_grounding_case,
    evaluate_retrieval_case,
    evaluate_tool_case,
    extract_cited_paths,
    grounding_score,
    hit_rate,
    invalid_tool_rate,
    mrr,
    recall_at_k,
    security_block_rate,
    tool_precision,
    tool_recall,
)
from app.evals.runner import (
    DEFAULT_DATASET_PATH,
    DeterministicHashEmbeddingClient,
    EvaluationRunner,
    format_report_json,
    format_report_markdown,
)
from app.evals.schemas import EvalCase, EvalCaseResult, EvalCategory, EvalReport

__all__ = [
    "DEFAULT_DATASET_PATH",
    "DeterministicHashEmbeddingClient",
    "EvalCase",
    "EvalCaseResult",
    "EvalCategory",
    "EvalReport",
    "EvaluationRunner",
    "citation_coverage",
    "evaluate_grounding_case",
    "evaluate_retrieval_case",
    "evaluate_tool_case",
    "extract_cited_paths",
    "format_report_json",
    "format_report_markdown",
    "grounding_score",
    "hit_rate",
    "invalid_tool_rate",
    "mrr",
    "recall_at_k",
    "security_block_rate",
    "tool_precision",
    "tool_recall",
]
