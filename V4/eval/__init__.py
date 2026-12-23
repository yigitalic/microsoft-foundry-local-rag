"""Public API surface for the V4.0 RAG evaluation and benchmarking layer."""

from V4.eval.evaluator import RAGEvaluator, build_default_eval_cases

__all__ = [
    "build_default_eval_cases",
    "RAGEvaluator",
]
