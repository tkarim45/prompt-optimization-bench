"""prompt-optimization-bench — do automatically-optimized prompts (bootstrap few-shot selection,
instruction search) beat a bare or hand-written prompt? Measured as held-out accuracy lift on a
support-ticket routing task with an org-specific labeling convention, on real Claude (Bedrock)."""
from .benchmark import format_report, run

__all__ = ["run", "format_report"]
