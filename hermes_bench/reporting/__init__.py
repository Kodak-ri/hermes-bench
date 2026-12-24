"""Cutoff gate evaluation and comparative Markdown/JSON reporting."""

from hermes_bench.reporting.comparator import (
    compare_runs,
    load_run_report,
    render_comparison_markdown,
    render_run_markdown,
    save_run_report,
)
from hermes_bench.reporting.evaluator import evaluate_run

__all__ = [
    "compare_runs",
    "evaluate_run",
    "load_run_report",
    "render_comparison_markdown",
    "render_run_markdown",
    "save_run_report",
]
