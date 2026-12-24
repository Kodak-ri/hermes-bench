"""Task suite package exports for hermes_bench."""

from __future__ import annotations

__all__ = [
    "run_tool_calling_suite",
    "run_code_edit_suite",
    "run_long_context_suite",
    "run_sustained_decode_suite",
]


def __getattr__(name: str):
    if name == "run_tool_calling_suite":
        from hermes_bench.tasks.tool_calling import run_tool_calling_suite

        return run_tool_calling_suite
    if name == "run_code_edit_suite":
        from hermes_bench.tasks.code_edit import run_code_edit_suite

        return run_code_edit_suite
    if name == "run_long_context_suite":
        from hermes_bench.tasks.long_context import run_long_context_suite

        return run_long_context_suite
    if name == "run_sustained_decode_suite":
        from hermes_bench.tasks.long_context import run_sustained_decode_suite

        return run_sustained_decode_suite
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
