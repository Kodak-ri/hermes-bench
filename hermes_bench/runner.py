"""Benchmark orchestration runner wiring suites, loop detection, hardware sampling, and evaluation."""

from __future__ import annotations

import re
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

from hermes_bench.backends.base import OpenAICompatibleBackend
from hermes_bench.hardware import (
    DEFAULT_SAMPLE_INTERVAL_S,
    MockHardwareSampler,
    PeriodicHardwareSampler,
    SystemHardwareSampler,
)
from hermes_bench.loop_detector import LoopDetector, run_loop_stress_suite
from hermes_bench.reporting.evaluator import evaluate_run
from hermes_bench.schemas import (
    HardwareSampler,
    ModelBackend,
    ModelProfile,
    RunReport,
    TaskResult,
)
from hermes_bench.tasks.code_edit import run_code_edit_suite
from hermes_bench.tasks.long_context import (
    run_long_context_suite,
    run_sustained_decode_suite,
)
from hermes_bench.tasks.tool_calling import run_tool_calling_suite


SCHEMA_VERSION = "1.0.0"
DEFAULT_SUITES: Tuple[str, ...] = (
    "tool_calling",
    "code_edit",
    "long_context",
    "sustained_decode",
    "loop_stress",
)


def _get_git_metadata(cwd: Optional[Path] = None) -> Tuple[str, str]:
    repo_root = cwd or Path(__file__).resolve().parent.parent
    branch = "unknown"
    commit = "unknown"
    try:
        b = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if b.returncode == 0 and b.stdout.strip():
            branch = b.stdout.strip()
        c = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        if c.returncode == 0 and c.stdout.strip():
            commit = c.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    return branch, commit


def _sanitize_run_id(raw: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", raw).strip("_")
    return cleaned or "run"


def _default_hardware_sampler(backend: ModelBackend, seed: int) -> HardwareSampler:
    preset = getattr(backend, "hardware_preset", None)
    if isinstance(preset, str) and preset:
        return MockHardwareSampler(preset=preset, seed=seed)
    if isinstance(backend, OpenAICompatibleBackend):
        return SystemHardwareSampler()
    return MockHardwareSampler(preset="rtx3060ti_in_budget", seed=seed)


def _sample_for_tasks(sampler: HardwareSampler, tasks: Sequence[TaskResult]) -> None:
    for task in tasks:
        if task.metrics:
            peak_ctx = max((m.context_tokens or m.prompt_tokens) for m in task.metrics)
        else:
            peak_ctx = int(task.details.get("context_tokens", 0) or 0)
        sampler.sample(context_tokens=peak_ctx)


def run_benchmark(
    backend: ModelBackend,
    profile: ModelProfile,
    *,
    hardware_sampler: Optional[HardwareSampler] = None,
    seed: int = 42,
    context_tokens: Optional[int] = None,
    fixture_dir: Optional[str] = None,
    run_id: Optional[str] = None,
    suites: Optional[Sequence[str]] = None,
    long_context_depths: Optional[List[float]] = None,
    hardware_sample_interval_s: float = DEFAULT_SAMPLE_INTERVAL_S,
) -> RunReport:
    """Execute the full Hermes benchmark suite and return a structured RunReport.

    Hardware is sampled from a background thread every
    ``hardware_sample_interval_s`` seconds (default 0.35s, inside the
    250-500 ms band) for the whole run, so peaks that only occur during a
    generation are recorded; explicit per-task samples are kept as well.
    """
    selected_suites = tuple(suites) if suites is not None else DEFAULT_SUITES
    target_ctx = profile.target_context_tokens if context_tokens is None else int(context_tokens)
    base_sampler = hardware_sampler if hardware_sampler is not None else _default_hardware_sampler(backend, seed)
    sampler = PeriodicHardwareSampler(base_sampler, interval_s=hardware_sample_interval_s)

    loop_detector = LoopDetector(
        max_reasoning_tokens=profile.max_reasoning_tokens,
        max_output_tokens=profile.max_output_tokens,
    )

    all_tasks: List[TaskResult] = []

    with sampler:
        # Initial idle/loaded-model sample, then background sampling runs
        # concurrently with every suite below.
        sampler.sample(context_tokens=0)

        if "tool_calling" in selected_suites:
            sampler.set_context_tokens(0)
            tc_tasks = run_tool_calling_suite(backend, loop_detector, seed=seed)
            all_tasks.extend(tc_tasks)
            _sample_for_tasks(sampler, tc_tasks)

        if "code_edit" in selected_suites:
            sampler.set_context_tokens(0)
            ce_tasks = run_code_edit_suite(
                backend,
                loop_detector,
                seed=seed,
                fixture_dir=fixture_dir,
            )
            all_tasks.extend(ce_tasks)
            _sample_for_tasks(sampler, ce_tasks)

        if "long_context" in selected_suites:
            # Tell the (mock) sampler the 64K load is active so background
            # samples during the suite reflect peak KV-cache pressure.
            sampler.set_context_tokens(target_ctx)
            lc_tasks = run_long_context_suite(
                backend,
                loop_detector,
                target_context_tokens=target_ctx,
                depths=long_context_depths,
                seed=seed,
            )
            all_tasks.extend(lc_tasks)
            _sample_for_tasks(sampler, lc_tasks)

        if "sustained_decode" in selected_suites:
            sampler.set_context_tokens(target_ctx)
            sd_tasks = run_sustained_decode_suite(
                backend,
                loop_detector,
                target_context_tokens=target_ctx,
                seed=seed,
                min_sustained_decode_tok_s=profile.min_sustained_decode_tok_s_at_64k,
            )
            all_tasks.extend(sd_tasks)
            _sample_for_tasks(sampler, sd_tasks)

        if "loop_stress" in selected_suites:
            sampler.set_context_tokens(0)
            ls_tasks = run_loop_stress_suite(backend, loop_detector, seed=seed)
            all_tasks.extend(ls_tasks)
            _sample_for_tasks(sampler, ls_tasks)

    hardware_summary = sampler.summarize(
        target_vram_mb=profile.target_vram_mb,
        target_ram_mb=profile.target_ram_mb,
    )

    overall_passed, gates, summary_metrics = evaluate_run(
        profile,
        all_tasks,
        hardware_summary,
        require_real_telemetry=isinstance(backend, OpenAICompatibleBackend),
    )
    summary_metrics["hardware_background_samples"] = sampler.background_samples
    summary_metrics["hardware_sample_interval_s"] = sampler.interval_s
    if sampler.errors:
        summary_metrics["hardware_sampler_errors"] = list(sampler.errors)
    git_branch, git_commit = _get_git_metadata()
    resolved_run_id = _sanitize_run_id(run_id or f"{profile.id}_{backend.name}_s{seed}")
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    return RunReport(
        schema_version=SCHEMA_VERSION,
        run_id=resolved_run_id,
        timestamp_utc=timestamp_utc,
        git_branch=git_branch,
        git_commit=git_commit,
        seed=seed,
        backend_name=backend.name,
        profile=profile,
        overall_passed=overall_passed,
        gates=gates,
        summary_metrics=summary_metrics,
        hardware_summary=hardware_summary,
        tasks=all_tasks,
    )
