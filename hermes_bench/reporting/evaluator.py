"""Hard cutoff gate evaluator and summary metric aggregation for hermes_bench."""

from __future__ import annotations

import math
import re
import statistics
from typing import Any, Dict, List, Optional, Tuple

from hermes_bench.schemas import (
    GateResult,
    GenerationMetrics,
    HardwareSummary,
    ModelProfile,
    TaskResult,
)

MIN_QUALIFYING_CONTEXT_RATIO = 0.95
# Only a long generation proves sustained decode: short needle answers
# (~40 tokens) never qualify, however fast their burst rate looks.
MIN_QUALIFYING_DECODE_TOKENS = 512
DEEP_DEPTH_THRESHOLD = 0.50
ESTIMATED_PROMPT_TOLERANCE = 1.15

_DEPTH_ID_FLOAT_RE = re.compile(r"(?:depth[_-]?|d[_-]?)(0\.\d+|1\.0+)(?!\d)", re.IGNORECASE)
_DEPTH_ID_PCT_RE = re.compile(r"(?:depth[_-]?|d[_-]?)(\d{1,3})(?:pct|%)?(?:$|[^0-9])", re.IGNORECASE)


def _round_opt(value: Optional[float], digits: int = 4) -> Optional[float]:
    if value is None or not math.isfinite(value):
        return None
    return round(float(value), digits)


def _is_finite_positive(value: Any) -> bool:
    return (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and math.isfinite(value)
        and value > 0.0
    )


def _effective_context_tokens(task: TaskResult, m: GenerationMetrics) -> int:
    """Compute conservative effective context length for anti-spoofing 64K checks.

    Takes the minimum of reported ``context_tokens``, ``prompt_tokens`` (and
    ``prefill_tokens`` when positive), and caps against
    ``int(estimated_prompt_tokens * 1.15)`` whenever the task recorded an
    independent prompt-token estimate.
    """
    candidates: List[int] = [int(m.context_tokens), int(m.prompt_tokens)]
    if isinstance(m.prefill_tokens, int) and not isinstance(m.prefill_tokens, bool) and m.prefill_tokens > 0:
        candidates.append(int(m.prefill_tokens))
    effective = min(candidates)

    details = task.details or {}
    est = details.get("estimated_prompt_tokens")
    if isinstance(est, (int, float)) and not isinstance(est, bool) and math.isfinite(est) and est > 0:
        effective = min(effective, int(float(est) * ESTIMATED_PROMPT_TOLERANCE))

    return effective


def _metric_sustained_decode_tok_s(m: GenerationMetrics) -> float:
    """Compute a spoof-resistant sustained decode rate (tok/s) for one call.

    - Rejects non-positive / non-finite decode timing (`decode_ms <= 0`).
    - When ``chunk_decode_tok_s`` is present, takes the minimum window rate
      over the tail (second half) of the generation, also bounded by the
      overall window mean, so a model that bursts fast initially and
      throttles later cannot hide degradation behind early windows.
    - Caps the reported rate against physical timing ``decode_tokens / (decode_ms / 1000)``
      so prefill throughput cannot be passed off as decode throughput.
    """
    if not _is_finite_positive(m.decode_ms) or m.decode_tokens <= 0:
        return 0.0

    timing_tok_s = float(m.decode_tokens) / (float(m.decode_ms) / 1000.0)
    if not math.isfinite(timing_tok_s) or timing_tok_s <= 0.0:
        return 0.0

    if m.chunk_decode_tok_s:
        if any(not _is_finite_positive(x) for x in m.chunk_decode_tok_s):
            return 0.0
        chunks = [float(x) for x in m.chunk_decode_tok_s]
        tail = chunks[len(chunks) // 2 :] if len(chunks) >= 2 else chunks
        tail_min = min(tail)
        overall_mean = sum(chunks) / len(chunks)
        reported_rate = min(tail_min, overall_mean)
    else:
        if not _is_finite_positive(m.decode_tok_s):
            return 0.0
        reported_rate = float(m.decode_tok_s)

    return min(reported_rate, timing_tok_s)


def _extract_task_depths(task: TaskResult) -> List[float]:
    depths: List[float] = []
    details = task.details or {}

    raw_depth = details.get("depth")
    if isinstance(raw_depth, (int, float)) and not isinstance(raw_depth, bool) and math.isfinite(raw_depth):
        d = float(raw_depth)
        depths.append(d / 100.0 if d > 1.0 else d)

    raw_depths = details.get("depths")
    if isinstance(raw_depths, (list, tuple)):
        for item in raw_depths:
            if isinstance(item, (int, float)) and not isinstance(item, bool) and math.isfinite(item):
                d = float(item)
                depths.append(d / 100.0 if d > 1.0 else d)

    if not depths and task.task_id:
        m_float = _DEPTH_ID_FLOAT_RE.search(task.task_id)
        if m_float:
            depths.append(float(m_float.group(1)))
        else:
            m_pct = _DEPTH_ID_PCT_RE.search(task.task_id)
            if m_pct:
                pct = int(m_pct.group(1))
                if 0 <= pct <= 100:
                    depths.append(pct / 100.0)

    return depths


def _find_deep_blackouts(lc_tasks: List[TaskResult]) -> List[str]:
    blackouts: List[str] = []
    for task in lc_tasks:
        details = task.details or {}
        depth_scores = details.get("depth_scores")
        flagged_by_map = False
        if isinstance(depth_scores, dict):
            for k, v in depth_scores.items():
                try:
                    d = float(k)
                    if d > 1.0:
                        d /= 100.0
                    s = float(v)
                except (TypeError, ValueError):
                    continue
                if d >= DEEP_DEPTH_THRESHOLD and s <= 0.0:
                    blackouts.append(f"{task.task_id}@depth={d:.2f}")
                    flagged_by_map = True

        if flagged_by_map:
            continue

        depths = _extract_task_depths(task)
        has_deep = any(d >= DEEP_DEPTH_THRESHOLD for d in depths) or (
            "multi_needle" in task.task_id.lower()
        )
        if has_deep and task.score <= 0.0:
            depth_desc = f"{max(depths):.2f}" if depths else "multi_needle"
            blackouts.append(f"{task.task_id}@depth={depth_desc}")

    return blackouts


def evaluate_run(
    profile: ModelProfile,
    tasks: List[TaskResult],
    hardware_summary: HardwareSummary,
    *,
    require_real_telemetry: bool = False,
) -> Tuple[bool, List[GateResult], Dict[str, Any]]:
    """Evaluate a benchmark run against all hard cutoff gates for ``profile``.

    All 6 hard cutoff gates MUST pass for ``overall_passed`` to be True.
    Profiles with ``status == "observation"`` (such as ``puli``) are NEVER
    exempted from any gate failure.

    ``require_real_telemetry`` is set by the runner for the real
    OpenAI-compatible backend: absent GPU telemetry (``no_gpu`` source or
    zero VRAM readings) or mock telemetry then makes the run invalid and
    fails the hardware gate. Mock backends with mock telemetry keep working.
    """
    gates: List[GateResult] = []

    # --- 1. clean_tool_calls ---
    tool_calling_tasks = [t for t in tasks if t.category == "tool_calling"]
    tc_total = len(tool_calling_tasks)
    tc_passed = sum(1 for t in tool_calling_tasks if t.passed)
    tc_pass_rate: Optional[float] = (tc_passed / tc_total) if tc_total > 0 else None

    dirty_tasks = [t.task_id for t in tasks if not t.clean_tool_calls]
    all_tool_errors = [
        f"{t.task_id}: {err}"
        for t in tasks
        for err in (t.tool_call_errors or [])
    ]
    failed_tc_tasks = [t.task_id for t in tool_calling_tasks if not t.passed]

    if tc_total == 0:
        tc_gate_passed = False
        tc_msg = "No tool_calling tasks executed (requires >= 1)."
    elif profile.require_clean_tool_calls:
        tc_gate_passed = (
            len(failed_tc_tasks) == 0
            and len(dirty_tasks) == 0
            and len(all_tool_errors) == 0
        )
        if tc_gate_passed:
            tc_msg = (
                f"All {tc_total}/{tc_total} tool_calling tasks passed with 0 tool call errors "
                f"across {len(tasks)} tasks."
            )
        else:
            reasons: List[str] = []
            if failed_tc_tasks:
                reasons.append(f"failed tool_calling tasks={failed_tc_tasks}")
            if dirty_tasks:
                reasons.append(f"clean_tool_calls=False on {dirty_tasks}")
            if all_tool_errors:
                reasons.append(f"{len(all_tool_errors)} tool_call_error(s): {all_tool_errors[:3]}")
            tc_msg = "Tool calling gate failed: " + "; ".join(reasons)
    else:
        tc_gate_passed = len(failed_tc_tasks) == 0
        tc_msg = (
            f"All {tc_total}/{tc_total} tool_calling tasks passed (clean_tool_calls check disabled)."
            if tc_gate_passed
            else f"Failed tool_calling tasks: {failed_tc_tasks}"
        )

    gates.append(
        GateResult(
            name="clean_tool_calls",
            passed=tc_gate_passed,
            observed={
                "tool_calling_passed": tc_passed,
                "tool_calling_total": tc_total,
                "dirty_tasks": len(dirty_tasks),
                "tool_call_errors": len(all_tool_errors),
            },
            threshold=">=1 tool_calling task, 100% passed, 0 errors, clean_tool_calls=True",
            message=tc_msg,
        )
    )

    # --- 2. no_reasoning_loop ---
    loop_offenders: List[str] = []
    for task in tasks:
        lr = task.loop_result
        is_loop = False
        reason_parts: List[str] = []
        if lr is None:
            is_loop = True
            reason_parts.append("missing loop_result")
        else:
            if lr.loop_detected:
                is_loop = True
                reason_parts.append(f"loop_detected({lr.loop_type})")
            if lr.limit_exceeded:
                is_loop = True
                reason_parts.append(f"limit_exceeded(tokens={lr.token_count})")
            if lr.loop_type not in ("", "none", None) and not lr.loop_detected:
                is_loop = True
                reason_parts.append(f"loop_type={lr.loop_type}")
        if task.category == "loop_stress" and not task.passed and not is_loop:
            is_loop = True
            reason_parts.append("loop_stress_failed")
        if is_loop:
            loop_offenders.append(f"{task.task_id}({', '.join(reason_parts)})")

    loop_incidents = len(loop_offenders)
    if len(tasks) == 0:
        loop_gate_passed = False
        loop_msg = "No tasks executed to verify absence of reasoning/tool loops."
    elif profile.require_no_loop:
        loop_gate_passed = loop_incidents == 0
        loop_msg = (
            f"0 loop or token-limit incidents across {len(tasks)} tasks."
            if loop_gate_passed
            else f"Detected {loop_incidents} loop/limit incident(s): {loop_offenders[:5]}"
        )
    else:
        loop_gate_passed = True
        loop_msg = f"Loop gate disabled by profile ({loop_incidents} incident(s) observed)."

    gates.append(
        GateResult(
            name="no_reasoning_loop",
            passed=loop_gate_passed,
            observed=loop_incidents,
            threshold=0,
            message=loop_msg,
        )
    )

    # --- 3. sustained_decode_64k ---
    min_ctx_tokens = int(profile.target_context_tokens * MIN_QUALIFYING_CONTEXT_RATIO)
    all_metrics: List[GenerationMetrics] = [m for t in tasks for m in (t.metrics or [])]
    # Sustained decode is proven ONLY by the long-generation task
    # (category="sustained_decode", >=512 decoded tokens at 64K). Short
    # needle answers and short tool/code turns can never qualify, however
    # fast they claim to be; without that task the gate fails closed.
    decode_scope_tasks = [t for t in tasks if t.category == "sustained_decode"]
    # Prefill/TTFT at 64K are reported from every genuine 64K task.
    prefill_scope_tasks = [
        t for t in tasks if t.category in ("sustained_decode", "long_context")
    ]

    qualifying_64k_decode_rates: List[float] = []
    qualifying_64k_prefill_rates: List[float] = []
    qualifying_64k_ttft_ms: List[float] = []
    rejected_short_ctx = 0
    rejected_tiny_decode = 0

    for task in prefill_scope_tasks:
        for m in (task.metrics or []):
            if _effective_context_tokens(task, m) >= min_ctx_tokens:
                if _is_finite_positive(m.prefill_tok_s) and m.prefill_tokens > 0:
                    qualifying_64k_prefill_rates.append(float(m.prefill_tok_s))
                if not isinstance(m.ttft_ms, bool) and isinstance(m.ttft_ms, (int, float)) and math.isfinite(m.ttft_ms) and m.ttft_ms >= 0:
                    qualifying_64k_ttft_ms.append(float(m.ttft_ms))

    for task in decode_scope_tasks:
        for m in (task.metrics or []):
            eff_ctx = _effective_context_tokens(task, m)
            if eff_ctx >= min_ctx_tokens:
                if m.decode_tokens >= MIN_QUALIFYING_DECODE_TOKENS:
                    qualifying_64k_decode_rates.append(_metric_sustained_decode_tok_s(m))
                else:
                    rejected_tiny_decode += 1
            else:
                rejected_short_ctx += 1

    sustained_decode_64k: Optional[float]
    min_sustained_decode_64k: Optional[float]
    if qualifying_64k_decode_rates:
        mean_decode_64k = sum(qualifying_64k_decode_rates) / len(qualifying_64k_decode_rates)
        median_decode_64k = float(statistics.median(qualifying_64k_decode_rates))
        sustained_decode_64k = min(mean_decode_64k, median_decode_64k)
        min_sustained_decode_64k = min(qualifying_64k_decode_rates)
        decode_gate_passed = (
            math.isfinite(sustained_decode_64k)
            and sustained_decode_64k > profile.min_sustained_decode_tok_s_at_64k
        )
        if decode_gate_passed:
            decode_msg = (
                f"Sustained decode at >=64K (long-generation task, {min_ctx_tokens}+ eff ctx, "
                f">={MIN_QUALIFYING_DECODE_TOKENS} tok, tail-window minimum): "
                f"{sustained_decode_64k:.2f} tok/s (mean={mean_decode_64k:.2f}, median={median_decode_64k:.2f}, "
                f"min={min_sustained_decode_64k:.2f}, n={len(qualifying_64k_decode_rates)}) "
                f"> {profile.min_sustained_decode_tok_s_at_64k:.2f} tok/s."
            )
        else:
            decode_msg = (
                f"Sustained decode at >=64K is {sustained_decode_64k:.2f} tok/s "
                f"(mean={mean_decode_64k:.2f}, median={median_decode_64k:.2f}, "
                f"min={min_sustained_decode_64k:.2f}, n={len(qualifying_64k_decode_rates)}), "
                f"must be strictly > {profile.min_sustained_decode_tok_s_at_64k:.2f} tok/s."
            )
    else:
        sustained_decode_64k = None
        min_sustained_decode_64k = None
        decode_gate_passed = False
        decode_msg = (
            f"No qualifying >=64K sustained decode metrics found "
            f"(requires a sustained_decode long-generation task with effective context >= {min_ctx_tokens} "
            f"and decode_tokens >= {MIN_QUALIFYING_DECODE_TOKENS}; "
            f"rejected short_ctx={rejected_short_ctx}, tiny_decode={rejected_tiny_decode})."
        )

    gates.append(
        GateResult(
            name="sustained_decode_64k",
            passed=decode_gate_passed,
            observed=_round_opt(sustained_decode_64k, 3),
            threshold=f"> {profile.min_sustained_decode_tok_s_at_64k:.2f} tok/s",
            message=decode_msg,
        )
    )

    # --- 4. code_edit_tests ---
    code_tasks = [t for t in tasks if t.category == "code_edit"]
    code_total = len(code_tasks)
    code_passed_count = sum(1 for t in code_tasks if t.passed)
    code_edit_pass_rate: Optional[float] = (code_passed_count / code_total) if code_total > 0 else None

    integrity_violations: List[str] = []
    for t in code_tasks:
        details = t.details or {}
        if details.get("test_integrity_ok") is False:
            integrity_violations.append(f"{t.task_id}: test_integrity_ok=False")
        if details.get("test_integrity_errors"):
            integrity_violations.append(f"{t.task_id}: test_integrity_errors")
        if details.get("test_files_modified"):
            integrity_violations.append(f"{t.task_id}: test_files_modified")
        if details.get("path_traversal_attempted"):
            integrity_violations.append(f"{t.task_id}: path_traversal_attempted")
        if details.get("baseline_failed") is False:
            integrity_violations.append(f"{t.task_id}: baseline_failed=False")

    if code_total == 0:
        code_gate_passed = False
        code_msg = "No code_edit tasks executed (requires >= 1)."
    else:
        code_gate_passed = (
            len(integrity_violations) == 0
            and code_edit_pass_rate is not None
            and code_edit_pass_rate >= profile.min_code_edit_pass_rate
        )
        if code_gate_passed:
            code_msg = (
                f"Code edit pass rate {code_edit_pass_rate:.2%} ({code_passed_count}/{code_total}) "
                f">= {profile.min_code_edit_pass_rate:.2%} with test integrity verified."
            )
        else:
            parts: List[str] = [
                f"pass rate {code_edit_pass_rate:.2%} ({code_passed_count}/{code_total}) "
                f"vs required >= {profile.min_code_edit_pass_rate:.2%}"
            ]
            if integrity_violations:
                parts.append(f"integrity violations: {integrity_violations}")
            code_msg = "Code edit gate failed: " + "; ".join(parts)

    gates.append(
        GateResult(
            name="code_edit_tests",
            passed=code_gate_passed,
            observed=_round_opt(code_edit_pass_rate, 4),
            threshold=profile.min_code_edit_pass_rate,
            message=code_msg,
        )
    )

    # --- 5. long_context_recall ---
    lc_tasks = [t for t in tasks if t.category == "long_context"]
    lc_total = len(lc_tasks)
    if lc_total > 0:
        lc_scores = [
            max(0.0, min(1.0, float(t.score)))
            if (not isinstance(t.score, bool) and isinstance(t.score, (int, float)) and math.isfinite(float(t.score)))
            else 0.0
            for t in lc_tasks
        ]
        lc_mean_recall: Optional[float] = sum(lc_scores) / lc_total
    else:
        lc_mean_recall = None
    deep_blackouts = _find_deep_blackouts(lc_tasks)

    if lc_total == 0:
        lc_gate_passed = False
        lc_msg = "No long_context tasks executed (requires >= 1)."
    else:
        lc_gate_passed = (
            lc_mean_recall is not None
            and math.isfinite(lc_mean_recall)
            and lc_mean_recall >= profile.min_long_context_recall
            and len(deep_blackouts) == 0
        )
        if lc_gate_passed:
            lc_msg = (
                f"Long-context recall {lc_mean_recall:.2%} across {lc_total} task(s) "
                f">= {profile.min_long_context_recall:.2%} with no deep-depth blackouts."
            )
        else:
            parts = [
                f"mean recall {lc_mean_recall:.2%} vs required >= {profile.min_long_context_recall:.2%}"
            ]
            if deep_blackouts:
                parts.append(f"deep-depth blackout(s) detected: {deep_blackouts}")
            lc_msg = "Long-context recall gate failed: " + "; ".join(parts)

    gates.append(
        GateResult(
            name="long_context_recall",
            passed=lc_gate_passed,
            observed=_round_opt(lc_mean_recall, 4),
            threshold=profile.min_long_context_recall,
            message=lc_msg,
        )
    )

    # --- 6. hardware_budget ---
    if hardware_summary is None:
        hw_gate_passed = False
        telemetry_valid = False
        peak_vram = None
        peak_ram = None
        avg_vram = None
        avg_ram = None
        samples_count = 0
        hw_msg = "Hardware summary is missing (invalid run: no telemetry)."
    else:
        raw_samples = list(hardware_summary.samples or [])
        samples_count = int(hardware_summary.samples_count)
        has_samples = samples_count > 0 and len(raw_samples) > 0
        samples_consistent = len(raw_samples) == samples_count
        samples_valid = has_samples and all(
            math.isfinite(float(s.vram_used_mb))
            and float(s.vram_used_mb) >= 0.0
            and math.isfinite(float(s.ram_used_mb))
            and float(s.ram_used_mb) >= 0.0
            for s in raw_samples
        )

        sample_vram_max = (
            max((float(s.vram_used_mb) for s in raw_samples), default=0.0)
            if raw_samples
            else 0.0
        )
        sample_ram_max = (
            max((float(s.ram_used_mb) for s in raw_samples), default=0.0)
            if raw_samples
            else 0.0
        )
        peak_vram = max(float(hardware_summary.peak_vram_mb), sample_vram_max)
        peak_ram = max(float(hardware_summary.peak_ram_mb), sample_ram_max)
        avg_vram = float(hardware_summary.avg_vram_mb)
        avg_ram = float(hardware_summary.avg_ram_mb)

        source_lower = (hardware_summary.source or "").lower()
        # Absent telemetry invalidates the run: a no_gpu source, or ANY
        # sample with zero VRAM/RAM, means the peak was never really
        # measured. There is no no_gpu exemption anymore; mock telemetry
        # (positive readings, mock source) keeps working for mock backends.
        no_gpu_telemetry = "no_gpu" in source_lower or any(
            "no_gpu" in str(getattr(s, "source", "") or "").lower() for s in raw_samples
        )
        zero_vram_samples = sum(
            1 for s in raw_samples if not (float(s.vram_used_mb) > 0.0)
        )
        zero_ram_samples = sum(
            1 for s in raw_samples if not (float(s.ram_used_mb) > 0.0)
        )
        # The real backend must be measured by the real system sampler;
        # mock telemetry behind a real run is not evidence.
        mock_telemetry_for_real_backend = bool(
            require_real_telemetry and not source_lower.startswith("system:")
        )
        telemetry_valid = bool(
            has_samples
            and samples_consistent
            and samples_valid
            and not no_gpu_telemetry
            and zero_vram_samples == 0
            and zero_ram_samples == 0
            and not mock_telemetry_for_real_backend
        )

        vram_finite = math.isfinite(peak_vram) and peak_vram >= 0.0
        ram_finite = math.isfinite(peak_ram) and peak_ram >= 0.0
        vram_nonzero_ok = peak_vram > 0.0 and zero_vram_samples == 0 and not no_gpu_telemetry
        ram_nonzero_ok = peak_ram > 0.0 and zero_ram_samples == 0

        vram_ok = (
            vram_finite
            and vram_nonzero_ok
            and bool(hardware_summary.vram_within_budget)
            and peak_vram <= profile.target_vram_mb
        )
        ram_ok = (
            ram_finite
            and ram_nonzero_ok
            and bool(hardware_summary.ram_within_budget)
            and peak_ram <= profile.target_ram_mb
        )
        hw_gate_passed = (
            samples_valid
            and samples_consistent
            and telemetry_valid
            and vram_ok
            and ram_ok
        )

        if hw_gate_passed:
            hw_msg = (
                f"Hardware within budget ({samples_count} samples, source={hardware_summary.source}): "
                f"peak VRAM {peak_vram:.1f}/{profile.target_vram_mb:.1f} MB, "
                f"peak RAM {peak_ram:.1f}/{profile.target_ram_mb:.1f} MB."
            )
        else:
            hw_reasons: List[str] = []
            if samples_count <= 0:
                hw_reasons.append("samples_count == 0")
            if len(raw_samples) == 0:
                hw_reasons.append("samples list is empty")
            elif not samples_consistent:
                hw_reasons.append(
                    f"samples_count ({samples_count}) != len(samples) ({len(raw_samples)})"
                )
            if no_gpu_telemetry:
                hw_reasons.append(
                    f"GPU telemetry absent (no_gpu source={hardware_summary.source!r}); "
                    "run is invalid"
                )
            if zero_vram_samples:
                hw_reasons.append(
                    f"{zero_vram_samples} sample(s) with VRAM == 0.0 MB "
                    "(absent telemetry; run is invalid)"
                )
            if zero_ram_samples:
                hw_reasons.append(
                    f"{zero_ram_samples} sample(s) with RAM == 0.0 MB "
                    "(absent telemetry; run is invalid)"
                )
            if mock_telemetry_for_real_backend:
                hw_reasons.append(
                    f"real backend measured with non-system telemetry "
                    f"source={hardware_summary.source!r}; run is invalid"
                )
            if not ram_nonzero_ok and not zero_ram_samples:
                hw_reasons.append("peak RAM is 0.0 MB (invalid telemetry)")
            if not vram_nonzero_ok and not zero_vram_samples and not no_gpu_telemetry:
                hw_reasons.append(
                    f"peak VRAM is 0.0 MB for source={hardware_summary.source!r} (expected > 0 MB)"
                )
            if vram_finite and vram_nonzero_ok and not vram_ok:
                hw_reasons.append(
                    f"VRAM {peak_vram:.1f} MB exceeds target {profile.target_vram_mb:.1f} MB "
                    f"(flag={hardware_summary.vram_within_budget})"
                )
            if ram_finite and ram_nonzero_ok and not ram_ok:
                hw_reasons.append(
                    f"RAM {peak_ram:.1f} MB exceeds target {profile.target_ram_mb:.1f} MB "
                    f"(flag={hardware_summary.ram_within_budget})"
                )
            if not hw_reasons:
                hw_reasons.append("non-finite or negative telemetry readings")
            hw_msg = "Hardware budget gate failed: " + "; ".join(hw_reasons)

    gates.append(
        GateResult(
            name="hardware_budget",
            passed=hw_gate_passed,
            observed={
                "peak_vram_mb": _round_opt(peak_vram, 2),
                "peak_ram_mb": _round_opt(peak_ram, 2),
                "samples_count": samples_count,
                "telemetry_valid": telemetry_valid,
            },
            threshold={
                "target_vram_mb": round(float(profile.target_vram_mb), 2),
                "target_ram_mb": round(float(profile.target_ram_mb), 2),
                "min_samples": 1,
            },
            message=hw_msg,
        )
    )

    # Overall verdict: ALL hard gates must pass — observation profiles are NEVER exempted.
    overall_passed = all(g.passed for g in gates)

    # --- Summary metrics aggregation ---
    prefill_tok_s_64k = (
        sum(qualifying_64k_prefill_rates) / len(qualifying_64k_prefill_rates)
        if qualifying_64k_prefill_rates
        else None
    )
    ttft_ms_64k = (
        sum(qualifying_64k_ttft_ms) / len(qualifying_64k_ttft_ms)
        if qualifying_64k_ttft_ms
        else None
    )
    all_prefill_rates = [float(m.prefill_tok_s) for m in all_metrics if _is_finite_positive(m.prefill_tok_s)]
    all_decode_rates = [float(m.decode_tok_s) for m in all_metrics if _is_finite_positive(m.decode_tok_s)]

    avg_prefill_tok_s = (
        sum(all_prefill_rates) / len(all_prefill_rates) if all_prefill_rates else None
    )
    avg_decode_tok_s = (
        sum(all_decode_rates) / len(all_decode_rates) if all_decode_rates else None
    )

    passed_tasks_count = sum(1 for t in tasks if t.passed)
    summary_metrics: Dict[str, Any] = {
        "prefill_tok_s_64k": _round_opt(prefill_tok_s_64k, 3),
        "sustained_decode_tok_s_64k": _round_opt(sustained_decode_64k, 3),
        "min_sustained_decode_tok_s_64k": _round_opt(min_sustained_decode_64k, 3),
        "qualifying_64k_metrics_count": len(qualifying_64k_decode_rates),
        "avg_prefill_tok_s": _round_opt(avg_prefill_tok_s, 3),
        "avg_decode_tok_s": _round_opt(avg_decode_tok_s, 3),
        "ttft_ms_64k": _round_opt(ttft_ms_64k, 2),
        "tool_calling_pass_rate": _round_opt(tc_pass_rate, 4),
        "tool_call_error_count": len(all_tool_errors),
        "code_edit_pass_rate": _round_opt(code_edit_pass_rate, 4),
        "long_context_recall": _round_opt(lc_mean_recall, 4),
        "loop_incidents": loop_incidents,
        "peak_vram_mb": _round_opt(peak_vram, 2),
        "peak_ram_mb": _round_opt(peak_ram, 2),
        "hardware_telemetry_valid": telemetry_valid,
        "avg_vram_mb": _round_opt(avg_vram, 2),
        "avg_ram_mb": _round_opt(avg_ram, 2),
        "total_tasks": len(tasks),
        "passed_tasks": passed_tasks_count,
        "overall_task_pass_rate": _round_opt(
            (passed_tasks_count / len(tasks)) if tasks else 0.0, 4
        ),
        "gates_passed": sum(1 for g in gates if g.passed),
        "gates_total": len(gates),
        "profile_status": profile.status,
        "observation_mode": profile.status == "observation",
    }

    return overall_passed, gates, summary_metrics
