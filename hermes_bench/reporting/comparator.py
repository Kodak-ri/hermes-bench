"""Deterministic Markdown and JSON reporting and cross-run comparison."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from hermes_bench.schemas import RunReport

_SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")

_DELTA_METRICS: Tuple[Tuple[str, str, bool], ...] = (
    # (metric_key, label, higher_is_better)
    ("sustained_decode_tok_s_64k", "Decode @64K (tok/s)", True),
    ("prefill_tok_s_64k", "Prefill @64K (tok/s)", True),
    ("ttft_ms_64k", "TTFT @64K (ms)", False),
    ("tool_calling_pass_rate", "Tool Calling", True),
    ("code_edit_pass_rate", "Code Edit", True),
    ("long_context_recall", "Long-Ctx Recall", True),
    ("loop_incidents", "Loop Incidents", False),
    ("peak_vram_mb", "Peak VRAM (MB)", False),
    ("peak_ram_mb", "Peak RAM (MB)", False),
)


def _sanitize_run_id(run_id: str) -> str:
    cleaned = _SAFE_FILENAME_RE.sub("_", str(run_id).strip()).strip("._-")
    return cleaned or "unnamed"


def _escape_md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ").strip()


def _verdict_str(passed: bool) -> str:
    return "PASS" if passed else "FAIL"


def _format_profile_status(status: str) -> str:
    if status == "observation":
        return "observation (em observação)"
    return str(status)


def _fmt_float(value: Any, decimals: int = 2, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{decimals}f}{suffix}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value) * 100.0:.1f}%"
    except (TypeError, ValueError):
        return str(value)


def _fmt_delta(value: Any, is_pct: bool = False, is_int: bool = False) -> str:
    if value is None:
        return "n/a"
    try:
        num = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if is_pct:
        return f"{num * 100.0:+.1f}pp"
    if is_int:
        return f"{int(round(num)):+d}"
    return f"{num:+.2f}"


def _fmt_gate_value(value: Any) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, dict):
        parts = [f"{k}={value[k]}" for k in sorted(value.keys())]
        return ", ".join(parts)
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".")
    return str(value)


def _gate_map(report_dict: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    result: Dict[str, Dict[str, Any]] = {}
    for gate in report_dict.get("gates", []):
        name = str(gate.get("name", ""))
        if name:
            result[name] = gate
    return result


def save_run_report(report: RunReport, output_dir: str) -> Dict[str, str]:
    """Persist a RunReport as deterministic JSON and Markdown files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    report_dict = report.to_dict() if hasattr(report, "to_dict") else dict(report)  # type: ignore[arg-type]
    safe_id = _sanitize_run_id(report_dict.get("run_id", "run"))
    json_path = out_dir / f"run_{safe_id}.json"
    md_path = out_dir / f"run_{safe_id}.md"

    json_text = json.dumps(report_dict, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    md_text = render_run_markdown(report_dict)

    json_path.write_text(json_text, encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    return {"json": str(json_path), "markdown": str(md_path)}


def load_run_report(path: str) -> Dict[str, Any]:
    """Load and lightly validate a saved JSON run report."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Run report not found: {path}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in run report {path}: {exc}") from exc
    if not isinstance(data, dict) or "run_id" not in data or "profile" not in data:
        raise ValueError(f"File {path} does not appear to be a valid hermes_bench RunReport JSON.")
    return data


def render_run_markdown(report_dict: Dict[str, Any]) -> str:
    """Render a single benchmark run report as clean, deterministic Markdown."""
    run_id = str(report_dict.get("run_id", "unknown"))
    overall_passed = bool(report_dict.get("overall_passed", False))
    verdict = _verdict_str(overall_passed)
    profile = report_dict.get("profile", {}) or {}
    summary = report_dict.get("summary_metrics", {}) or {}
    hw = report_dict.get("hardware_summary", {}) or {}
    gates = report_dict.get("gates", []) or []
    tasks = report_dict.get("tasks", []) or []

    profile_id = profile.get("id", "unknown")
    profile_name = profile.get("display_name", profile_id)
    profile_status = str(profile.get("status", "candidate"))
    status_display = _format_profile_status(profile_status)

    lines: List[str] = [
        f"# Hermes Benchmark Run Report — `{run_id}`",
        "",
        f"**Overall Verdict:** **{verdict}**  ",
        f"**Profile:** `{profile_id}` — {profile_name} (`{status_display}`)  ",
        f"**Backend:** `{report_dict.get('backend_name', 'unknown')}`  ",
        "",
    ]

    if profile_status == "observation":
        lines.extend(
            [
                "> **Observation Notice (`em observação`):** This profile is tracked in observation status. "
                "All hard cutoff gates are strictly enforced without exemptions.",
                "",
            ]
        )

    lines.extend(
        [
            "## Profile & Target Hardware",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Profile ID | `{_escape_md(profile_id)}` |",
            f"| Display Name | {_escape_md(profile_name)} |",
            f"| Status | `{_escape_md(status_display)}` |",
            f"| Quantization | `{_escape_md(profile.get('quantization', 'n/a'))}` |",
            f"| Target Context | {profile.get('target_context_tokens', 'n/a')} tokens |",
            f"| Target VRAM / RAM | {_fmt_float(profile.get('target_vram_mb'), 1, ' MB')} / {_fmt_float(profile.get('target_ram_mb'), 1, ' MB')} |",
            f"| Min Sustained Decode @64K | > {_fmt_float(profile.get('min_sustained_decode_tok_s_at_64k'), 2, ' tok/s')} |",
            f"| Notes | {_escape_md(profile.get('notes', ''))} |",
            "",
            "## Hard Cutoff Gates",
            "",
            "| Gate | Verdict | Observed | Threshold | Details |",
            "|---|---|---|---|---|",
        ]
    )

    for g in gates:
        lines.append(
            f"| `{_escape_md(g.get('name', ''))}` "
            f"| **{_verdict_str(bool(g.get('passed', False)))}** "
            f"| {_escape_md(_fmt_gate_value(g.get('observed')))} "
            f"| {_escape_md(_fmt_gate_value(g.get('threshold')))} "
            f"| {_escape_md(g.get('message', ''))} |"
        )

    lines.extend(
        [
            "",
            "## Summary Metrics",
            "",
            "| Metric | Value |",
            "|---|---|",
            f"| Sustained Decode @64K | {_fmt_float(summary.get('sustained_decode_tok_s_64k'), 2, ' tok/s')} |",
            f"| Prefill @64K | {_fmt_float(summary.get('prefill_tok_s_64k'), 2, ' tok/s')} |",
            f"| TTFT @64K | {_fmt_float(summary.get('ttft_ms_64k'), 2, ' ms')} |",
            f"| Average Prefill (all turns) | {_fmt_float(summary.get('avg_prefill_tok_s'), 2, ' tok/s')} |",
            f"| Average Decode (all turns) | {_fmt_float(summary.get('avg_decode_tok_s'), 2, ' tok/s')} |",
            f"| Tool Calling Pass Rate | {_fmt_pct(summary.get('tool_calling_pass_rate'))} |",
            f"| Code Edit Pass Rate | {_fmt_pct(summary.get('code_edit_pass_rate'))} |",
            f"| Long-Context Recall | {_fmt_pct(summary.get('long_context_recall'))} |",
            f"| Loop / Token-Limit Incidents | {summary.get('loop_incidents', 0)} |",
            f"| Peak VRAM / Target | {_fmt_float(summary.get('peak_vram_mb'), 1, ' MB')} / {_fmt_float(profile.get('target_vram_mb'), 1, ' MB')} |",
            f"| Peak RAM / Target | {_fmt_float(summary.get('peak_ram_mb'), 1, ' MB')} / {_fmt_float(profile.get('target_ram_mb'), 1, ' MB')} |",
            f"| Tasks Passed | {summary.get('passed_tasks', 0)}/{summary.get('total_tasks', len(tasks))} |",
            "",
            "## Per-Task Results",
            "",
            "| Task ID | Category | Verdict | Score | Turns | Clean Tool Calls | Loop Detected | Errors / Notes |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )

    for task in tasks:
        lr = task.get("loop_result") or {}
        loop_flag = bool(lr.get("loop_detected", False) or lr.get("limit_exceeded", False))
        errs = list(task.get("tool_call_errors") or [])
        if loop_flag and lr.get("reason"):
            errs.append(f"loop: {lr.get('reason')}")
        err_text = "; ".join(errs) if errs else "—"
        lines.append(
            f"| `{_escape_md(task.get('task_id', ''))}` "
            f"| `{_escape_md(task.get('category', ''))}` "
            f"| **{_verdict_str(bool(task.get('passed', False)))}** "
            f"| {_fmt_float(task.get('score'), 2)} "
            f"| {task.get('turns', 0)} "
            f"| {'yes' if task.get('clean_tool_calls', False) else 'NO'} "
            f"| {'YES' if loop_flag else 'no'} "
            f"| {_escape_md(err_text)} |"
        )

    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "| Field | Value |",
            "|---|---|",
            f"| Run ID | `{_escape_md(run_id)}` |",
            f"| Timestamp (UTC) | `{_escape_md(report_dict.get('timestamp_utc', 'n/a'))}` |",
            f"| Schema Version | `{_escape_md(report_dict.get('schema_version', 'n/a'))}` |",
            f"| Seed | `{report_dict.get('seed', 'n/a')}` |",
            f"| Git Branch | `{_escape_md(report_dict.get('git_branch', 'n/a'))}` |",
            f"| Git Commit | `{_escape_md(report_dict.get('git_commit', 'n/a'))}` |",
            f"| Hardware Sampler | `{_escape_md(hw.get('source', 'n/a'))}` ({hw.get('samples_count', 0)} samples) |",
            "",
        ]
    )

    return "\n".join(lines)


def _select_baseline(run_dicts: List[Dict[str, Any]]) -> Dict[str, Any]:
    for run in run_dicts:
        profile = run.get("profile") or {}
        if profile.get("status") == "baseline":
            return run
    return run_dicts[0]


def compare_runs(
    run_dicts: List[Dict[str, Any]],
    output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a deterministic comparison payload across runs and optionally save JSON + MD."""
    if not run_dicts:
        raise ValueError("compare_runs requires at least one run report.")

    baseline_idx = 0
    for idx, run in enumerate(run_dicts):
        if (run.get("profile") or {}).get("status") == "baseline":
            baseline_idx = idx
            break

    # Disambiguate duplicate run_ids deterministically so lookups never collide.
    seen_run_ids: Dict[str, int] = {}
    resolved_run_ids: List[str] = []
    for run in run_dicts:
        raw_id = str(run.get("run_id", "unknown"))
        count = seen_run_ids.get(raw_id, 0) + 1
        seen_run_ids[raw_id] = count
        resolved_run_ids.append(raw_id if count == 1 else f"{raw_id}#{count}")

    baseline = run_dicts[baseline_idx]
    baseline_id = resolved_run_ids[baseline_idx]
    baseline_profile = baseline.get("profile") or {}
    baseline_metrics = baseline.get("summary_metrics") or {}

    normalized_runs: List[Dict[str, Any]] = []
    gate_names_ordered: List[str] = []
    seen_gates = set()
    task_meta: Dict[str, str] = {}  # task_id -> category

    for idx, run in enumerate(run_dicts):
        run_id = resolved_run_ids[idx]
        profile = run.get("profile") or {}
        summary = run.get("summary_metrics") or {}
        hw = run.get("hardware_summary") or {}
        gmap = _gate_map(run)

        for g in run.get("gates", []) or []:
            gname = str(g.get("name", ""))
            if gname and gname not in seen_gates:
                seen_gates.add(gname)
                gate_names_ordered.append(gname)

        for task in run.get("tasks", []) or []:
            tid = str(task.get("task_id", ""))
            cat = str(task.get("category", "unknown"))
            if tid and tid not in task_meta:
                task_meta[tid] = cat

        normalized_runs.append(
            {
                "run_id": run_id,
                "is_baseline": idx == baseline_idx,
                "profile_id": str(profile.get("id", "unknown")),
                "profile_name": str(profile.get("display_name", profile.get("id", "unknown"))),
                "profile_status": str(profile.get("status", "candidate")),
                "quantization": str(profile.get("quantization", "n/a")),
                "backend_name": str(run.get("backend_name", "unknown")),
                "overall_passed": bool(run.get("overall_passed", False)),
                "verdict": _verdict_str(bool(run.get("overall_passed", False))),
                "summary_metrics": dict(summary),
                "gates": {
                    k: {
                        "passed": bool(v.get("passed", False)),
                        "observed": v.get("observed"),
                        "threshold": v.get("threshold"),
                        "message": str(v.get("message", "")),
                    }
                    for k, v in gmap.items()
                },
                "reproducibility": {
                    "run_id": run_id,
                    "seed": run.get("seed"),
                    "target_context_tokens": profile.get("target_context_tokens"),
                    "git_branch": str(run.get("git_branch", "n/a")),
                    "git_commit": str(run.get("git_commit", "n/a")),
                    "hardware_source": str(hw.get("source", "n/a")),
                    "hardware_samples": int(hw.get("samples_count", 0)),
                    "backend_name": str(run.get("backend_name", "unknown")),
                    "timestamp_utc": str(run.get("timestamp_utc", "n/a")),
                },
            }
        )

    # Deltas relative to baseline
    deltas: List[Dict[str, Any]] = []
    for nr in normalized_runs:
        m = nr["summary_metrics"]
        delta_values: Dict[str, Optional[float]] = {}
        for key, _label, _higher in _DELTA_METRICS:
            cur_val = m.get(key)
            base_val = baseline_metrics.get(key)
            if cur_val is not None and base_val is not None:
                try:
                    delta_values[key] = round(float(cur_val) - float(base_val), 4)
                except (TypeError, ValueError):
                    delta_values[key] = None
            else:
                delta_values[key] = None
        deltas.append(
            {
                "run_id": nr["run_id"],
                "profile_id": nr["profile_id"],
                "is_baseline": nr["is_baseline"],
                "metrics": delta_values,
            }
        )

    # Gate matrix & failure reasons
    gate_matrix: Dict[str, List[Dict[str, Any]]] = {}
    failure_reasons: List[Dict[str, str]] = []
    for gname in gate_names_ordered:
        entries: List[Dict[str, Any]] = []
        for nr in normalized_runs:
            g = nr["gates"].get(gname)
            if g is None:
                entries.append(
                    {
                        "run_id": nr["run_id"],
                        "passed": False,
                        "observed": None,
                        "threshold": None,
                        "message": "Gate not present in run report.",
                    }
                )
                failure_reasons.append(
                    {
                        "run_id": nr["run_id"],
                        "profile_id": nr["profile_id"],
                        "gate": gname,
                        "reason": "Gate not present in run report.",
                    }
                )
            else:
                entries.append({"run_id": nr["run_id"], **g})
                if not g["passed"]:
                    failure_reasons.append(
                        {
                            "run_id": nr["run_id"],
                            "profile_id": nr["profile_id"],
                            "gate": gname,
                            "reason": g["message"],
                        }
                    )
        gate_matrix[gname] = entries

    # Deterministic per-task comparison matrix sorted by (category, task_id)
    sorted_tasks = sorted(task_meta.items(), key=lambda kv: (kv[1], kv[0]))
    run_task_lookup: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for idx, run in enumerate(run_dicts):
        rid = resolved_run_ids[idx]
        run_task_lookup[rid] = {
            str(t.get("task_id", "")): t for t in (run.get("tasks", []) or [])
        }

    task_matrix: List[Dict[str, Any]] = []
    for tid, cat in sorted_tasks:
        per_run: Dict[str, Optional[Dict[str, Any]]] = {}
        for nr in normalized_runs:
            rid = nr["run_id"]
            t = run_task_lookup.get(rid, {}).get(tid)
            if t is None:
                per_run[rid] = None
            else:
                lr = t.get("loop_result") or {}
                per_run[rid] = {
                    "passed": bool(t.get("passed", False)),
                    "score": round(float(t.get("score", 0.0)), 4),
                    "clean_tool_calls": bool(t.get("clean_tool_calls", False)),
                    "tool_call_error_count": len(t.get("tool_call_errors") or []),
                    "loop_detected": bool(
                        lr.get("loop_detected", False) or lr.get("limit_exceeded", False)
                    ),
                }
        task_matrix.append({"task_id": tid, "category": cat, "results": per_run})

    comparison: Dict[str, Any] = {
        "schema_version": "1.0",
        "baseline_run_id": baseline_id,
        "baseline_profile_id": str(baseline_profile.get("id", "unknown")),
        "total_runs": len(normalized_runs),
        "passed_runs": sum(1 for r in normalized_runs if r["overall_passed"]),
        "failed_runs": sum(1 for r in normalized_runs if not r["overall_passed"]),
        "runs": normalized_runs,
        "deltas": deltas,
        "gate_names": gate_names_ordered,
        "gate_matrix": gate_matrix,
        "failure_reasons": failure_reasons,
        "task_matrix": task_matrix,
        "reproducibility": [nr["reproducibility"] for nr in normalized_runs],
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "comparison.json"
        md_path = out_dir / "comparison.md"
        json_path.write_text(
            json.dumps(comparison, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        md_path.write_text(render_comparison_markdown(comparison), encoding="utf-8")

    return comparison


def render_comparison_markdown(comparison: Dict[str, Any]) -> str:
    """Render a deterministic, human-readable Markdown comparison report."""
    runs = comparison.get("runs", []) or []
    deltas = comparison.get("deltas", []) or []
    gate_names = comparison.get("gate_names", []) or []
    gate_matrix = comparison.get("gate_matrix", {}) or {}
    failure_reasons = comparison.get("failure_reasons", []) or []
    task_matrix = comparison.get("task_matrix", []) or []
    repro = comparison.get("reproducibility", []) or []

    baseline_run_id = comparison.get("baseline_run_id", "n/a")
    baseline_profile_id = comparison.get("baseline_profile_id", "n/a")

    lines: List[str] = [
        "# Hermes Local LLM Benchmark — Comparative Report",
        "",
        f"**Runs Compared:** {comparison.get('total_runs', len(runs))} "
        f"(**{comparison.get('passed_runs', 0)} PASS** / **{comparison.get('failed_runs', 0)} FAIL**)  ",
        f"**Baseline Reference:** `{baseline_run_id}` (`{baseline_profile_id}`)  ",
        "",
        "## Side-by-Side Summary",
        "",
        "| Run ID | Profile (Status) | Backend | Verdict | Clean Tool Calls | No Loop | Decode @64K (tok/s) | Prefill @64K (tok/s) | Code Edit | Long-Ctx Recall | Peak VRAM / RAM (MB) |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for r in runs:
        sm = r.get("summary_metrics") or {}
        gm = r.get("gates") or {}
        tc_gate = gm.get("clean_tool_calls")
        loop_gate = gm.get("no_reasoning_loop")
        tc_cell = _verdict_str(bool(tc_gate["passed"])) if tc_gate else "n/a"
        loop_cell = _verdict_str(bool(loop_gate["passed"])) if loop_gate else "n/a"
        status_label = _format_profile_status(str(r.get("profile_status", "candidate")))
        base_tag = " *(baseline)*" if r.get("is_baseline") else ""
        vram_ram = f"{_fmt_float(sm.get('peak_vram_mb'), 0)} / {_fmt_float(sm.get('peak_ram_mb'), 0)}"
        lines.append(
            f"| `{_escape_md(r['run_id'])}`{base_tag} "
            f"| {_escape_md(r['profile_name'])} (`{_escape_md(status_label)}`) "
            f"| `{_escape_md(r['backend_name'])}` "
            f"| **{r['verdict']}** "
            f"| {tc_cell} "
            f"| {loop_cell} "
            f"| {_fmt_float(sm.get('sustained_decode_tok_s_64k'), 2)} "
            f"| {_fmt_float(sm.get('prefill_tok_s_64k'), 2)} "
            f"| {_fmt_pct(sm.get('code_edit_pass_rate'))} "
            f"| {_fmt_pct(sm.get('long_context_recall'))} "
            f"| {vram_ram} |"
        )

    lines.extend(
        [
            "",
            f"## Delta vs Baseline (`{baseline_run_id}`)",
            "",
            "| Run ID | Profile | Decode @64K | Prefill @64K | TTFT @64K (ms) | Tool Calling | Code Edit | Long-Ctx Recall | Loop Incidents | Peak VRAM (MB) | Peak RAM (MB) |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for d in deltas:
        dm = d.get("metrics") or {}
        if d.get("is_baseline"):
            lines.append(
                f"| `{_escape_md(d['run_id'])}` *(baseline)* | `{_escape_md(d['profile_id'])}` "
                f"| `0.00` | `0.00` | `0.00` | `0.0pp` | `0.0pp` | `0.0pp` | `0` | `0.00` | `0.00` |"
            )
        else:
            lines.append(
                f"| `{_escape_md(d['run_id'])}` "
                f"| `{_escape_md(d['profile_id'])}` "
                f"| {_fmt_delta(dm.get('sustained_decode_tok_s_64k'))} "
                f"| {_fmt_delta(dm.get('prefill_tok_s_64k'))} "
                f"| {_fmt_delta(dm.get('ttft_ms_64k'))} "
                f"| {_fmt_delta(dm.get('tool_calling_pass_rate'), is_pct=True)} "
                f"| {_fmt_delta(dm.get('code_edit_pass_rate'), is_pct=True)} "
                f"| {_fmt_delta(dm.get('long_context_recall'), is_pct=True)} "
                f"| {_fmt_delta(dm.get('loop_incidents'), is_int=True)} "
                f"| {_fmt_delta(dm.get('peak_vram_mb'))} "
                f"| {_fmt_delta(dm.get('peak_ram_mb'))} |"
            )

    # Gate-by-gate matrix
    lines.extend(["", "## Gate-by-Gate Breakdown", ""])
    gate_header = "| Gate | " + " | ".join(f"`{_escape_md(r['run_id'])}`" for r in runs) + " |"
    gate_sep = "|---|" + "|".join("---" for _ in runs) + "|"
    lines.extend([gate_header, gate_sep])
    for gname in gate_names:
        entries_by_run = {e["run_id"]: e for e in gate_matrix.get(gname, [])}
        row_cells = []
        for r in runs:
            e = entries_by_run.get(r["run_id"])
            if e is None:
                row_cells.append("n/a")
            else:
                row_cells.append(f"**{_verdict_str(bool(e['passed']))}**")
        lines.append(f"| `{_escape_md(gname)}` | " + " | ".join(row_cells) + " |")

    lines.extend(["", "### Failure Reasons", ""])
    if not failure_reasons:
        lines.append("- None — all evaluated gates passed across every run.")
    else:
        for fr in failure_reasons:
            lines.append(
                f"- **`{_escape_md(fr['run_id'])}`** (`{_escape_md(fr['profile_id'])}`) "
                f"— `{_escape_md(fr['gate'])}`: {_escape_md(fr['reason'])}"
            )

    # Per-task matrix
    lines.extend(["", "## Per-Task Comparison Matrix", ""])
    task_header = (
        "| Task ID | Category | "
        + " | ".join(f"`{_escape_md(r['run_id'])}`" for r in runs)
        + " |"
    )
    task_sep = "|---|---|" + "|".join("---" for _ in runs) + "|"
    lines.extend([task_header, task_sep])
    for row in task_matrix:
        cells: List[str] = []
        for r in runs:
            res = (row.get("results") or {}).get(r["run_id"])
            if res is None:
                cells.append("—")
            else:
                flags: List[str] = []
                if res.get("loop_detected"):
                    flags.append("LOOP")
                if not res.get("clean_tool_calls") or res.get("tool_call_error_count", 0) > 0:
                    flags.append("TOOL_ERR")
                flag_str = f" [{','.join(flags)}]" if flags else ""
                cells.append(
                    f"{_verdict_str(bool(res['passed']))} ({_fmt_float(res['score'], 2)}){flag_str}"
                )
        lines.append(
            f"| `{_escape_md(row['task_id'])}` | `{_escape_md(row['category'])}` | "
            + " | ".join(cells)
            + " |"
        )

    # Reproducibility section
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            "| Run ID | Seed | Target Context | Git Branch | Git Commit | Backend | Hardware Sampler | Timestamp (UTC) |",
            "|---|---|---|---|---|---|---|---|",
        ]
    )
    for item in repro:
        lines.append(
            f"| `{_escape_md(item.get('run_id', 'n/a'))}` "
            f"| `{item.get('seed', 'n/a')}` "
            f"| {item.get('target_context_tokens', 'n/a')} "
            f"| `{_escape_md(item.get('git_branch', 'n/a'))}` "
            f"| `{_escape_md(item.get('git_commit', 'n/a'))}` "
            f"| `{_escape_md(item.get('backend_name', 'n/a'))}` "
            f"| `{_escape_md(item.get('hardware_source', 'n/a'))}` ({item.get('hardware_samples', 0)} samples) "
            f"| `{_escape_md(item.get('timestamp_utc', 'n/a'))}` |"
        )

    lines.append("")
    return "\n".join(lines)
