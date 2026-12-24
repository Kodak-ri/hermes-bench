"""Command-line interface for hermes_bench."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from hermes_bench.backends.base import DEFAULT_TIMEOUT_S, OpenAICompatibleBackend
from hermes_bench.backends.mock import BadMockBackend, GoodMockBackend
from hermes_bench.hardware import MockHardwareSampler, SystemHardwareSampler
from hermes_bench.profiles.registry import get_profile, load_profiles
from hermes_bench.reporting.comparator import (
    compare_runs,
    load_run_report,
    save_run_report,
)
from hermes_bench.runner import run_benchmark
from hermes_bench.schemas import HardwareSampler, ModelBackend


def _positive_float(raw: str) -> float:
    value = float(raw)
    if value <= 0.0:
        raise argparse.ArgumentTypeError(f"must be > 0 seconds, got {raw!r}")
    return value


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hermes_bench",
        description=(
            "Hermes local LLM benchmark suite (64K context, RTX 3060 Ti 8GB VRAM / 16GB RAM; "
            "gate budgets 7168 MB VRAM / 14336 MB RAM)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # list-profiles
    p_list = sub.add_parser("list-profiles", help="List available benchmark model profiles.")
    p_list.add_argument("--config", default=None, help="Optional JSON profile override/extension file.")
    p_list.add_argument("--json", action="store_true", dest="as_json", help="Emit profiles as JSON.")

    # run
    p_run = sub.add_parser("run", help="Run the full benchmark suite for a backend and model profile.")
    p_run.add_argument(
        "--backend",
        required=True,
        choices=["good_mock", "bad_mock", "openai_compat"],
        help="Model backend to evaluate.",
    )
    p_run.add_argument("--profile", required=True, help="Profile ID (see list-profiles).")
    p_run.add_argument("--output-dir", required=True, help="Directory where JSON and Markdown reports are written.")
    p_run.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    p_run.add_argument(
        "--context-tokens",
        type=int,
        default=None,
        help="Target context window in tokens for long-context tasks (default: profile target, 65536).",
    )
    p_run.add_argument("--config", default=None, help="Optional JSON profile override/extension file.")
    p_run.add_argument("--run-id", default=None, help="Optional custom run identifier.")
    p_run.add_argument("--fixture-dir", default=None, help="Optional override path for sample_repo fixture.")
    p_run.add_argument(
        "--hardware-mode",
        default="auto",
        choices=["auto", "mock_in_budget", "mock_vram_spillover", "mock_ram_spillover", "system"],
        help="Hardware telemetry sampler mode (default: auto).",
    )
    p_run.add_argument(
        "--bad-mode",
        default="composite",
        help="Failure preset for bad_mock (default: composite).",
    )
    p_run.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible server base URL.")
    p_run.add_argument("--model", default="local-model", help="Model name for openai_compat backend.")
    p_run.add_argument("--api-key", default=None, help="Optional bearer API key for openai_compat backend.")
    p_run.add_argument("--no-stream", action="store_true", help="Disable SSE streaming for openai_compat backend.")
    p_run.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_S,
        metavar="SECONDS",
        help=(
            "Per-request timeout in seconds for the openai_compat backend "
            f"(default: {DEFAULT_TIMEOUT_S:.0f}; 64K prefill + long decode is slow on 8 GB VRAM)."
        ),
    )

    # compare
    p_cmp = sub.add_parser("compare", help="Compare multiple benchmark run JSON reports.")
    p_cmp.add_argument("runs", nargs="+", help="Paths to run_*.json report files to compare.")
    p_cmp.add_argument("--output-dir", required=True, help="Directory for comparison.json and comparison.md.")

    return parser


def _make_backend(args: argparse.Namespace) -> ModelBackend:
    if args.backend == "good_mock":
        return GoodMockBackend(seed=args.seed)
    if args.backend == "bad_mock":
        return BadMockBackend(mode=args.bad_mode, seed=args.seed)
    if args.backend == "openai_compat":
        return OpenAICompatibleBackend(
            base_url=args.base_url,
            model=args.model,
            api_key=args.api_key,
            timeout_s=args.timeout,
            stream=not args.no_stream,
        )
    raise ValueError(f"Unsupported backend: {args.backend}")


def _make_hardware_sampler(args: argparse.Namespace) -> Optional[HardwareSampler]:
    if args.hardware_mode == "auto":
        return None
    if args.hardware_mode == "mock_in_budget":
        return MockHardwareSampler(preset="rtx3060ti_in_budget", seed=args.seed)
    if args.hardware_mode == "mock_vram_spillover":
        return MockHardwareSampler(preset="rtx3060ti_vram_spillover", seed=args.seed)
    if args.hardware_mode == "mock_ram_spillover":
        return MockHardwareSampler(preset="rtx3060ti_ram_spillover", seed=args.seed)
    if args.hardware_mode == "system":
        return SystemHardwareSampler()
    raise ValueError(f"Unsupported hardware mode: {args.hardware_mode}")


def _cmd_list_profiles(args: argparse.Namespace) -> int:
    profiles = load_profiles(config_path=args.config)
    if args.as_json:
        payload = {pid: p.__dict__ for pid, p in profiles.items()}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    header = (
        f"{'ID':<20} {'DISPLAY NAME':<20} {'STATUS':<13} {'QUANT':<10} "
        f"{'CTX':>6} {'VRAM':>6} {'RAM':>6} {'DECODE64K':>10}"
    )
    print(header)
    print("-" * len(header))
    for pid, prof in profiles.items():
        print(
            f"{pid:<20} {prof.display_name:<20} {prof.status:<13} {prof.quantization:<10} "
            f"{prof.target_context_tokens:>6} {int(prof.target_vram_mb):>6} {int(prof.target_ram_mb):>6} "
            f"{'>' + str(prof.min_sustained_decode_tok_s_at_64k):>10}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    try:
        profile = get_profile(args.profile, config_path=args.config)
    except KeyError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    backend = _make_backend(args)
    hardware_sampler = _make_hardware_sampler(args)

    report = run_benchmark(
        backend=backend,
        profile=profile,
        hardware_sampler=hardware_sampler,
        seed=args.seed,
        context_tokens=args.context_tokens,
        fixture_dir=args.fixture_dir,
        run_id=args.run_id,
    )
    paths = save_run_report(report, args.output_dir)

    verdict = "PASS" if report.overall_passed else "FAIL"
    print(
        f"Run {report.run_id} | Profile: {profile.display_name} ({profile.status}) | "
        f"Backend: {report.backend_name} | Verdict: {verdict}"
    )
    for gate in report.gates:
        mark = "PASS" if gate.passed else "FAIL"
        print(f"  [{mark}] {gate.name}: observed={gate.observed} threshold={gate.threshold} ({gate.message})")
    print(f"Saved reports: json={paths.get('json')} md={paths.get('markdown') or paths.get('md')}")
    return 0 if report.overall_passed else 1


def _cmd_compare(args: argparse.Namespace) -> int:
    run_dicts = []
    for path in args.runs:
        try:
            run_dicts.append(load_run_report(path))
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"Error loading '{path}': {exc}", file=sys.stderr)
            return 2

    comparison = compare_runs(run_dicts, output_dir=args.output_dir)
    out_paths = comparison.get("output_paths") or {}
    print(f"Compared {len(run_dicts)} runs into {args.output_dir}")
    if out_paths:
        print(f"Outputs: {out_paths}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "list-profiles":
        return _cmd_list_profiles(args)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compare":
        return _cmd_compare(args)
    parser.error(f"Unknown command: {args.command}")
    return 2
