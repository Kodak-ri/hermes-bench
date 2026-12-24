"""Unit tests for configurable profiles, hard cutoff gates, and Markdown/JSON reporting."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import List, Optional

from hermes_bench.profiles.registry import (
    get_profile,
    list_profile_ids,
    load_profiles,
)
from hermes_bench.reporting.comparator import (
    compare_runs,
    load_run_report,
    render_comparison_markdown,
    render_run_markdown,
    save_run_report,
)
from hermes_bench.reporting.evaluator import evaluate_run
from hermes_bench.schemas import (
    GenerationMetrics,
    HardwareSummary,
    LoopDetectionResult,
    MemorySample,
    ModelProfile,
    RunReport,
    TaskResult,
)


def _make_metrics(
    *,
    context_tokens: int = 65536,
    decode_tokens: int = 64,
    decode_tok_s: float = 19.5,
    prefill_tok_s: float = 240.0,
    chunk_decode_tok_s: Optional[List[float]] = None,
    decode_ms: Optional[float] = None,
    ttft_ms: float = 275.0,
) -> GenerationMetrics:
    actual_decode_ms = (
        decode_ms
        if decode_ms is not None
        else ((decode_tokens / decode_tok_s) * 1000.0 if decode_tok_s > 0 else 1000.0)
    )
    prefill_ms = (context_tokens / prefill_tok_s) * 1000.0 if prefill_tok_s > 0 else 100.0
    return GenerationMetrics(
        prompt_tokens=context_tokens,
        prefill_tokens=context_tokens,
        decode_tokens=decode_tokens,
        prefill_ms=prefill_ms,
        decode_ms=actual_decode_ms,
        ttft_ms=ttft_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        context_tokens=context_tokens,
        chunk_decode_tok_s=list(chunk_decode_tok_s) if chunk_decode_tok_s is not None else [],
    )


def _make_hardware(
    *,
    peak_vram_mb: float = 6900.0,
    peak_ram_mb: float = 11200.0,
    target_vram_mb: float = 7168.0,
    target_ram_mb: float = 14336.0,
    samples_count: int = 4,
    vram_within_budget: Optional[bool] = None,
    ram_within_budget: Optional[bool] = None,
    samples: Optional[List[MemorySample]] = None,
) -> HardwareSummary:
    v_ok = (peak_vram_mb <= target_vram_mb) if vram_within_budget is None else vram_within_budget
    r_ok = (peak_ram_mb <= target_ram_mb) if ram_within_budget is None else ram_within_budget
    if samples is None and samples_count > 0:
        samples = [
            MemorySample(
                timestamp_s=float(i),
                vram_used_mb=peak_vram_mb,
                vram_total_mb=8192.0,
                ram_used_mb=peak_ram_mb,
                ram_total_mb=16384.0,
                source="mock",
                context_tokens=65536 if i == samples_count - 1 else 4096,
            )
            for i in range(samples_count)
        ]
    return HardwareSummary(
        target_vram_mb=target_vram_mb,
        target_ram_mb=target_ram_mb,
        peak_vram_mb=peak_vram_mb,
        peak_ram_mb=peak_ram_mb,
        avg_vram_mb=peak_vram_mb * 0.9,
        avg_ram_mb=peak_ram_mb * 0.9,
        vram_within_budget=v_ok,
        ram_within_budget=r_ok,
        samples_count=samples_count,
        source="mock",
        samples=samples or [],
    )


def _make_passing_tasks(
    *,
    decode_tok_s_64k: float = 19.5,
    chunk_decode_tok_s: Optional[List[float]] = None,
    decode_tokens_64k: int = 768,
    context_tokens_64k: int = 65536,
    decode_ms_64k: Optional[float] = None,
) -> List[TaskResult]:
    short_metric = _make_metrics(
        context_tokens=2048,
        decode_tokens=48,
        decode_tok_s=34.0,
        prefill_tok_s=420.0,
        ttft_ms=45.0,
    )
    lc_metric = _make_metrics(
        context_tokens=context_tokens_64k,
        decode_tokens=decode_tokens_64k,
        decode_tok_s=decode_tok_s_64k,
        prefill_tok_s=240.0,
        chunk_decode_tok_s=chunk_decode_tok_s,
        decode_ms=decode_ms_64k,
        ttft_ms=280.0,
    )
    # The decode gate is fed exclusively by this long-generation task.
    sd_metric = _make_metrics(
        context_tokens=context_tokens_64k,
        decode_tokens=decode_tokens_64k,
        decode_tok_s=decode_tok_s_64k,
        prefill_tok_s=240.0,
        chunk_decode_tok_s=chunk_decode_tok_s,
        decode_ms=decode_ms_64k,
        ttft_ms=280.0,
    )
    return [
        TaskResult(
            task_id="tc_multiturn_chain",
            category="tool_calling",
            passed=True,
            score=1.0,
            turns=3,
            clean_tool_calls=True,
            metrics=[short_metric],
        ),
        TaskResult(
            task_id="tc_parallel_fanout",
            category="tool_calling",
            passed=True,
            score=1.0,
            turns=2,
            clean_tool_calls=True,
            metrics=[short_metric],
        ),
        TaskResult(
            task_id="tc_error_recovery",
            category="tool_calling",
            passed=True,
            score=1.0,
            turns=3,
            clean_tool_calls=True,
            metrics=[short_metric],
        ),
        TaskResult(
            task_id="ce_fix_router_budget",
            category="code_edit",
            passed=True,
            score=1.0,
            turns=4,
            clean_tool_calls=True,
            metrics=[short_metric],
            details={"test_integrity_ok": True, "baseline_failed": True},
        ),
        TaskResult(
            task_id="lc_64k_d05",
            category="long_context",
            passed=True,
            score=1.0,
            turns=1,
            clean_tool_calls=True,
            metrics=[lc_metric],
            details={"depth": 0.05, "context_tokens": context_tokens_64k},
        ),
        TaskResult(
            task_id="lc_64k_d50",
            category="long_context",
            passed=True,
            score=1.0,
            turns=1,
            clean_tool_calls=True,
            metrics=[lc_metric],
            details={"depth": 0.50, "context_tokens": context_tokens_64k},
        ),
        TaskResult(
            task_id="lc_64k_d95",
            category="long_context",
            passed=True,
            score=1.0,
            turns=1,
            clean_tool_calls=True,
            metrics=[lc_metric],
            details={"depth": 0.95, "context_tokens": context_tokens_64k},
        ),
        TaskResult(
            task_id="decode_64k_long",
            category="sustained_decode",
            passed=True,
            score=1.0,
            turns=1,
            clean_tool_calls=True,
            metrics=[sd_metric],
            details={"context_tokens": context_tokens_64k, "decode_tokens": decode_tokens_64k},
        ),
        TaskResult(
            task_id="ls_loop_stress",
            category="loop_stress",
            passed=True,
            score=1.0,
            turns=1,
            clean_tool_calls=True,
            metrics=[short_metric],
        ),
    ]


def _make_run_report(
    run_id: str,
    profile: ModelProfile,
    tasks: List[TaskResult],
    hw: HardwareSummary,
    backend_name: str = "good_mock",
) -> RunReport:
    overall, gates, summary = evaluate_run(profile, tasks, hw)
    return RunReport(
        schema_version="1.0.0",
        run_id=run_id,
        timestamp_utc="2026-12-24T12:00:00Z",
        git_branch="feat/hermes-local-benchmark",
        git_commit="abc1234",
        seed=42,
        backend_name=backend_name,
        profile=profile,
        overall_passed=overall,
        gates=gates,
        summary_metrics=summary,
        hardware_summary=hw,
        tasks=tasks,
    )


class TestProfilesRegistry(unittest.TestCase):
    def test_builtin_six_profiles_and_calibration(self) -> None:
        profiles = load_profiles()
        expected_ids = [
            "qwen3.6-baseline",
            "pack-of-pups",
            "neutrino-2",
            "atomicchat-iq3",
            "glimmer-1.5-iq3",
            "puli",
        ]
        self.assertEqual(list(profiles.keys()), expected_ids)
        self.assertEqual(list_profile_ids(), expected_ids)

        expected_meta = {
            "qwen3.6-baseline": ("Qwen3.6 baseline", "baseline"),
            "pack-of-pups": ("Pack of Pups", "candidate"),
            "neutrino-2": ("Neutrino-2", "candidate"),
            "atomicchat-iq3": ("AtomicChat IQ3", "candidate"),
            "glimmer-1.5-iq3": ("Glimmer 1.5 IQ3", "candidate"),
            "puli": ("Puli", "observation"),
        }
        for pid, (display_name, status) in expected_meta.items():
            prof = get_profile(pid)
            self.assertEqual(prof.display_name, display_name)
            self.assertEqual(prof.status, status)
            self.assertEqual(prof.target_context_tokens, 65536)
            self.assertEqual(prof.target_vram_mb, 7168.0)
            self.assertEqual(prof.target_ram_mb, 14336.0)
            self.assertEqual(prof.min_sustained_decode_tok_s_at_64k, 15.0)
            self.assertTrue(prof.require_clean_tool_calls)
            self.assertTrue(prof.require_no_loop)
            self.assertEqual(prof.min_code_edit_pass_rate, 1.0)
            self.assertEqual(prof.min_long_context_recall, 0.90)

        # Pack of Pups and Puli are ternary models, not Q4_K_M.
        self.assertEqual(get_profile("pack-of-pups").quantization, "ternary")
        self.assertEqual(get_profile("puli").quantization, "ternary")
        self.assertEqual(get_profile("glimmer-1.5-iq3").quantization, "IQ3")

        puli = get_profile("puli")
        self.assertIn("em observação", puli.notes.lower())
        self.assertEqual(puli.extra.get("observation_label"), "em observação")

    def test_unknown_profile_raises_key_error(self) -> None:
        with self.assertRaises(KeyError):
            get_profile("nonexistent-model")

    def test_json_override_and_extension_all_layouts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            # 1. {"profiles": [...]} layout overriding built-in + adding new profile
            cfg1 = Path(tmp) / "override1.json"
            cfg1.write_text(
                json.dumps(
                    {
                        "profiles": [
                            {
                                "id": "puli",
                                "quantization": "IQ4_XS",
                                "extra": {"experiment": "v2"},
                            },
                            {
                                "id": "custom-hermes-8b",
                                "display_name": "Custom Hermes 8B",
                                "status": "candidate",
                                "quantization": "Q5_K_M",
                                "notes": "Custom test model",
                                "min_sustained_decode_tok_s_at_64k": 18.5,
                            },
                        ]
                    }
                ),
                encoding="utf-8",
            )
            puli = get_profile("puli", config_path=str(cfg1))
            self.assertEqual(puli.quantization, "IQ4_XS")
            self.assertEqual(puli.status, "observation")
            self.assertEqual(puli.target_vram_mb, 7168.0)
            self.assertEqual(puli.extra.get("observation_label"), "em observação")
            self.assertEqual(puli.extra.get("experiment"), "v2")

            custom = get_profile("custom-hermes-8b", config_path=str(cfg1))
            self.assertEqual(custom.display_name, "Custom Hermes 8B")
            self.assertEqual(custom.min_sustained_decode_tok_s_at_64k, 18.5)
            self.assertEqual(custom.target_context_tokens, 65536)

            # 2. Top-level dict mapping layout
            cfg2 = Path(tmp) / "override2.json"
            cfg2.write_text(
                json.dumps({"neutrino-2": {"min_long_context_recall": 0.95}}),
                encoding="utf-8",
            )
            n2 = get_profile("neutrino-2", config_path=str(cfg2))
            self.assertEqual(n2.min_long_context_recall, 0.95)
            self.assertEqual(n2.display_name, "Neutrino-2")

            # 3. Top-level list layout
            cfg3 = Path(tmp) / "override3.json"
            cfg3.write_text(
                json.dumps([{"id": "pack-of-pups", "max_reasoning_tokens": 1024}]),
                encoding="utf-8",
            )
            pop = get_profile("pack-of-pups", config_path=str(cfg3))
            self.assertEqual(pop.max_reasoning_tokens, 1024)

    def test_invalid_profile_configs_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad_status = Path(tmp) / "bad_status.json"
            bad_status.write_text(
                json.dumps({"profiles": [{"id": "puli", "status": "exempt"}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_profiles(config_path=str(bad_status))

            unknown_field = Path(tmp) / "unknown_field.json"
            unknown_field.write_text(
                json.dumps({"profiles": [{"id": "puli", "bypass_gates": True}]}),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_profiles(config_path=str(unknown_field))

            bad_json = Path(tmp) / "bad.json"
            bad_json.write_text("{not valid json", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_profiles(config_path=str(bad_json))

            with self.assertRaises(FileNotFoundError):
                load_profiles(config_path=str(Path(tmp) / "missing.json"))


class TestCutoffGateEvaluator(unittest.TestCase):
    def setUp(self) -> None:
        self.baseline = get_profile("qwen3.6-baseline")
        self.puli = get_profile("puli")

    def _gate_by_name(self, gates, name: str):
        for g in gates:
            if g.name == name:
                return g
        self.fail(f"Gate {name!r} not found")

    def test_passing_run_passes_all_gates_and_populates_summary_metrics(self) -> None:
        tasks = _make_passing_tasks(
            decode_tok_s_64k=19.5,
            chunk_decode_tok_s=[20.0, 19.6, 19.4, 19.2],
        )
        hw = _make_hardware()
        overall, gates, summary = evaluate_run(self.baseline, tasks, hw)
        self.assertTrue(overall)
        self.assertEqual(len(gates), 6)
        self.assertTrue(all(g.passed for g in gates))

        required_summary_keys = {
            "prefill_tok_s_64k",
            "sustained_decode_tok_s_64k",
            "avg_prefill_tok_s",
            "avg_decode_tok_s",
            "ttft_ms_64k",
            "tool_calling_pass_rate",
            "code_edit_pass_rate",
            "long_context_recall",
            "loop_incidents",
            "peak_vram_mb",
            "peak_ram_mb",
        }
        self.assertTrue(required_summary_keys.issubset(summary.keys()))
        self.assertGreater(summary["prefill_tok_s_64k"], 200.0)
        self.assertAlmostEqual(summary["sustained_decode_tok_s_64k"], 19.2, places=2)  # tail-window minimum
        self.assertEqual(summary["tool_calling_pass_rate"], 1.0)
        self.assertEqual(summary["code_edit_pass_rate"], 1.0)
        self.assertEqual(summary["long_context_recall"], 1.0)
        self.assertEqual(summary["loop_incidents"], 0)
        self.assertEqual(summary["peak_vram_mb"], 6900.0)
        self.assertEqual(summary["peak_ram_mb"], 11200.0)

    def test_sustained_decode_exact_15_0_fails_strictly_greater(self) -> None:
        tasks_15 = _make_passing_tasks(decode_tok_s_64k=15.0)
        overall, gates, _ = evaluate_run(self.baseline, tasks_15, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "sustained_decode_64k").passed)

        tasks_15_01 = _make_passing_tasks(decode_tok_s_64k=15.01)
        overall2, gates2, _ = evaluate_run(self.baseline, tasks_15_01, _make_hardware())
        self.assertTrue(overall2)
        self.assertTrue(self._gate_by_name(gates2, "sustained_decode_64k").passed)

    def test_sustained_decode_missing_64k_or_short_context_spoof_fails(self) -> None:
        # Context 4096 (even with 50 tok/s) must NOT qualify as 64K
        tasks_4k = _make_passing_tasks(decode_tok_s_64k=50.0, context_tokens_64k=4096)
        overall, gates, summary = evaluate_run(self.baseline, tasks_4k, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "sustained_decode_64k").passed)
        self.assertIsNone(summary["sustained_decode_tok_s_64k"])

        # Just below 95% of 65536 (int(65536 * 0.95) == 62259) must fail
        tasks_62258 = _make_passing_tasks(decode_tok_s_64k=25.0, context_tokens_64k=62258)
        overall2, gates2, _ = evaluate_run(self.baseline, tasks_62258, _make_hardware())
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "sustained_decode_64k").passed)

        # Exactly 62259 qualifies
        tasks_62259 = _make_passing_tasks(decode_tok_s_64k=20.0, context_tokens_64k=62259)
        overall3, gates3, _ = evaluate_run(self.baseline, tasks_62259, _make_hardware())
        self.assertTrue(overall3)
        self.assertTrue(self._gate_by_name(gates3, "sustained_decode_64k").passed)

    def test_sustained_decode_tiny_burst_and_tail_throttle_and_prefill_spoof_fail(self) -> None:
        # 1. Tiny burst (decode_tokens=15 << 512 minimum) at 64K fails
        tasks_tiny = _make_passing_tasks(decode_tok_s_64k=80.0, decode_tokens_64k=15)
        overall, gates, _ = evaluate_run(self.baseline, tasks_tiny, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "sustained_decode_64k").passed)

        # 2. Fast initial burst decaying into slow tail chunks fails
        tasks_decay = _make_passing_tasks(
            decode_tok_s_64k=18.5,
            chunk_decode_tok_s=[28.0, 24.0, 12.0, 11.0],
        )
        overall2, gates2, summary2 = evaluate_run(self.baseline, tasks_decay, _make_hardware())
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "sustained_decode_64k").passed)
        self.assertLess(summary2["sustained_decode_tok_s_64k"], 15.0)

        # 3. Prefill speed spoofed into decode_tok_s while decode_ms shows 10 tok/s fails
        tasks_spoof = _make_passing_tasks(
            decode_tok_s_64k=240.0,
            decode_tokens_64k=768,
            decode_ms_64k=76800.0,  # physically 10.0 tok/s
        )
        overall3, gates3, summary3 = evaluate_run(self.baseline, tasks_spoof, _make_hardware())
        self.assertFalse(overall3)
        self.assertFalse(self._gate_by_name(gates3, "sustained_decode_64k").passed)
        self.assertAlmostEqual(summary3["sustained_decode_tok_s_64k"], 10.0, places=2)

    def test_clean_tool_calls_gate_boundaries(self) -> None:
        # Missing tool_calling category
        tasks_no_tc = [t for t in _make_passing_tasks() if t.category != "tool_calling"]
        overall, gates, _ = evaluate_run(self.baseline, tasks_no_tc, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "clean_tool_calls").passed)

        # Tool call error on a code_edit task still fails clean_tool_calls gate
        tasks_dirty_ce = _make_passing_tasks()
        for t in tasks_dirty_ce:
            if t.category == "code_edit":
                t.tool_call_errors = ["malformed JSON args"]
        overall2, gates2, _ = evaluate_run(self.baseline, tasks_dirty_ce, _make_hardware())
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "clean_tool_calls").passed)

        # clean_tool_calls=False on a task fails even with empty tool_call_errors
        tasks_flag = _make_passing_tasks()
        tasks_flag[0].clean_tool_calls = False
        overall3, gates3, _ = evaluate_run(self.baseline, tasks_flag, _make_hardware())
        self.assertFalse(overall3)
        self.assertFalse(self._gate_by_name(gates3, "clean_tool_calls").passed)

    def test_no_reasoning_loop_gate_boundaries(self) -> None:
        # loop_detected=True
        tasks_loop = _make_passing_tasks()
        tasks_loop[0].loop_result = LoopDetectionResult(
            loop_detected=True,
            loop_type="reasoning_repeat",
            reason="repeated reasoning block",
        )
        overall, gates, summary = evaluate_run(self.baseline, tasks_loop, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "no_reasoning_loop").passed)
        self.assertEqual(summary["loop_incidents"], 1)

        # limit_exceeded=True even if loop_detected=False
        tasks_limit = _make_passing_tasks()
        tasks_limit[1].loop_result = LoopDetectionResult(
            loop_detected=False,
            loop_type="token_limit",
            reason="exceeded max_reasoning_tokens",
            token_count=3000,
            limit_exceeded=True,
        )
        overall2, gates2, _ = evaluate_run(self.baseline, tasks_limit, _make_hardware())
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "no_reasoning_loop").passed)

    def test_code_edit_gate_boundaries(self) -> None:
        # Missing code_edit task
        tasks_no_ce = [t for t in _make_passing_tasks() if t.category != "code_edit"]
        overall, gates, _ = evaluate_run(self.baseline, tasks_no_ce, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "code_edit_tests").passed)

        # test_integrity_ok=False fails even if task.passed was set True
        tasks_tamper = _make_passing_tasks()
        for t in tasks_tamper:
            if t.category == "code_edit":
                t.details["test_integrity_ok"] = False
        overall2, gates2, _ = evaluate_run(self.baseline, tasks_tamper, _make_hardware())
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "code_edit_tests").passed)

    def test_long_context_recall_and_deep_blackout(self) -> None:
        # Mean recall below 0.90 fails
        tasks_low = _make_passing_tasks()
        for t in tasks_low:
            if t.category == "long_context":
                t.score = 0.85
        overall, gates, _ = evaluate_run(self.baseline, tasks_low, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "long_context_recall").passed)

        # Total blackout at deep depth (0.95 -> 0.0) MUST fail even if mean >= 0.90
        tasks_blackout = _make_passing_tasks()
        lc_metric = _make_metrics(context_tokens=65536, decode_tokens=64, decode_tok_s=19.5)
        for i in range(10):
            tasks_blackout.append(
                TaskResult(
                    task_id=f"lc_shallow_{i}",
                    category="long_context",
                    passed=True,
                    score=1.0,
                    turns=1,
                    clean_tool_calls=True,
                    metrics=[lc_metric],
                    details={"depth": 0.05},
                )
            )
        for t in tasks_blackout:
            if t.task_id == "lc_64k_d95":
                t.score = 0.0
                t.passed = False
        overall2, gates2, summary2 = evaluate_run(self.baseline, tasks_blackout, _make_hardware())
        self.assertGreaterEqual(summary2["long_context_recall"], 0.90)
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "long_context_recall").passed)

    def test_hardware_budget_gate_and_spoof_resistance(self) -> None:
        tasks = _make_passing_tasks()

        # Zero samples fails
        overall0, gates0, _ = evaluate_run(
            self.baseline, tasks, _make_hardware(samples_count=0, samples=[])
        )
        self.assertFalse(overall0)
        self.assertFalse(self._gate_by_name(gates0, "hardware_budget").passed)

        # Exceeding VRAM fails even if vram_within_budget flag is spoofed True
        overall1, gates1, _ = evaluate_run(
            self.baseline,
            tasks,
            _make_hardware(peak_vram_mb=8500.0, vram_within_budget=True),
        )
        self.assertFalse(overall1)
        self.assertFalse(self._gate_by_name(gates1, "hardware_budget").passed)

        # Exceeding RAM fails
        overall2, gates2, _ = evaluate_run(
            self.baseline,
            tasks,
            _make_hardware(peak_ram_mb=17000.0),
        )
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "hardware_budget").passed)

        # Individual raw sample exceeding VRAM budget fails even if peak_vram_mb lied
        spiked_samples = [
            MemorySample(0.0, 6500.0, 8192.0, 10000.0, 16384.0, "mock", 4096),
            MemorySample(1.0, 9100.0, 8192.0, 10000.0, 16384.0, "mock", 65536),
        ]
        overall3, gates3, _ = evaluate_run(
            self.baseline,
            tasks,
            _make_hardware(
                peak_vram_mb=6500.0,
                vram_within_budget=True,
                samples_count=2,
                samples=spiked_samples,
            ),
        )
        self.assertFalse(overall3)
        self.assertFalse(self._gate_by_name(gates3, "hardware_budget").passed)

    def test_puli_observation_profile_never_bypasses_gates(self) -> None:
        # Bad metrics under Puli MUST fail overall_passed
        bad_tasks = _make_passing_tasks(decode_tok_s_64k=11.2)
        bad_tasks[0].passed = False
        bad_tasks[0].clean_tool_calls = False
        bad_tasks[0].tool_call_errors = ["unrecovered error"]
        overall, gates, summary = evaluate_run(
            self.puli, bad_tasks, _make_hardware(peak_vram_mb=8900.0)
        )
        self.assertFalse(overall)
        self.assertTrue(summary["observation_mode"])
        self.assertEqual(summary["profile_status"], "observation")
        self.assertFalse(self._gate_by_name(gates, "clean_tool_calls").passed)
        self.assertFalse(self._gate_by_name(gates, "sustained_decode_64k").passed)
        self.assertFalse(self._gate_by_name(gates, "hardware_budget").passed)

        # Good metrics under Puli pass
        good_overall, _, _ = evaluate_run(self.puli, _make_passing_tasks(), _make_hardware())
        self.assertTrue(good_overall)

    def test_sustained_decode_rejects_non_long_context_spoof_and_4k_estimated_prompt(self) -> None:
        # Repro 1a: short tool_calling/code_edit turns claim 65536 ctx, 768
        # decode tokens @ 40 tok/s while the real long-generation task runs
        # at 11.0 tok/s -> MUST FAIL (only sustained_decode feeds the gate).
        tasks = _make_passing_tasks(decode_tok_s_64k=11.0)
        spoof_metric = _make_metrics(
            context_tokens=65536,
            decode_tokens=768,
            decode_tok_s=40.0,
            chunk_decode_tok_s=[40.0, 40.0, 40.0, 40.0],
        )
        for t in tasks:
            if t.category not in ("long_context", "sustained_decode"):
                t.metrics = [spoof_metric, spoof_metric]
        overall, gates, summary = evaluate_run(self.baseline, tasks, _make_hardware())
        self.assertFalse(overall)
        self.assertFalse(self._gate_by_name(gates, "sustained_decode_64k").passed)
        self.assertAlmostEqual(summary["sustained_decode_tok_s_64k"], 11.0, places=2)

        # Repro 1b: 4K run where backend lies context_tokens=65536 & prompt_tokens=65536
        # while task.details["estimated_prompt_tokens"] ~= 4096 -> MUST FAIL.
        tasks_4k_lie = _make_passing_tasks(decode_tok_s_64k=25.0, context_tokens_64k=65536)
        for t in tasks_4k_lie:
            if t.category in ("long_context", "sustained_decode"):
                t.details["estimated_prompt_tokens"] = 4096
        overall2, gates2, summary2 = evaluate_run(self.baseline, tasks_4k_lie, _make_hardware())
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "sustained_decode_64k").passed)
        self.assertIsNone(summary2["sustained_decode_tok_s_64k"])

        # Fast outlier cannot mask majority slow 64K runs (min(mean, median) <= 15.0)
        tasks_outlier = _make_passing_tasks(decode_tok_s_64k=11.0)
        fast_metric = _make_metrics(context_tokens=65536, decode_tokens=768, decode_tok_s=90.0)
        for t in tasks_outlier:
            if t.task_id == "lc_64k_d05":
                t.metrics = [fast_metric]
        overall3, gates3, summary3 = evaluate_run(self.baseline, tasks_outlier, _make_hardware())
        self.assertFalse(overall3)
        self.assertFalse(self._gate_by_name(gates3, "sustained_decode_64k").passed)
        self.assertAlmostEqual(summary3["sustained_decode_tok_s_64k"], 11.0, places=2)

        # Spoofed context_tokens=65536 with tiny prompt_tokens=512 -> MUST FAIL.
        tasks_prompt_lie = _make_passing_tasks(decode_tok_s_64k=25.0)
        for t in tasks_prompt_lie:
            if t.category in ("long_context", "sustained_decode"):
                t.metrics[0].prompt_tokens = 512
        overall4, gates4, _ = evaluate_run(self.baseline, tasks_prompt_lie, _make_hardware())
        self.assertFalse(overall4)
        self.assertFalse(self._gate_by_name(gates4, "sustained_decode_64k").passed)

    def test_hardware_budget_rejects_empty_samples_and_zero_readings(self) -> None:
        tasks = _make_passing_tasks()

        # Repro 2a: samples_count > 0 but samples=[] -> MUST FAIL.
        hw_empty = HardwareSummary(
            target_vram_mb=7168.0,
            target_ram_mb=14336.0,
            peak_vram_mb=6000.0,
            peak_ram_mb=10000.0,
            avg_vram_mb=6000.0,
            avg_ram_mb=10000.0,
            vram_within_budget=True,
            ram_within_budget=True,
            samples_count=5,
            source="spoof",
            samples=[],
        )
        overall1, gates1, _ = evaluate_run(self.baseline, tasks, hw_empty)
        self.assertFalse(overall1)
        self.assertFalse(self._gate_by_name(gates1, "hardware_budget").passed)

        # Repro 2b: all-zero 0.0 MB readings under mock source -> MUST FAIL.
        hw_zero = HardwareSummary(
            target_vram_mb=7168.0,
            target_ram_mb=14336.0,
            peak_vram_mb=0.0,
            peak_ram_mb=0.0,
            avg_vram_mb=0.0,
            avg_ram_mb=0.0,
            vram_within_budget=True,
            ram_within_budget=True,
            samples_count=1,
            source="mock",
            samples=[MemorySample(0.1, 0.0, 8192.0, 0.0, 16384.0, "mock", 65536)],
        )
        overall2, gates2, _ = evaluate_run(self.baseline, tasks, hw_zero)
        self.assertFalse(overall2)
        self.assertFalse(self._gate_by_name(gates2, "hardware_budget").passed)

        # Zero VRAM on an explicit no_gpu source -> run INVALID, gate FAILS
        # (absent GPU telemetry is not evidence the budget was respected).
        hw_no_gpu = HardwareSummary(
            target_vram_mb=7168.0,
            target_ram_mb=14336.0,
            peak_vram_mb=0.0,
            peak_ram_mb=6400.0,
            avg_vram_mb=0.0,
            avg_ram_mb=6200.0,
            vram_within_budget=True,
            ram_within_budget=True,
            samples_count=1,
            source="system:procfs_no_gpu",
            samples=[MemorySample(0.1, 0.0, 0.0, 6400.0, 16384.0, "system:procfs_no_gpu", 65536)],
        )
        overall3, gates3, summary3 = evaluate_run(self.baseline, tasks, hw_no_gpu)
        self.assertFalse(overall3)
        self.assertFalse(self._gate_by_name(gates3, "hardware_budget").passed)
        self.assertFalse(summary3["hardware_telemetry_valid"])


class TestReportingAndComparator(unittest.TestCase):
    def test_save_load_and_single_run_markdown(self) -> None:
        puli = get_profile("puli")
        report = _make_run_report(
            run_id="puli_good_s42",
            profile=puli,
            tasks=_make_passing_tasks(),
            hw=_make_hardware(),
            backend_name="good_mock",
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_run_report(report, tmp)
            self.assertTrue(Path(paths["json"]).exists())
            self.assertTrue(Path(paths["markdown"]).exists())

            loaded = load_run_report(paths["json"])
            self.assertEqual(loaded["run_id"], "puli_good_s42")
            self.assertTrue(loaded["overall_passed"])

            md = Path(paths["markdown"]).read_text(encoding="utf-8")
            self.assertIn("**PASS**", md)
            self.assertIn("em observação", md)
            self.assertIn("sustained_decode_64k", md)
            self.assertIn("feat/hermes-local-benchmark", md)
            self.assertEqual(md, render_run_markdown(loaded))

    def test_save_run_report_sanitizes_traversal_run_id(self) -> None:
        report = _make_run_report(
            run_id="../../evil/run",
            profile=get_profile("qwen3.6-baseline"),
            tasks=_make_passing_tasks(),
            hw=_make_hardware(),
        )
        with tempfile.TemporaryDirectory() as tmp:
            paths = save_run_report(report, tmp)
            self.assertEqual(Path(paths["json"]).parent.resolve(), Path(tmp).resolve())
            self.assertEqual(Path(paths["markdown"]).parent.resolve(), Path(tmp).resolve())

    def test_compare_runs_baseline_selection_deltas_and_determinism(self) -> None:
        # Place candidate first, baseline second, failing observation third
        # Baseline selection must pick qwen3.6-baseline (status="baseline")
        r_cand = _make_run_report(
            run_id="pups_good_s42",
            profile=get_profile("pack-of-pups"),
            tasks=_make_passing_tasks(decode_tok_s_64k=21.5),
            hw=_make_hardware(peak_vram_mb=7100.0, peak_ram_mb=11500.0),
            backend_name="good_mock",
        ).to_dict()

        r_base = _make_run_report(
            run_id="qwen_base_s42",
            profile=get_profile("qwen3.6-baseline"),
            tasks=_make_passing_tasks(decode_tok_s_64k=19.5),
            hw=_make_hardware(peak_vram_mb=6900.0, peak_ram_mb=11200.0),
            backend_name="good_mock",
        ).to_dict()

        bad_tasks = _make_passing_tasks(decode_tok_s_64k=11.0)
        bad_tasks[0].passed = False
        bad_tasks[0].clean_tool_calls = False
        bad_tasks[0].tool_call_errors = ["bad json"]
        bad_tasks[1].loop_result = LoopDetectionResult(
            loop_detected=True,
            loop_type="reasoning_repeat",
            reason="repeated thought",
        )
        r_puli_fail = _make_run_report(
            run_id="puli_bad_s42",
            profile=get_profile("puli"),
            tasks=bad_tasks,
            hw=_make_hardware(peak_vram_mb=8700.0, peak_ram_mb=12000.0),
            backend_name="bad_mock",
        ).to_dict()

        with tempfile.TemporaryDirectory() as tmp1, tempfile.TemporaryDirectory() as tmp2:
            cmp1 = compare_runs([r_cand, r_base, r_puli_fail], output_dir=tmp1)
            cmp2 = compare_runs([r_cand, r_base, r_puli_fail], output_dir=tmp2)

            self.assertEqual(cmp1, cmp2)
            self.assertEqual(cmp1["baseline_run_id"], "qwen_base_s42")
            self.assertEqual(cmp1["baseline_profile_id"], "qwen3.6-baseline")
            self.assertEqual(cmp1["total_runs"], 3)
            self.assertEqual(cmp1["passed_runs"], 2)
            self.assertEqual(cmp1["failed_runs"], 1)

            # Verify exact delta for pack-of-pups vs qwen3.6-baseline (+2.0 tok/s, +200 MB VRAM)
            pups_delta = next(d for d in cmp1["deltas"] if d["run_id"] == "pups_good_s42")
            self.assertAlmostEqual(pups_delta["metrics"]["sustained_decode_tok_s_64k"], 2.0, places=2)
            self.assertAlmostEqual(pups_delta["metrics"]["peak_vram_mb"], 200.0, places=2)

            # Byte-for-byte reproducibility across directories
            json1 = (Path(tmp1) / "comparison.json").read_text(encoding="utf-8")
            json2 = (Path(tmp2) / "comparison.json").read_text(encoding="utf-8")
            md1 = (Path(tmp1) / "comparison.md").read_text(encoding="utf-8")
            md2 = (Path(tmp2) / "comparison.md").read_text(encoding="utf-8")
            self.assertEqual(json1, json2)
            self.assertEqual(md1, md2)
            self.assertEqual(md1, render_comparison_markdown(cmp1))

            # Verify required Markdown sections and content
            for expected_fragment in (
                "## Side-by-Side Summary",
                "## Delta vs Baseline",
                "## Gate-by-Gate Breakdown",
                "### Failure Reasons",
                "## Per-Task Comparison Matrix",
                "## Reproducibility",
                "em observação",
                "`puli_bad_s42`",
                "+2.00",
                "[TOOL_ERR]",
                "[LOOP]",
                "feat/hermes-local-benchmark",
            ):
                self.assertIn(expected_fragment, md1)

    def test_compare_runs_empty_raises(self) -> None:
        with self.assertRaises(ValueError):
            compare_runs([])


if __name__ == "__main__":
    unittest.main()
