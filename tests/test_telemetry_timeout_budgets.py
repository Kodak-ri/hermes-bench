"""Regression tests: gate budgets (tetos), background hardware sampling,
absent-telemetry invalidation, configurable --timeout, and the long
sustained-decode task at 64K."""

from __future__ import annotations

import io
import time
import unittest
from contextlib import redirect_stderr
from typing import List, Optional

from hermes_bench.backends.base import DEFAULT_TIMEOUT_S, OpenAICompatibleBackend
from hermes_bench.backends.mock import BadMockBackend, GoodMockBackend
from hermes_bench.cli import _build_parser, _make_backend
from hermes_bench.hardware import (
    RAM_BUDGET_MB,
    VRAM_BUDGET_MB,
    MockHardwareSampler,
    PeriodicHardwareSampler,
    summarize_memory_samples,
)
from hermes_bench.loop_detector import LoopDetector
from hermes_bench.profiles.registry import get_profile, load_profiles
from hermes_bench.reporting.evaluator import evaluate_run
from hermes_bench.runner import run_benchmark
from hermes_bench.schemas import (
    HardwareSummary,
    MemorySample,
    ModelProfile,
    TaskResult,
)
from hermes_bench.tasks.long_context import run_sustained_decode_suite


def _hw(
    *,
    source: str = "mock:rtx3060ti_in_budget",
    samples: Optional[List[MemorySample]] = None,
    peak_vram_mb: float = 6900.0,
    peak_ram_mb: float = 11200.0,
) -> HardwareSummary:
    if samples is None:
        samples = [
            MemorySample(0.1, peak_vram_mb, 8192.0, peak_ram_mb, 16384.0, source, 65536)
        ]
    return HardwareSummary(
        target_vram_mb=VRAM_BUDGET_MB,
        target_ram_mb=RAM_BUDGET_MB,
        peak_vram_mb=peak_vram_mb,
        peak_ram_mb=peak_ram_mb,
        avg_vram_mb=peak_vram_mb,
        avg_ram_mb=peak_ram_mb,
        vram_within_budget=peak_vram_mb <= VRAM_BUDGET_MB,
        ram_within_budget=peak_ram_mb <= RAM_BUDGET_MB,
        samples_count=len(samples),
        source=source,
        samples=samples,
    )


def _gate(gates, name: str):
    return next(g for g in gates if g.name == name)


class TestGateBudgets(unittest.TestCase):
    def test_all_profiles_and_defaults_use_7168_14336_tetos(self) -> None:
        for prof in load_profiles().values():
            self.assertEqual(prof.target_vram_mb, 7168.0, prof.id)
            self.assertEqual(prof.target_ram_mb, 14336.0, prof.id)
        # Schema default for a bare profile is the budget, not physical total.
        bare = ModelProfile(
            id="x", display_name="X", status="candidate", quantization="Q4_K_M", notes=""
        )
        self.assertEqual((bare.target_vram_mb, bare.target_ram_mb), (7168.0, 14336.0))
        # Sampler summarize() defaults are the budgets too.
        sampler = MockHardwareSampler(preset="rtx3060ti_in_budget", seed=42)
        sampler.sample(65536)
        summary = sampler.summarize()
        self.assertEqual((summary.target_vram_mb, summary.target_ram_mb), (7168.0, 14336.0))
        self.assertTrue(summary.vram_within_budget)
        self.assertTrue(summary.ram_within_budget)
        # Physical totals remain visible on the samples themselves.
        self.assertEqual(summary.samples[0].vram_total_mb, 8192.0)
        self.assertEqual(summary.samples[0].ram_total_mb, 16384.0)

    def test_peak_between_budget_and_physical_total_fails_gate(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(GoodMockBackend(seed=42), profile, seed=42)
        # 7500 MB fits the physical 8192 MB card but exceeds the 7168 teto.
        hw = _hw(peak_vram_mb=7500.0)
        hw.vram_within_budget = True  # spoofed flag must not help
        overall, gates, _ = evaluate_run(profile, report.tasks, hw)
        self.assertFalse(overall)
        self.assertFalse(_gate(gates, "hardware_budget").passed)
        # Same for RAM: 15000 MB < 16384 physical, > 14336 teto.
        hw_ram = _hw(peak_ram_mb=15000.0)
        hw_ram.ram_within_budget = True
        overall2, gates2, _ = evaluate_run(profile, report.tasks, hw_ram)
        self.assertFalse(overall2)
        self.assertFalse(_gate(gates2, "hardware_budget").passed)
        # Exactly at the tetos passes the hardware gate.
        hw_edge = _hw(peak_vram_mb=7168.0, peak_ram_mb=14336.0)
        _, gates3, _ = evaluate_run(profile, report.tasks, hw_edge)
        self.assertTrue(_gate(gates3, "hardware_budget").passed)

    def test_summarize_defaults_to_budgets(self) -> None:
        samples = [MemorySample(0.1, 7500.0, 8192.0, 15000.0, 16384.0, "mock", 65536)]
        summary = summarize_memory_samples(samples)
        self.assertFalse(summary.vram_within_budget)
        self.assertFalse(summary.ram_within_budget)


class TestAbsentTelemetryInvalidatesRun(unittest.TestCase):
    def setUp(self) -> None:
        self.profile = get_profile("qwen3.6-baseline")
        self.tasks = run_benchmark(GoodMockBackend(seed=42), self.profile, seed=42).tasks

    def test_no_gpu_source_fails_even_with_positive_ram(self) -> None:
        hw = _hw(
            source="system:procfs_no_gpu",
            peak_vram_mb=0.0,
            samples=[
                MemorySample(0.1, 0.0, 0.0, 6400.0, 16384.0, "system:procfs_no_gpu", 65536)
            ],
        )
        overall, gates, summary = evaluate_run(
            self.profile, self.tasks, hw, require_real_telemetry=True
        )
        self.assertFalse(overall)
        gate = _gate(gates, "hardware_budget")
        self.assertFalse(gate.passed)
        self.assertIn("invalid", gate.message)
        self.assertFalse(summary["hardware_telemetry_valid"])
        self.assertFalse(gate.observed["telemetry_valid"])

    def test_single_zero_vram_sample_among_good_ones_invalidates(self) -> None:
        samples = [
            MemorySample(0.1, 6900.0, 8192.0, 11200.0, 16384.0, "system:nvidia-smi+procfs", 65536),
            MemorySample(0.4, 0.0, 0.0, 11200.0, 16384.0, "system:procfs_no_gpu", 65536),
            MemorySample(0.7, 6950.0, 8192.0, 11300.0, 16384.0, "system:nvidia-smi+procfs", 65536),
        ]
        hw = _hw(source="system:nvidia-smi+procfs", samples=samples, peak_vram_mb=6950.0)
        overall, gates, _ = evaluate_run(
            self.profile, self.tasks, hw, require_real_telemetry=True
        )
        self.assertFalse(overall)
        self.assertFalse(_gate(gates, "hardware_budget").passed)

    def test_mock_telemetry_behind_real_backend_invalid_but_mock_run_ok(self) -> None:
        hw = _hw()  # mock source, positive readings, within budget
        overall_real, gates_real, _ = evaluate_run(
            self.profile, self.tasks, hw, require_real_telemetry=True
        )
        self.assertFalse(overall_real)
        self.assertFalse(_gate(gates_real, "hardware_budget").passed)
        # The very same telemetry is fine for a mock backend run.
        overall_mock, gates_mock, summary_mock = evaluate_run(self.profile, self.tasks, hw)
        self.assertTrue(overall_mock)
        self.assertTrue(_gate(gates_mock, "hardware_budget").passed)
        self.assertTrue(summary_mock["hardware_telemetry_valid"])

    def test_real_backend_with_system_telemetry_passes_hardware_gate(self) -> None:
        hw = _hw(
            source="system:nvidia-smi+procfs",
            samples=[
                MemorySample(0.1, 6900.0, 8192.0, 11200.0, 16384.0,
                             "system:nvidia-smi+procfs", 65536)
            ],
        )
        overall, gates, _ = evaluate_run(
            self.profile, self.tasks, hw, require_real_telemetry=True
        )
        self.assertTrue(overall)
        self.assertTrue(_gate(gates, "hardware_budget").passed)


class TestBackgroundSampling(unittest.TestCase):
    def test_periodic_sampler_records_peak_during_execution(self) -> None:
        class SpikySampler:
            source = "mock:spiky"

            def __init__(self) -> None:
                self.calls = 0
                self._samples: List[MemorySample] = []

            def sample(self, context_tokens: int = 0) -> MemorySample:
                self.calls += 1
                # Peak only exists while "generation" is running (calls 2..4).
                vram = 7100.0 if 2 <= self.calls <= 4 else 5000.0
                obs = MemorySample(
                    float(self.calls), vram, 8192.0, 10000.0, 16384.0,
                    self.source, context_tokens,
                )
                self._samples.append(obs)
                return obs

            def summarize(self, target_vram_mb=VRAM_BUDGET_MB, target_ram_mb=RAM_BUDGET_MB):
                return summarize_memory_samples(
                    self._samples,
                    target_vram_mb=target_vram_mb,
                    target_ram_mb=target_ram_mb,
                    source=self.source,
                )

        inner = SpikySampler()
        sampler = PeriodicHardwareSampler(inner, interval_s=0.02)
        sampler.sample(context_tokens=0)  # idle sample: low
        with sampler:
            time.sleep(0.12)  # simulated long generation
        sampler.sample(context_tokens=0)  # after the fact: low again
        summary = sampler.summarize()
        self.assertGreaterEqual(sampler.background_samples, 3)
        self.assertEqual(summary.peak_vram_mb, 7100.0)
        self.assertEqual(summary.samples_count, len(summary.samples))

    def test_runner_samples_during_suites_not_only_after(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        sampler = MockHardwareSampler(preset="rtx3060ti_in_budget", seed=42)

        class SlowGoodBackend(GoodMockBackend):
            def generate(self, messages, tools=None, **kwargs):  # type: ignore[override]
                time.sleep(0.03)
                return super().generate(messages, tools=tools, **kwargs)

        report = run_benchmark(
            SlowGoodBackend(seed=42),
            profile,
            hardware_sampler=sampler,
            seed=42,
            hardware_sample_interval_s=0.02,
        )
        self.assertTrue(report.overall_passed)
        self.assertGreater(report.summary_metrics["hardware_background_samples"], 0)
        self.assertEqual(
            report.hardware_summary.samples_count,
            len(report.hardware_summary.samples),
        )
        # Background samples at 64K context exist (taken mid-suite).
        self.assertTrue(
            any(s.context_tokens >= 60000 for s in report.hardware_summary.samples)
        )

    def test_periodic_sampler_rejects_non_positive_interval(self) -> None:
        with self.assertRaises(ValueError):
            PeriodicHardwareSampler(MockHardwareSampler(seed=1), interval_s=0.0)


class TestTimeoutConfigurable(unittest.TestCase):
    def test_backend_default_timeout_is_600(self) -> None:
        self.assertEqual(DEFAULT_TIMEOUT_S, 600.0)
        backend = OpenAICompatibleBackend()
        self.assertEqual(backend.timeout_s, 600.0)

    def test_cli_timeout_default_and_override_reach_backend(self) -> None:
        parser = _build_parser()
        args = parser.parse_args(
            ["run", "--backend", "openai_compat", "--profile", "puli",
             "--output-dir", "/tmp/out"]
        )
        self.assertEqual(args.timeout, 600.0)
        backend = _make_backend(args)
        self.assertIsInstance(backend, OpenAICompatibleBackend)
        self.assertEqual(backend.timeout_s, 600.0)  # type: ignore[attr-defined]

        args2 = parser.parse_args(
            ["run", "--backend", "openai_compat", "--profile", "puli",
             "--output-dir", "/tmp/out", "--timeout", "1800"]
        )
        self.assertEqual(_make_backend(args2).timeout_s, 1800.0)  # type: ignore[attr-defined]

    def test_cli_timeout_must_be_positive(self) -> None:
        parser = _build_parser()
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            parser.parse_args(
                ["run", "--backend", "openai_compat", "--profile", "puli",
                 "--output-dir", "/tmp/out", "--timeout", "0"]
            )
        with self.assertRaises(ValueError):
            OpenAICompatibleBackend(timeout_s=-5.0)
        with self.assertRaises(ValueError):
            OpenAICompatibleBackend(timeout_s=float("inf"))


class TestLongSustainedDecodeTask(unittest.TestCase):
    def test_good_mock_generates_512_to_1024_tokens_and_passes(self) -> None:
        result = run_sustained_decode_suite(GoodMockBackend(seed=42), LoopDetector(), seed=42)[0]
        self.assertEqual(result.category, "sustained_decode")
        self.assertTrue(result.passed, result.details)
        self.assertGreaterEqual(result.details["decode_tokens"], 512)
        self.assertLessEqual(result.details["decode_tokens"], 1024)
        self.assertGreater(result.details["tail_min_decode_tok_s"], 15.0)
        self.assertGreaterEqual(result.details["chunk_window_count"], 8)
        self.assertFalse(result.loop_result.loop_detected)

    def test_bad_mocks_fail_coherently(self) -> None:
        composite = run_sustained_decode_suite(
            BadMockBackend(mode="composite", seed=42), LoopDetector(), seed=42
        )[0]
        self.assertFalse(composite.passed)
        self.assertLess(composite.details["decode_tokens"], 512)

        slow = run_sustained_decode_suite(
            BadMockBackend(mode="slow_decode_64k", seed=42), LoopDetector(), seed=42
        )[0]
        self.assertFalse(slow.passed)
        self.assertGreaterEqual(slow.details["decode_tokens"], 512)
        self.assertLessEqual(slow.details["tail_min_decode_tok_s"], 15.0)

        # Single-dimension failures still pass the decode task itself.
        for mode in ("vram_spillover", "ram_spillover", "deep_needle_miss"):
            result = run_sustained_decode_suite(
                BadMockBackend(mode=mode, seed=42), LoopDetector(), seed=42
            )[0]
            self.assertTrue(result.passed, f"{mode}: {result.details}")

    def test_short_needle_answers_cannot_feed_decode_gate(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(GoodMockBackend(seed=42), profile, seed=42)
        # Remove the long-generation task: fast short answers remain, but
        # the gate must fail closed.
        tasks = [t for t in report.tasks if t.category != "sustained_decode"]
        overall, gates, summary = evaluate_run(profile, tasks, report.hardware_summary)
        self.assertFalse(overall)
        self.assertFalse(_gate(gates, "sustained_decode_64k").passed)
        self.assertIsNone(summary["sustained_decode_tok_s_64k"])

    def test_tail_throttle_fails_despite_fast_burst_and_mean(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(GoodMockBackend(seed=42), profile, seed=42)
        tasks: List[TaskResult] = []
        for task in report.tasks:
            if task.category == "sustained_decode":
                metric = task.metrics[0]
                # Mean window rate ~24 tok/s, but the tail collapses.
                metric.chunk_decode_tok_s = [40.0, 38.0, 36.0, 34.0, 12.0, 11.0, 10.0, 10.0]
                metric.decode_tok_s = 24.0
            tasks.append(task)
        overall, gates, summary = evaluate_run(profile, tasks, report.hardware_summary)
        self.assertFalse(overall)
        self.assertFalse(_gate(gates, "sustained_decode_64k").passed)
        self.assertLessEqual(summary["sustained_decode_tok_s_64k"], 15.0)


class TestProfileMetadata(unittest.TestCase):
    def test_glimmer_profile_and_ternary_metadata(self) -> None:
        profiles = load_profiles()
        self.assertIn("glimmer-1.5-iq3", profiles)
        glimmer = profiles["glimmer-1.5-iq3"]
        self.assertEqual(glimmer.display_name, "Glimmer 1.5 IQ3")
        self.assertEqual(glimmer.quantization, "IQ3")
        self.assertEqual(glimmer.status, "candidate")
        for pid in ("pack-of-pups", "puli"):
            self.assertEqual(profiles[pid].quantization, "ternary", pid)
            self.assertNotEqual(profiles[pid].quantization, "Q4_K_M", pid)


if __name__ == "__main__":
    unittest.main()
