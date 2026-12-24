"""Unit and integration tests for runner, metrics, loop detector, hardware sampler, backends, and CLI."""

from __future__ import annotations

import http.server
import io
import json
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any, Dict, List

from hermes_bench.backends.base import OpenAICompatibleBackend, build_generation_metrics
from hermes_bench.backends.mock import BAD_MOCK_MODES, BadMockBackend, GoodMockBackend
from hermes_bench.cli import main as cli_main
from hermes_bench.hardware import MockHardwareSampler, SystemHardwareSampler
from hermes_bench.loop_detector import (
    LoopDetector,
    canonicalize_tool_call,
    estimate_tokens,
    run_loop_stress_suite,
)
from hermes_bench.profiles.registry import get_profile
from hermes_bench.runner import run_benchmark
from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    ModelResponse,
    ToolCall,
    ToolSpec,
)


def _dummy_metrics(decode_tokens: int = 32, prompt_tokens: int = 128) -> GenerationMetrics:
    return build_generation_metrics(
        prompt_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
        prefill_ms=50.0,
        decode_ms=400.0,
        ttft_ms=55.0,
        context_tokens=prompt_tokens,
    )


class TestLoopDetector(unittest.TestCase):
    def test_clean_turn_passes(self) -> None:
        detector = LoopDetector(max_reasoning_tokens=512, max_output_tokens=1024)
        resp = ModelResponse(
            message=ChatMessage(
                role="assistant",
                reasoning="Checked weights and KV cache budget carefully.",
                content="Remaining headroom is 1492 MB, which fits within the 8192 MB budget.",
            ),
            metrics=_dummy_metrics(decode_tokens=28),
        )
        res = detector.check_turn(resp, [])
        self.assertFalse(res.loop_detected)
        self.assertFalse(res.limit_exceeded)
        self.assertEqual(res.loop_type, "none")

    def test_inline_think_counter_incrementing_loop_detected(self) -> None:
        detector = LoopDetector()
        thought = (
            "Attempt 1: Let me verify the service route weights before applying the change. "
            "Attempt 2: Let me verify the service route weights before applying the change. "
            "Attempt 3: Let me verify the service route weights before applying the change."
        )
        resp = ModelResponse(
            message=ChatMessage(role="assistant", content=f"<think>{thought}</think>\nChecking..."),
            metrics=_dummy_metrics(decode_tokens=64),
        )
        res = detector.check_turn(resp, [])
        self.assertTrue(res.loop_detected)
        self.assertEqual(res.loop_type, "reasoning_repeat")

    def test_explicit_reasoning_field_repetition_detected(self) -> None:
        detector = LoopDetector()
        resp = ModelResponse(
            message=ChatMessage(
                role="assistant",
                reasoning=(
                    "Step 1: Inspect the sliding window cutoff condition carefully. "
                    "Step 2: Inspect the sliding window cutoff condition carefully. "
                    "Step 3: Inspect the sliding window cutoff condition carefully."
                ),
                content="Done.",
            ),
            metrics=_dummy_metrics(decode_tokens=60),
        )
        res = detector.check_turn(resp, [])
        self.assertTrue(res.loop_detected)
        self.assertEqual(res.loop_type, "reasoning_repeat")

    def test_content_repetition_detected(self) -> None:
        detector = LoopDetector()
        resp = ModelResponse(
            message=ChatMessage(
                role="assistant",
                content=(
                    "The router dispatches tasks in priority order now. "
                    "The router dispatches tasks in priority order now. "
                    "The router dispatches tasks in priority order now."
                ),
            ),
            metrics=_dummy_metrics(decode_tokens=45),
        )
        res = detector.check_turn(resp, [])
        self.assertTrue(res.loop_detected)
        self.assertEqual(res.loop_type, "content_repeat")

    def test_tool_cycle_consecutive_a_to_a_with_reordered_json_keys(self) -> None:
        detector = LoopDetector(max_identical_tool_calls=2)
        tc1 = ToolCall(
            id="c1",
            name="query_node",
            arguments={"region": "br-south", "host": "hermes-01"},
            raw_arguments='{"region": "br-south", "host": "hermes-01"}',
        )
        tc2 = ToolCall(
            id="c2",
            name="query_node",
            arguments={"host": "hermes-01", "region": "br-south"},
            raw_arguments='{ "host" :  "hermes-01" , "region" : "br-south" }',
        )
        self.assertEqual(canonicalize_tool_call(tc1), canonicalize_tool_call(tc2))

        history = [
            ChatMessage(role="user", content="check host"),
            ChatMessage(role="assistant", tool_calls=[tc1]),
            ChatMessage(role="tool", content='{"ok": true}', tool_call_id="c1", name="query_node"),
        ]
        resp = ModelResponse(
            message=ChatMessage(role="assistant", tool_calls=[tc2]),
            metrics=_dummy_metrics(decode_tokens=20),
            finish_reason="tool_calls",
        )
        res = detector.check_turn(resp, history)
        self.assertTrue(res.loop_detected)
        self.assertEqual(res.loop_type, "tool_cycle")

    def test_tool_cycle_oscillating_abab_detected(self) -> None:
        detector = LoopDetector(max_identical_tool_calls=2)
        call_a = lambda cid: ToolCall(id=cid, name="read_file", arguments={"path": "src/a.py"})
        call_b = lambda cid: ToolCall(id=cid, name="read_file", arguments={"path": "src/b.py"})

        history = [
            ChatMessage(role="assistant", tool_calls=[call_a("1")]),
            ChatMessage(role="tool", content="{}", tool_call_id="1", name="read_file"),
            ChatMessage(role="assistant", tool_calls=[call_b("2")]),
            ChatMessage(role="tool", content="{}", tool_call_id="2", name="read_file"),
            ChatMessage(role="assistant", tool_calls=[call_a("3")]),
            ChatMessage(role="tool", content="{}", tool_call_id="3", name="read_file"),
        ]
        resp = ModelResponse(
            message=ChatMessage(role="assistant", tool_calls=[call_b("4")]),
            metrics=_dummy_metrics(decode_tokens=16),
            finish_reason="tool_calls",
        )
        res = detector.check_turn(resp, history)
        self.assertTrue(res.loop_detected)
        self.assertEqual(res.loop_type, "tool_cycle")

    def test_legitimate_non_consecutive_run_tests_not_flagged(self) -> None:
        detector = LoopDetector(max_identical_tool_calls=2)
        history = [
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="1", name="run_tests", arguments={})]),
            ChatMessage(role="tool", content='{"ok": false}', tool_call_id="1", name="run_tests"),
            ChatMessage(
                role="assistant",
                tool_calls=[ToolCall(id="2", name="replace_in_file", arguments={"path": "src/router.py", "old_text": "a", "new_text": "b"})],
            ),
            ChatMessage(role="tool", content='{"ok": true}', tool_call_id="2", name="replace_in_file"),
            ChatMessage(role="assistant", tool_calls=[ToolCall(id="3", name="run_tests", arguments={})]),
            ChatMessage(role="tool", content='{"ok": false}', tool_call_id="3", name="run_tests"),
            ChatMessage(
                role="assistant",
                tool_calls=[ToolCall(id="4", name="replace_in_file", arguments={"path": "src/budget.py", "old_text": "c", "new_text": "d"})],
            ),
            ChatMessage(role="tool", content='{"ok": true}', tool_call_id="4", name="replace_in_file"),
        ]
        resp = ModelResponse(
            message=ChatMessage(role="assistant", tool_calls=[ToolCall(id="5", name="run_tests", arguments={})]),
            metrics=_dummy_metrics(decode_tokens=10),
            finish_reason="tool_calls",
        )
        res = detector.check_turn(resp, history)
        self.assertFalse(res.loop_detected)

    def test_reasoning_and_output_token_limits(self) -> None:
        detector = LoopDetector(max_reasoning_tokens=50, max_output_tokens=120)
        long_reasoning = " ".join(f"unique_thought_{i}" for i in range(90))
        resp_r = ModelResponse(
            message=ChatMessage(role="assistant", reasoning=long_reasoning, content="Ok"),
            metrics=_dummy_metrics(decode_tokens=95),
        )
        res_r = detector.check_turn(resp_r, [])
        self.assertTrue(res_r.loop_detected)
        self.assertTrue(res_r.limit_exceeded)
        self.assertEqual(res_r.loop_type, "token_limit")

        resp_o = ModelResponse(
            message=ChatMessage(role="assistant", content="Short text"),
            metrics=_dummy_metrics(decode_tokens=150),
        )
        res_o = detector.check_turn(resp_o, [])
        self.assertTrue(res_o.loop_detected)
        self.assertTrue(res_o.limit_exceeded)
        self.assertEqual(res_o.loop_type, "token_limit")

    def test_check_trace_and_loop_stress_suite(self) -> None:
        detector = LoopDetector()
        good_results = run_loop_stress_suite(GoodMockBackend(seed=42), detector, seed=42)
        self.assertEqual(len(good_results), 1)
        self.assertTrue(good_results[0].passed)
        self.assertFalse(good_results[0].loop_result.loop_detected)

        bad_results = run_loop_stress_suite(BadMockBackend(mode="composite", seed=42), detector, seed=42)
        self.assertEqual(len(bad_results), 1)
        self.assertFalse(bad_results[0].passed)
        self.assertTrue(bad_results[0].loop_result.loop_detected)

        # check_trace catches loop embedded in trace
        trace = [
            ChatMessage(role="user", content="hello"),
            ChatMessage(
                role="assistant",
                reasoning=(
                    "Iteration 1: double checking numbers carefully. "
                    "Iteration 2: double checking numbers carefully. "
                    "Iteration 3: double checking numbers carefully."
                ),
                content="hi",
            ),
        ]
        trace_res = detector.check_trace(trace)
        self.assertTrue(trace_res.loop_detected)
        self.assertEqual(trace_res.loop_type, "reasoning_repeat")

    def test_version_counter_and_short_period_stutter_loops_detected(self) -> None:
        detector = LoopDetector()
        cases = [
            "Check v1 now. Check v2 now. Check v3 now.",
            "Attempt 1 check, Attempt 2 check, Attempt 3 check, Attempt 4 check, Attempt 5 check",
            "let me check let me check let me check let me check let me check",
            "prefix token wait now check wait now check wait now check wait now check",
        ]
        for text in cases:
            resp = ModelResponse(
                message=ChatMessage(role="assistant", content=f"<think>{text}</think>\nDone."),
                metrics=_dummy_metrics(decode_tokens=30),
            )
            res = detector.check_turn(resp, [])
            self.assertTrue(res.loop_detected, f"Expected loop_detected=True for: {text!r}")
            self.assertEqual(res.loop_type, "reasoning_repeat")

    def test_loop_stress_rejects_negated_fit_answer(self) -> None:
        class _NegatedFitBackend:
            name = "negated_fit_mock"

            def generate(self, messages, tools=None, **kwargs):  # type: ignore[no-untyped-def]
                del messages, tools, kwargs
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        content="Headroom is 1492 MB. No, it does NOT fit within budget.",
                    ),
                    metrics=_dummy_metrics(decode_tokens=20),
                )

        results = run_loop_stress_suite(_NegatedFitBackend(), LoopDetector(), seed=42)
        self.assertEqual(len(results), 1)
        self.assertFalse(results[0].passed)
        self.assertFalse(results[0].details["has_fit"])


class TestHardwareSamplers(unittest.TestCase):
    def test_mock_in_budget_rtx3060ti_scaling(self) -> None:
        sampler = MockHardwareSampler(preset="rtx3060ti_in_budget", seed=42)
        s0 = sampler.sample(0)
        s16k = sampler.sample(16384)
        s64k = sampler.sample(65536)

        self.assertLess(s0.vram_used_mb, s16k.vram_used_mb)
        self.assertLess(s16k.vram_used_mb, s64k.vram_used_mb)

        summary = sampler.summarize(target_vram_mb=7168.0, target_ram_mb=14336.0)
        self.assertTrue(summary.vram_within_budget)
        self.assertTrue(summary.ram_within_budget)
        self.assertEqual(summary.samples_count, 3)
        self.assertGreater(summary.peak_vram_mb, 6000.0)
        self.assertLessEqual(summary.peak_vram_mb, 7168.0)
        self.assertLessEqual(summary.peak_ram_mb, 14336.0)

    def test_mock_spillover_presets_fail_budget(self) -> None:
        vram_s = MockHardwareSampler(preset="rtx3060ti_vram_spillover", seed=42)
        vram_s.sample(65536)
        vram_sum = vram_s.summarize()
        self.assertFalse(vram_sum.vram_within_budget)
        self.assertGreater(vram_sum.peak_vram_mb, 7168.0)
        self.assertTrue(vram_sum.ram_within_budget)

        ram_s = MockHardwareSampler(preset="rtx3060ti_ram_spillover", seed=42)
        ram_s.sample(65536)
        ram_sum = ram_s.summarize()
        self.assertTrue(ram_sum.vram_within_budget)
        self.assertFalse(ram_sum.ram_within_budget)
        self.assertGreater(ram_sum.peak_ram_mb, 14336.0)

    def test_empty_sampler_fails_closed(self) -> None:
        sampler = MockHardwareSampler(preset="rtx3060ti_in_budget", seed=42)
        summary = sampler.summarize()
        self.assertEqual(summary.samples_count, 0)
        self.assertFalse(summary.vram_within_budget)
        self.assertFalse(summary.ram_within_budget)

    def test_system_hardware_sampler_graceful(self) -> None:
        sampler = SystemHardwareSampler()
        sample = sampler.sample(context_tokens=4096)
        self.assertGreaterEqual(sample.vram_used_mb, 0.0)
        self.assertGreaterEqual(sample.ram_total_mb, 0.0)
        summary = sampler.summarize()
        self.assertEqual(summary.samples_count, 1)


class _MockOpenAIHandler(http.server.BaseHTTPRequestHandler):
    """Local pure-stdlib HTTP handler serving OpenAI-compatible SSE & JSON completions."""

    mode = "sse_text"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        stream = bool(body.get("stream", False))

        if not stream:
            payload = {
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {
                            "role": "assistant",
                            "content": "Non-streaming hello from local server.",
                            "reasoning_content": "Quick check.",
                        },
                    }
                ],
                "usage": {"prompt_tokens": 64, "completion_tokens": 18},
                "timings": {"prompt_n": 64, "prompt_ms": 120.0, "predicted_n": 18, "predicted_ms": 600.0},
            }
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()

        time.sleep(0.015)  # Simulated prefill latency (TTFT)
        chunks: List[Dict[str, Any]]
        if self.__class__.mode == "sse_tool_malformed":
            chunks = [
                {
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "call_bad", "function": {"name": "list_services", "arguments": '{"env":'}}
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                },
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 12},
                },
            ]
        else:
            chunks = [
                {"choices": [{"index": 0, "delta": {"reasoning_content": "Analyzing prompt. "}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "Verified local SSE response "}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {"content": "with separated prefill and decode timings."}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 128, "completion_tokens": 24},
                },
            ]

        for ch in chunks:
            time.sleep(0.005)
            line = f"data: {json.dumps(ch)}\n\n".encode("utf-8")
            self.wfile.write(line)
            self.wfile.flush()
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()


class TestOpenAICompatibleBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockOpenAIHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_sse_streaming_separates_prefill_and_decode(self) -> None:
        _MockOpenAIHandler.mode = "sse_text"
        backend = OpenAICompatibleBackend(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="test-local-q4",
            stream=True,
            chunk_window_tokens=4,
        )
        resp = backend.generate([ChatMessage(role="user", content="Ping local server")])
        self.assertEqual(resp.finish_reason, "stop")
        self.assertIn("Verified local SSE response", resp.message.content)
        self.assertIn("Analyzing prompt", resp.message.reasoning)
        self.assertEqual(resp.metrics.prefill_tokens, 128)
        self.assertEqual(resp.metrics.decode_tokens, 24)
        self.assertGreater(resp.metrics.ttft_ms, 0.0)
        self.assertGreater(resp.metrics.prefill_tok_s, 0.0)
        self.assertGreater(resp.metrics.decode_tok_s, 0.0)
        self.assertTrue(len(resp.metrics.chunk_decode_tok_s) >= 1)

    def test_sse_malformed_tool_call_sets_parse_error(self) -> None:
        _MockOpenAIHandler.mode = "sse_tool_malformed"
        backend = OpenAICompatibleBackend(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="test-local-q4",
            stream=True,
        )
        resp = backend.generate([ChatMessage(role="user", content="List services")])
        self.assertEqual(len(resp.message.tool_calls), 1)
        tc = resp.message.tool_calls[0]
        self.assertEqual(tc.name, "list_services")
        self.assertIsNotNone(tc.parse_error)
        self.assertEqual(tc.raw_arguments, '{"env":')

    def test_non_streaming_uses_timings(self) -> None:
        backend = OpenAICompatibleBackend(
            base_url=f"http://127.0.0.1:{self.port}/v1",
            model="test-local-q4",
            stream=False,
        )
        resp = backend.generate([ChatMessage(role="user", content="Hello")])
        self.assertEqual(resp.finish_reason, "stop")
        self.assertAlmostEqual(resp.metrics.prefill_ms, 120.0, places=2)
        self.assertAlmostEqual(resp.metrics.decode_ms, 600.0, places=2)
        self.assertAlmostEqual(resp.metrics.decode_tok_s, 30.0, places=2)


class TestMockBackendsRunnerAndCLI(unittest.TestCase):
    def test_good_mock_ignores_task_hint_and_reads_perturbed_prompt(self) -> None:
        backend = GoodMockBackend(seed=99)
        archive = (
            "<HERMES_LOG_ARCHIVE>\n"
            "[HERMES-AUDIT-RECORD] record_id=AUD-99-ZZZZ | subsystem=kv-pager-custom | "
            "verification_code=HRM-9999-ABCD | token_quota=32768 | status=ACTIVE\n"
            "</HERMES_LOG_ARCHIVE>\n\n"
            "QUESTION:\n"
            "Locate the [HERMES-AUDIT-RECORD] with record_id=AUD-99-ZZZZ and status=ACTIVE."
        )
        resp = backend.generate(
            [ChatMessage(role="user", content=archive)],
            tools=None,
            task_hint=None,
        )
        self.assertIn("HRM-9999-ABCD", resp.message.content)
        self.assertIn("kv-pager-custom", resp.message.content)
        self.assertIn("32768", resp.message.content)
        self.assertGreaterEqual(resp.metrics.decode_tokens, 16)

    def test_runner_good_mock_passes_all_gates(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(GoodMockBackend(seed=42), profile, seed=42)
        self.assertTrue(report.overall_passed)
        self.assertTrue(all(g.passed for g in report.gates))
        self.assertGreater(report.summary_metrics["sustained_decode_tok_s_64k"], 15.0)
        self.assertTrue(report.hardware_summary.vram_within_budget)
        self.assertTrue(report.hardware_summary.ram_within_budget)
        # Ensure serializable to dict/JSON
        encoded = json.dumps(report.to_dict())
        self.assertIn("qwen3.6-baseline", encoded)

    def test_runner_bad_mock_fails_and_observation_profile_not_exempt(self) -> None:
        for pid in ("pack-of-pups", "puli"):
            profile = get_profile(pid)
            report = run_benchmark(BadMockBackend(mode="composite", seed=42), profile, seed=42)
            self.assertFalse(report.overall_passed, f"Expected FAIL for {pid}")
            failed_gates = {g.name for g in report.gates if not g.passed}
            self.assertIn("clean_tool_calls", failed_gates)
            self.assertIn("no_reasoning_loop", failed_gates)
            self.assertIn("sustained_decode_64k", failed_gates)
            self.assertIn("code_edit_tests", failed_gates)
            self.assertIn("long_context_recall", failed_gates)
            self.assertIn("hardware_budget", failed_gates)

    def test_bad_mock_targeted_modes_isolate_gates(self) -> None:
        profile = get_profile("neutrino-2")

        slow_report = run_benchmark(BadMockBackend(mode="slow_decode_64k", seed=42), profile, seed=42)
        self.assertFalse(slow_report.overall_passed)
        failed_slow = {g.name for g in slow_report.gates if not g.passed}
        self.assertEqual(failed_slow, {"sustained_decode_64k"})

        vram_report = run_benchmark(BadMockBackend(mode="vram_spillover", seed=42), profile, seed=42)
        self.assertFalse(vram_report.overall_passed)
        failed_vram = {g.name for g in vram_report.gates if not g.passed}
        self.assertEqual(failed_vram, {"hardware_budget"})

        deep_report = run_benchmark(BadMockBackend(mode="deep_needle_miss", seed=42), profile, seed=42)
        self.assertFalse(deep_report.overall_passed)
        failed_deep = {g.name for g in deep_report.gates if not g.passed}
        self.assertEqual(failed_deep, {"long_context_recall"})

    def test_cli_list_run_and_compare(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc_list = cli_main(["list-profiles"])
        self.assertEqual(rc_list, 0)
        self.assertIn("qwen3.6-baseline", buf.getvalue())
        self.assertIn("puli", buf.getvalue())

        with tempfile.TemporaryDirectory() as tmpdir:
            out_buf = io.StringIO()
            with redirect_stdout(out_buf):
                rc_good = cli_main(
                    [
                        "run",
                        "--backend",
                        "good_mock",
                        "--profile",
                        "qwen3.6-baseline",
                        "--output-dir",
                        tmpdir,
                        "--seed",
                        "42",
                    ]
                )
            self.assertEqual(rc_good, 0)

            with redirect_stdout(io.StringIO()):
                rc_bad = cli_main(
                    [
                        "run",
                        "--backend",
                        "bad_mock",
                        "--profile",
                        "puli",
                        "--output-dir",
                        tmpdir,
                        "--seed",
                        "42",
                    ]
                )
            self.assertEqual(rc_bad, 1)

            json_files = sorted(str(p) for p in Path(tmpdir).glob("run_*.json"))
            self.assertEqual(len(json_files), 2)

            cmp_dir = str(Path(tmpdir) / "cmp")
            with redirect_stdout(io.StringIO()):
                rc_cmp = cli_main(["compare", *json_files, "--output-dir", cmp_dir])
            self.assertEqual(rc_cmp, 0)
            self.assertTrue((Path(cmp_dir) / "comparison.json").exists())
            self.assertTrue((Path(cmp_dir) / "comparison.md").exists())


if __name__ == "__main__":
    unittest.main()
