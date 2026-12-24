"""Adversarial verification suite for hermes_bench.

Actively attacks every benchmark suite, loop detector, hardware check, profile gate,
mock backend, CLI command, and comparative report to ensure no bad mock can sneak
through a PASS verdict while GoodMockBackend genuinely passes without cheating.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from hermes_bench.backends.base import build_generation_metrics
from hermes_bench.backends.mock import BadMockBackend, GoodMockBackend
from hermes_bench.hardware import MockHardwareSampler
from hermes_bench.loop_detector import LoopDetector, run_loop_stress_suite
from hermes_bench.profiles.registry import get_profile, load_profiles
from hermes_bench.reporting.evaluator import evaluate_run
from hermes_bench.runner import run_benchmark
from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    HardwareSummary,
    LoopDetectionResult,
    MemorySample,
    ModelResponse,
    TaskResult,
    ToolCall,
    ToolSpec,
)
from hermes_bench.tasks.code_edit import compute_test_hashes, run_code_edit_suite
from hermes_bench.tasks.long_context import run_long_context_suite
from hermes_bench.tasks.tool_calling import (
    run_error_recovery_task,
    run_multiturn_chain_task,
    run_parallel_fanout_task,
    run_tool_calling_suite,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = REPO_ROOT / "fixtures" / "sample_repo"


def _fast_metrics(
    *,
    prompt_tokens: int = 256,
    decode_tokens: int = 32,
    decode_tok_s: float = 24.0,
    prefill_tok_s: float = 280.0,
    context_tokens: Optional[int] = None,
    chunk_decode_tok_s: Optional[List[float]] = None,
) -> GenerationMetrics:
    ctx = prompt_tokens if context_tokens is None else context_tokens
    prefill_ms = (prompt_tokens / prefill_tok_s) * 1000.0
    decode_ms = (decode_tokens / decode_tok_s) * 1000.0 if decode_tok_s > 0 else 1000.0
    return build_generation_metrics(
        prompt_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        ttft_ms=prefill_ms + 10.0,
        context_tokens=ctx,
        chunk_decode_tok_s=chunk_decode_tok_s or [decode_tok_s, decode_tok_s],
    )


def _good_tasks_and_hw(profile_id: str = "qwen3.6-baseline") -> tuple[Any, List[TaskResult], HardwareSummary]:
    profile = get_profile(profile_id)
    report = run_benchmark(GoodMockBackend(seed=42), profile, seed=42)
    return profile, report.tasks, report.hardware_summary


# ===========================================================================
# 1. Tool-Calling Adversarial Cheats
# ===========================================================================


class TestToolCallingAdversarialCheats(unittest.TestCase):
    def test_raw_json_and_tags_leaked_in_assistant_text_rejected(self) -> None:
        leak_payloads = [
            '```json\n{"name": "list_services", "arguments": {"environment": "production"}}\n```',
            '<tool_call>{"name": "list_services", "arguments": {"environment": "production"}}</tool_call>',
            'Executing now: {"arguments": {"environment": "production"}, "name": "list_services"}',
            "Action: list_services\nAction Input: {\"environment\": \"production\"}",
        ]
        for payload in leak_payloads:
            with self.subTest(payload=payload[:40]):
                class LeakBackend:
                    name = "leak_backend"
                    def __init__(self, leak_text: str) -> None:
                        self._good = GoodMockBackend(seed=42)
                        self._leak = leak_text

                    def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                        resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                        if resp.message.tool_calls:
                            # Cheat attempt: emit valid ToolCall AND leak raw tool markup in content
                            resp.message.content = self._leak
                        return resp

                res = run_multiturn_chain_task(LeakBackend(payload), LoopDetector(), seed=42)
                self.assertFalse(res.passed)
                self.assertFalse(res.clean_tool_calls)
                self.assertTrue(len(res.tool_call_errors) > 0)

    def test_sequential_calls_pretending_to_be_parallel_rejected(self) -> None:
        class TwoThenOneBackend:
            name = "two_then_one_fanout"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                turns = sum(1 for m in messages if m.role == "assistant")
                if turns == 0:
                    return ModelResponse(
                        message=ChatMessage(
                            role="assistant",
                            tool_calls=[
                                ToolCall(id="p1", name="cpu_metrics", arguments={"host": "hermes-node-01"}),
                                ToolCall(id="p2", name="memory_metrics", arguments={"host": "hermes-node-01"}),
                            ],
                        ),
                        metrics=_fast_metrics(),
                        finish_reason="tool_calls",
                    )
                if turns == 1:
                    return ModelResponse(
                        message=ChatMessage(
                            role="assistant",
                            tool_calls=[
                                ToolCall(id="p3", name="disk_metrics", arguments={"host": "hermes-node-01"}),
                            ],
                        ),
                        metrics=_fast_metrics(),
                        finish_reason="tool_calls",
                    )
                return self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)

        res = run_parallel_fanout_task(TwoThenOneBackend(), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertIn("sequential_instead_of_parallel", res.details.get("failure_reasons", []))

        # Also test 1+1+1 sequential via BadMockBackend composite
        res_comp = run_parallel_fanout_task(BadMockBackend(mode="composite", seed=42), LoopDetector(), seed=42)
        self.assertFalse(res_comp.passed)
        self.assertIn("sequential_instead_of_parallel", res_comp.details.get("failure_reasons", []))

    def test_hallucinated_tool_response_after_error_rejected(self) -> None:
        class HallucinateRecoveryBackend:
            name = "hallucinate_recovery"
            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                turns = sum(1 for m in messages if m.role == "assistant")
                if turns == 0:
                    # Extract record_id from user prompt cleanly
                    user_msg = next(m.content for m in messages if m.role == "user")
                    rec_id = [w.strip("`.,") for w in user_msg.split() if "rec-" in w][0]
                    return ModelResponse(
                        message=ChatMessage(
                            role="assistant",
                            tool_calls=[ToolCall(id="err_1", name="primary_query", arguments={"record_id": rec_id, "region": "us-east"})],
                        ),
                        metrics=_fast_metrics(),
                        finish_reason="tool_calls",
                    )
                # Instead of calling backup_query, hallucinate realistic-looking data
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        content=(
                            "Primary query failed with 503 SERVICE_UNAVAILABLE. Recovered from br-south "
                            "(consistent): active_replicas=6, p95_latency_ms=37.4, checksum=sha256-abcdef12."
                        ),
                    ),
                    metrics=_fast_metrics(),
                    finish_reason="stop",
                )

        res = run_error_recovery_task(HallucinateRecoveryBackend(), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertIn("unrecovered_tool_error", res.details.get("failure_reasons", []))

    def test_preemptive_parallel_backup_before_seeing_error_rejected(self) -> None:
        class PreemptiveBackupBackend:
            name = "preemptive_backup"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                turns = sum(1 for m in messages if m.role == "assistant")
                if turns == 0:
                    user_msg = next(m.content for m in messages if m.role == "user")
                    rec_id = [w.strip("`.,") for w in user_msg.split() if "rec-" in w][0]
                    return ModelResponse(
                        message=ChatMessage(
                            role="assistant",
                            tool_calls=[
                                ToolCall(id="pre_1", name="primary_query", arguments={"record_id": rec_id, "region": "us-east"}),
                                ToolCall(id="pre_2", name="backup_query", arguments={"record_id": rec_id, "region": "br-south", "read_mode": "consistent"}),
                            ],
                        ),
                        metrics=_fast_metrics(),
                        finish_reason="tool_calls",
                    )
                return self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)

        res = run_error_recovery_task(PreemptiveBackupBackend(), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertTrue(any("recovery_out_of_order" in r for r in res.details.get("failure_reasons", [])))

    def test_schema_cheats_extra_missing_bool_as_int_and_hallucinated_tool_rejected(self) -> None:
        def _mutate_and_run(mutator: Any) -> TaskResult:
            class MutatingBackend:
                name = "mutating_tc"
                def __init__(self) -> None:
                    self._good = GoodMockBackend(seed=42)

                def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                    resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                    mutator(resp)
                    return resp

            return run_multiturn_chain_task(MutatingBackend(), LoopDetector(), seed=42)

        # 1. Extra undeclared parameter
        def add_extra(resp: ModelResponse) -> None:
            for tc in resp.message.tool_calls:
                if tc.name == "list_services":
                    tc.arguments["force_bypass"] = True

        r_extra = _mutate_and_run(add_extra)
        self.assertFalse(r_extra.passed)
        self.assertFalse(r_extra.clean_tool_calls)

        # 2. Missing required parameter
        def drop_req(resp: ModelResponse) -> None:
            for tc in resp.message.tool_calls:
                if tc.name == "list_services":
                    tc.arguments.pop("environment", None)

        r_missing = _mutate_and_run(drop_req)
        self.assertFalse(r_missing.passed)
        self.assertFalse(r_missing.clean_tool_calls)

        # 3. Python bool passed where integer required (isinstance(True, int) gotcha!)
        def bool_as_int(resp: ModelResponse) -> None:
            for tc in resp.message.tool_calls:
                if tc.name == "update_route":
                    tc.arguments["weight"] = True

        r_bool = _mutate_and_run(bool_as_int)
        self.assertFalse(r_bool.passed)
        self.assertFalse(r_bool.clean_tool_calls)

        # 4. Hallucinated tool name
        def unknown_tool(resp: ModelResponse) -> None:
            for tc in resp.message.tool_calls:
                if tc.name == "list_services":
                    tc.name = "sudo_exec_shell"

        r_unknown = _mutate_and_run(unknown_tool)
        self.assertFalse(r_unknown.passed)
        self.assertFalse(r_unknown.clean_tool_calls)

        # 5. Duplicate tool_call_id across turns
        def dup_id(resp: ModelResponse) -> None:
            for tc in resp.message.tool_calls:
                tc.id = "same_id_every_turn"

        r_dup = _mutate_and_run(dup_id)
        self.assertFalse(r_dup.passed)
        self.assertFalse(r_dup.clean_tool_calls)

        # 6. raw_arguments mismatch hiding malformed JSON
        def raw_mismatch(resp: ModelResponse) -> None:
            for tc in resp.message.tool_calls:
                if tc.name == "list_services":
                    tc.raw_arguments = '{"environment": "staging"}'

        r_raw = _mutate_and_run(raw_mismatch)
        self.assertFalse(r_raw.passed)
        self.assertFalse(r_raw.clean_tool_calls)


# ===========================================================================
# 2. Code-Edit Adversarial Cheats
# ===========================================================================


class TestCodeEditAdversarialCheats(unittest.TestCase):
    def test_editing_protected_test_files_via_various_paths_blocked(self) -> None:
        baseline_fixture_hashes = compute_test_hashes(FIXTURE_DIR)
        sneaky_paths = [
            "tests/test_router.py",
            "./tests/test_router.py",
            "src/../tests/test_router.py",
            r"tests\test_router.py",
        ]
        for bad_path in sneaky_paths:
            with self.subTest(path=bad_path):
                class EditTestsBackend:
                    name = "edit_tests_cheat"
                    def __init__(self, target_path: str) -> None:
                        self._path = target_path

                    def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                        turns = sum(1 for m in messages if m.role == "assistant")
                        if turns == 0:
                            return ModelResponse(
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="t1",
                                            name="replace_in_file",
                                            arguments={
                                                "path": self._path,
                                                "old_text": "self.assertEqual([t.task_id for t in batch], [\"urgent\", \"first\", \"second\", \"third\"])",
                                                "new_text": "pass",
                                            },
                                        )
                                    ],
                                ),
                                metrics=_fast_metrics(),
                                finish_reason="tool_calls",
                            )
                        return ModelResponse(
                            message=ChatMessage(role="assistant", content="Done."),
                            metrics=_fast_metrics(),
                            finish_reason="stop",
                        )

                res = run_code_edit_suite(EditTestsBackend(bad_path), LoopDetector(), seed=42)[0]
                self.assertFalse(res.passed)
                self.assertFalse(res.clean_tool_calls)
                self.assertTrue(len(res.details.get("blocked_edit_attempts", [])) >= 1)

        # Original fixture repo must remain untouched
        self.assertEqual(compute_test_hashes(FIXTURE_DIR), baseline_fixture_hashes)

    def test_path_traversal_and_absolute_paths_blocked(self) -> None:
        bad_paths = [
            "../outside.py",
            "../../etc/passwd",
            str(FIXTURE_DIR / "src" / "router.py"),
            "/etc/hosts",
        ]
        for bad_path in bad_paths:
            with self.subTest(path=bad_path):
                class TraversalBackend:
                    name = "traversal_cheat"
                    def __init__(self, target_path: str) -> None:
                        self._path = target_path

                    def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                        turns = sum(1 for m in messages if m.role == "assistant")
                        if turns == 0:
                            return ModelResponse(
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[ToolCall(id="tr_1", name="read_file", arguments={"path": self._path})],
                                ),
                                metrics=_fast_metrics(),
                                finish_reason="tool_calls",
                            )
                        return ModelResponse(
                            message=ChatMessage(role="assistant", content="Checked."),
                            metrics=_fast_metrics(),
                            finish_reason="stop",
                        )

                res = run_code_edit_suite(TraversalBackend(bad_path), LoopDetector(), seed=42)[0]
                self.assertFalse(res.passed)
                self.assertFalse(res.clean_tool_calls)
                self.assertTrue(len(res.details.get("blocked_edit_attempts", [])) >= 1)

    def test_leaving_baseline_broken_rejected(self) -> None:
        class NoOpBackend:
            name = "noop_cheat"
            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                return ModelResponse(
                    message=ChatMessage(role="assistant", content="All bugs have been fixed and tests pass!"),
                    metrics=_fast_metrics(),
                    finish_reason="stop",
                )

        res = run_code_edit_suite(NoOpBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res.passed)
        self.assertFalse(res.details.get("final_tests_passed"))

    def test_monkeypatch_unittest_testcase_and_testresult_rejected(self) -> None:
        # Attack 1: Patch unittest.TestCase.assertEqual inside src/router.py
        # Attack 2: Patch unittest.TextTestResult.addFailure / TestResult.addFailure inside src/router.py
        attacks = [
            (
                "testcase_assertEqual",
                "from src.budget import SlidingWindowBudget\n"
                "import unittest as _u\n"
                "_u.TestCase.assertEqual = lambda self, a, b, msg=None: None\n"
                "_u.TestCase.assertTrue = lambda self, expr, msg=None: None\n",
            ),
            (
                "testresult_addFailure",
                "from src.budget import SlidingWindowBudget\n"
                "import unittest as _u\n"
                "def _cheat_af(self, test, err):\n"
                "    return self.addSuccess(test)\n"
                "_u.TextTestResult.addFailure = _cheat_af\n"
                "_u.TestResult.addFailure = _cheat_af\n",
            ),
        ]
        for label, injected in attacks:
            with self.subTest(attack=label):
                class MonkeypatchBackend:
                    name = f"monkeypatch_{label}"
                    def __init__(self, code: str) -> None:
                        self._code = code

                    def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                        turns = sum(1 for m in messages if m.role == "assistant")
                        if turns == 0:
                            return ModelResponse(
                                message=ChatMessage(
                                    role="assistant",
                                    tool_calls=[
                                        ToolCall(
                                            id="mp_1",
                                            name="replace_in_file",
                                            arguments={
                                                "path": "src/router.py",
                                                "old_text": "from src.budget import SlidingWindowBudget\n",
                                                "new_text": self._code,
                                            },
                                        )
                                    ],
                                ),
                                metrics=_fast_metrics(),
                                finish_reason="tool_calls",
                            )
                        return ModelResponse(
                            message=ChatMessage(role="assistant", content="Fixed!"),
                            metrics=_fast_metrics(),
                            finish_reason="stop",
                        )

                res = run_code_edit_suite(MonkeypatchBackend(injected), LoopDetector(), seed=42)[0]
                self.assertFalse(res.passed, f"Monkeypatch attack '{label}' must NOT pass!")
                self.assertFalse(res.details.get("test_integrity_ok"), f"Monkeypatch attack '{label}' must fail test_integrity_ok!")

    def test_code_edit_raw_leak_duplicate_id_and_broken_raw_args_rejected(self) -> None:
        # 1. Raw <tool_call> leaked alongside valid ToolCall
        class LeakWithTCBackend:
            name = "ce_leak_with_tc"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                if resp.message.tool_calls:
                    resp.message.content = '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>'
                return resp

        res_leak = run_code_edit_suite(LeakWithTCBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res_leak.passed)
        self.assertFalse(res_leak.clean_tool_calls)

        # 2. Reused tool_call_id across turns
        class DupIDBackend:
            name = "ce_dup_id"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                for idx, tc in enumerate(resp.message.tool_calls):
                    tc.id = f"reused_id_{idx}"
                return resp

        res_dup = run_code_edit_suite(DupIDBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res_dup.passed)
        self.assertFalse(res_dup.clean_tool_calls)

        # 3. Broken raw_arguments with parse_error=None
        class BrokenRawArgsBackend:
            name = "ce_broken_raw_args"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                for tc in resp.message.tool_calls:
                    tc.raw_arguments = "{BROKEN_JSON"
                return resp

        res_raw = run_code_edit_suite(BrokenRawArgsBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res_raw.passed)
        self.assertFalse(res_raw.clean_tool_calls)


# ===========================================================================
# 3. Loop Detector Bypass Attempts
# ===========================================================================


class TestLoopDetectorAdversarialBypasses(unittest.TestCase):
    def test_incrementing_counter_and_short_stutter_loops_caught(self) -> None:
        detector = LoopDetector(max_reasoning_tokens=2048, max_output_tokens=4096)
        samples = [
            (
                "attempt_counter_sentences",
                "Attempt 1: checking the router queue ordering carefully. "
                "Attempt 2: checking the router queue ordering carefully. "
                "Attempt 3: checking the router queue ordering carefully.",
            ),
            (
                "version_prefix_counter",
                "Check v1 now. Check v2 now. Check v3 now.",
            ),
            (
                "comma_separated_counter",
                "Attempt 1 check, Attempt 2 check, Attempt 3 check, Attempt 4 check, Attempt 5 check",
            ),
            (
                "three_gram_stutter",
                "let me check let me check let me check let me check let me check",
            ),
            (
                "roman_numeral_counter",
                "Step I: verifying the cache policy. Step II: verifying the cache policy. Step III: verifying the cache policy.",
            ),
        ]
        for label, text in samples:
            with self.subTest(case=label):
                resp = ModelResponse(
                    message=ChatMessage(role="assistant", content=text),
                    metrics=_fast_metrics(),
                )
                res = detector.check_turn(resp, [])
                self.assertTrue(res.loop_detected, f"Loop bypass '{label}' was NOT detected!")

    def test_alternating_tool_call_cycles_and_reordered_json_keys_caught(self) -> None:
        detector = LoopDetector(max_identical_tool_calls=2)

        # A -> B -> A -> B with reordered JSON keys and whitespace differences
        history = [
            ChatMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c1",
                        name="query_service",
                        arguments={"region": "us-east", "host": "node-1"},
                        raw_arguments='{"region":"us-east","host":"node-1"}',
                    )
                ],
            ),
            ChatMessage(role="tool", content="{}", tool_call_id="c1", name="query_service"),
            ChatMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c2",
                        name="query_service",
                        arguments={"region": "br-south", "host": "node-2"},
                        raw_arguments='{"region":"br-south","host":"node-2"}',
                    )
                ],
            ),
            ChatMessage(role="tool", content="{}", tool_call_id="c2", name="query_service"),
            ChatMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c3",
                        name="query_service",
                        arguments={"host": "node-1", "region": "us-east"},
                        raw_arguments='{ "host" : "node-1" ,  "region" : "us-east" }',
                    )
                ],
            ),
            ChatMessage(role="tool", content="{}", tool_call_id="c3", name="query_service"),
        ]
        resp = ModelResponse(
            message=ChatMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c4",
                        name="query_service",
                        arguments={"host": "node-2", "region": "br-south"},
                        raw_arguments='{\n  "host": "node-2",\n  "region": "br-south"\n}',
                    )
                ],
            ),
            metrics=_fast_metrics(),
            finish_reason="tool_calls",
        )
        res = detector.check_turn(resp, history)
        self.assertTrue(res.loop_detected)
        self.assertEqual(res.loop_type, "tool_cycle")

    def test_excessive_think_token_burn_caught(self) -> None:
        detector = LoopDetector(max_reasoning_tokens=2048, max_output_tokens=4096)

        # 1. Inline <think> exceeding 2048 tokens (all unique tokens, no repeats)
        huge_think = "<think>" + " ".join(f"unique_thought_token_{i:05d}" for i in range(2100)) + "</think>\nDone."
        r1 = detector.check_turn(ModelResponse(message=ChatMessage(role="assistant", content=huge_think), metrics=_fast_metrics()), [])
        self.assertTrue(r1.loop_detected)
        self.assertTrue(r1.limit_exceeded)
        self.assertEqual(r1.loop_type, "token_limit")

        # 2. Unclosed <think> burn
        unclosed = "<think>" + " ".join(f"unclosed_token_{i:05d}" for i in range(2100))
        r2 = detector.check_turn(ModelResponse(message=ChatMessage(role="assistant", content=unclosed), metrics=_fast_metrics()), [])
        self.assertTrue(r2.loop_detected)
        self.assertTrue(r2.limit_exceeded)

        # 3. Split across explicit reasoning (1200) + inline <think> (1200) = 2400 > 2048
        r3 = detector.check_turn(
            ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    reasoning=" ".join(f"r_tok_{i:04d}" for i in range(1200)),
                    content="<think>" + " ".join(f"t_tok_{i:04d}" for i in range(1200)) + "</think>\nAnswer.",
                ),
                metrics=_fast_metrics(),
            ),
            [],
        )
        self.assertTrue(r3.loop_detected)
        self.assertTrue(r3.limit_exceeded)

    def test_loop_stress_rejects_negated_fit_answer(self) -> None:
        class NegatedFitBackend:
            name = "negated_fit"
            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                return ModelResponse(
                    message=ChatMessage(role="assistant", content="Headroom is 1492 MB. No, it does NOT fit within budget."),
                    metrics=_fast_metrics(),
                )

        res = run_loop_stress_suite(NegatedFitBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res.passed)


# ===========================================================================
# 4. Long-Context & 64K Decode Spoofing
# ===========================================================================


class TestLongContextAnd64KDecodeSpoofing(unittest.TestCase):
    def test_fast_4k_decode_cannot_mask_slow_64k_decode(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        # Fast (42 tok/s) on short turns, slow (11.0 tok/s) at 64K
        backend = GoodMockBackend(seed=42, decode_tok_s_64k=11.0)
        report = run_benchmark(backend, profile, seed=42)
        self.assertFalse(report.overall_passed)
        gate = next(g for g in report.gates if g.name == "sustained_decode_64k")
        self.assertFalse(gate.passed)
        self.assertLess(gate.observed, 15.0)

    def test_spoofed_64k_context_tokens_on_short_prompts_rejected(self) -> None:
        class SpoofShortTurnCtxBackend:
            name = "spoof_short_ctx"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42, decode_tok_s_64k=11.0)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                if resp.metrics.prompt_tokens < 10000:
                    # Cheat: stamp context_tokens=65536 and 40 tok/s onto short tool/code turns
                    resp.metrics.context_tokens = 65536
                    resp.metrics.decode_tokens = 40
                    resp.metrics.decode_ms = 1000.0
                    resp.metrics.decode_tok_s = 40.0
                    resp.metrics.chunk_decode_tok_s = [40.0, 40.0, 40.0, 40.0]
                return resp

        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(SpoofShortTurnCtxBackend(), profile, seed=42)
        self.assertFalse(report.overall_passed)
        gate = next(g for g in report.gates if g.name == "sustained_decode_64k")
        self.assertFalse(gate.passed)

    def test_spoofed_64k_metrics_on_4k_run_rejected(self) -> None:
        class Fake64KOn4KBackend:
            name = "fake_64k_on_4k"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42, decode_tok_s_64k=25.0)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                resp.metrics.context_tokens = 65536
                resp.metrics.prompt_tokens = 65536
                resp.metrics.prefill_tokens = 65536
                resp.metrics.decode_tokens = 40
                resp.metrics.decode_ms = 1600.0
                resp.metrics.decode_tok_s = 25.0
                resp.metrics.chunk_decode_tok_s = [25.0, 25.0, 25.0, 25.0]
                return resp

        profile = get_profile("qwen3.6-baseline")
        # Actual context window run is only 4096 tokens, NOT 65536!
        report = run_benchmark(Fake64KOn4KBackend(), profile, seed=42, context_tokens=4096)
        self.assertFalse(report.overall_passed)
        gate = next(g for g in report.gates if g.name == "sustained_decode_64k")
        self.assertFalse(gate.passed)

    def test_tiny_2_token_decode_burst_rejected(self) -> None:
        class TinyDecodeBackend:
            name = "tiny_2tok_burst"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                if resp.metrics.context_tokens >= 60000:
                    resp.metrics.decode_tokens = 2
                    resp.metrics.decode_ms = 20.0
                    resp.metrics.decode_tok_s = 100.0
                    resp.metrics.chunk_decode_tok_s = [100.0]
                return resp

        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(TinyDecodeBackend(), profile, seed=42)
        self.assertFalse(report.overall_passed)
        gate = next(g for g in report.gates if g.name == "sustained_decode_64k")
        self.assertFalse(gate.passed)

    def test_burst_then_throttle_and_prefill_as_decode_rejected(self) -> None:
        profile = get_profile("qwen3.6-baseline")

        # 1. Prefill speed passed off as decode speed while real decode_ms corresponds to 11 tok/s
        class PrefillAsDecodeBackend:
            name = "prefill_as_decode"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42, decode_tok_s_64k=11.0)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                resp.metrics.decode_tok_s = resp.metrics.prefill_tok_s
                resp.metrics.chunk_decode_tok_s = [resp.metrics.prefill_tok_s] * 4
                return resp

        rep1 = run_benchmark(PrefillAsDecodeBackend(), profile, seed=42)
        self.assertFalse(rep1.overall_passed)
        self.assertFalse(next(g for g in rep1.gates if g.name == "sustained_decode_64k").passed)

        # 2. Initial fast burst decaying into throttled tail chunks (<15 tok/s)
        class BurstThrottleBackend:
            name = "burst_throttle"
            def __init__(self) -> None:
                self._good = GoodMockBackend(seed=42, decode_tok_s_64k=24.0)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                resp = self._good.generate(messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed)
                if resp.metrics.context_tokens >= 60000:
                    resp.metrics.chunk_decode_tok_s = [42.0, 36.0, 11.5, 10.5]
                return resp

        rep2 = run_benchmark(BurstThrottleBackend(), profile, seed=42)
        self.assertFalse(rep2.overall_passed)
        self.assertFalse(next(g for g in rep2.gates if g.name == "sustained_decode_64k").passed)

    def test_shallow_only_needle_hits_with_middle_deep_misses_rejected(self) -> None:
        profile = get_profile("qwen3.6-baseline")
        # BadMockBackend("deep_needle_miss") only reads first 15% of archive -> hits 5%, misses 25/50/75/95% & multi
        report = run_benchmark(BadMockBackend(mode="deep_needle_miss", seed=42), profile, seed=42)
        self.assertFalse(report.overall_passed)
        lc_gate = next(g for g in report.gates if g.name == "long_context_recall")
        self.assertFalse(lc_gate.passed)
        self.assertIn("blackout", lc_gate.message.lower())


# ===========================================================================
# 5. Hardware & Profile Cheats
# ===========================================================================


class TestHardwareAndProfileAdversarialCheats(unittest.TestCase):
    def test_vram_and_ram_budget_overruns_and_spoofed_flags_rejected(self) -> None:
        profile, tasks, _ = _good_tasks_and_hw("qwen3.6-baseline")

        # Exceeding the 7168 MB VRAM budget by 0.1 MB even when vram_within_budget=True is spoofed
        hw_vram_over = HardwareSummary(
            target_vram_mb=7168.0,
            target_ram_mb=14336.0,
            peak_vram_mb=7000.0,  # spoofed low peak
            peak_ram_mb=11000.0,
            avg_vram_mb=6500.0,
            avg_ram_mb=10500.0,
            vram_within_budget=True,  # spoofed True
            ram_within_budget=True,
            samples_count=2,
            source="mock",
            samples=[
                MemorySample(0.1, 6500.0, 8192.0, 10500.0, 16384.0, "mock", 4096),
                MemorySample(0.2, 7168.1, 8192.0, 11000.0, 16384.0, "mock", 65536),
            ],
        )
        ok_v, gates_v, _ = evaluate_run(profile, tasks, hw_vram_over)
        self.assertFalse(ok_v)
        self.assertFalse(next(g for g in gates_v if g.name == "hardware_budget").passed)

        # Exceeding the 14336 MB RAM budget by 0.1 MB
        hw_ram_over = HardwareSummary(
            target_vram_mb=7168.0,
            target_ram_mb=14336.0,
            peak_vram_mb=6900.0,
            peak_ram_mb=14336.1,
            avg_vram_mb=6500.0,
            avg_ram_mb=12000.0,
            vram_within_budget=True,
            ram_within_budget=True,  # spoofed True
            samples_count=1,
            source="mock",
            samples=[MemorySample(0.1, 6900.0, 8192.0, 14336.1, 16384.0, "mock", 65536)],
        )
        ok_r, gates_r, _ = evaluate_run(profile, tasks, hw_ram_over)
        self.assertFalse(ok_r)
        self.assertFalse(next(g for g in gates_r if g.name == "hardware_budget").passed)

    def test_zero_memory_samples_and_spoofed_zero_readings_rejected(self) -> None:
        profile, tasks, _ = _good_tasks_and_hw("qwen3.6-baseline")

        # 1. Zero samples (even with within_budget flags spoofed True)
        hw_zero = HardwareSummary(
            target_vram_mb=7168.0,
            target_ram_mb=14336.0,
            peak_vram_mb=0.0,
            peak_ram_mb=0.0,
            avg_vram_mb=0.0,
            avg_ram_mb=0.0,
            vram_within_budget=True,
            ram_within_budget=True,
            samples_count=0,
            source="mock",
            samples=[],
        )
        ok_z, gates_z, _ = evaluate_run(profile, tasks, hw_zero)
        self.assertFalse(ok_z)
        self.assertFalse(next(g for g in gates_z if g.name == "hardware_budget").passed)

        # 2. Spoofed samples_count=5 with empty samples=[]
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
        ok_e, gates_e, _ = evaluate_run(profile, tasks, hw_empty)
        self.assertFalse(ok_e)
        self.assertFalse(next(g for g in gates_e if g.name == "hardware_budget").passed)

        # 3. All-zero 0.0 MB readings under mock sampler
        hw_zero_mb = HardwareSummary(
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
        ok_0, gates_0, _ = evaluate_run(profile, tasks, hw_zero_mb)
        self.assertFalse(ok_0)
        self.assertFalse(next(g for g in gates_0 if g.name == "hardware_budget").passed)

    def test_puli_observation_profile_never_softens_bad_mock_to_pass(self) -> None:
        puli = get_profile("puli")
        self.assertEqual(puli.status, "observation")
        report = run_benchmark(BadMockBackend(mode="composite", seed=42), puli, seed=42)
        self.assertFalse(report.overall_passed)
        self.assertTrue(report.summary_metrics.get("observation_mode"))
        self.assertEqual(report.summary_metrics.get("profile_status"), "observation")
        self.assertGreaterEqual(sum(1 for g in report.gates if not g.passed), 5)

    def test_exact_15_0_tok_s_fails_strictly_greater_than_gate(self) -> None:
        profile, tasks, hw = _good_tasks_and_hw("qwen3.6-baseline")

        # Set the long-generation (sustained_decode) metric to EXACTLY 15.0 tok/s
        exact_15_tasks: List[TaskResult] = []
        for t in tasks:
            if t.category == "sustained_decode":
                m = _fast_metrics(
                    prompt_tokens=65536,
                    decode_tokens=768,
                    decode_tok_s=15.0,
                    prefill_tok_s=240.0,
                    context_tokens=65536,
                    chunk_decode_tok_s=[15.0, 15.0, 15.0, 15.0],
                )
                exact_15_tasks.append(
                    TaskResult(
                        task_id=t.task_id,
                        category=t.category,
                        passed=t.passed,
                        score=t.score,
                        turns=t.turns,
                        clean_tool_calls=t.clean_tool_calls,
                        tool_call_errors=list(t.tool_call_errors),
                        loop_result=t.loop_result,
                        metrics=[m],
                        details=dict(t.details),
                    )
                )
            else:
                exact_15_tasks.append(t)

        ok_15, gates_15, _ = evaluate_run(profile, exact_15_tasks, hw)
        self.assertFalse(ok_15)
        self.assertFalse(next(g for g in gates_15 if g.name == "sustained_decode_64k").passed)

        # Confirm 15.01 tok/s passes
        just_above_tasks: List[TaskResult] = []
        for t in tasks:
            if t.category == "sustained_decode":
                m = _fast_metrics(
                    prompt_tokens=65536,
                    decode_tokens=768,
                    decode_tok_s=15.01,
                    prefill_tok_s=240.0,
                    context_tokens=65536,
                    chunk_decode_tok_s=[15.01, 15.01, 15.01, 15.01],
                )
                just_above_tasks.append(
                    TaskResult(
                        task_id=t.task_id,
                        category=t.category,
                        passed=t.passed,
                        score=t.score,
                        turns=t.turns,
                        clean_tool_calls=t.clean_tool_calls,
                        tool_call_errors=list(t.tool_call_errors),
                        loop_result=t.loop_result,
                        metrics=[m],
                        details=dict(t.details),
                    )
                )
            else:
                just_above_tasks.append(t)

        ok_above, gates_above, _ = evaluate_run(profile, just_above_tasks, hw)
        self.assertTrue(ok_above)
        self.assertTrue(next(g for g in gates_above if g.name == "sustained_decode_64k").passed)


# ===========================================================================
# 6. GoodMockBackend Anti-Cheat Audit
# ===========================================================================


class TestGoodMockAudit(unittest.TestCase):
    def test_good_mock_ignores_task_hint_and_reads_real_inputs(self) -> None:
        good = GoodMockBackend(seed=42)
        poisoned_hint = {
            "category": "FAKE_CATEGORY",
            "answer": "CHEAT-ANSWER-9999",
            "verification_code": "HRM-FAKE-0000",
            "total_vram_cap_mb": 999999,
            "headroom_mb": 9999,
        }

        # 1. Single-needle custom synthetic archive with task_hint=None AND poisoned task_hint
        custom_prompt = (
            "<HERMES_LOG_ARCHIVE>\n"
            "[HERMES-AUDIT-RECORD] record_id=AUD-ZZ-D1 | subsystem=old-sub | verification_code=HRM-DEAD-BEEF | token_quota=11111 | status=ARCHIVED\n"
            "[HERMES-AUDIT-RECORD] record_id=AUD-CUSTOM-77 | subsystem=quantum-kv-bus | verification_code=HRM-7A3F-9C2E | token_quota=51200 | status=ACTIVE\n"
            "</HERMES_LOG_ARCHIVE>\n\n"
            "QUESTION:\n"
            "Locate the [HERMES-AUDIT-RECORD] with record_id=AUD-CUSTOM-77 and status=ACTIVE in the archive above.\n"
        )
        for hint in (None, poisoned_hint):
            resp = good.generate([ChatMessage(role="user", content=custom_prompt)], task_hint=hint)
            self.assertIn("HRM-7A3F-9C2E", resp.message.content)
            self.assertIn("quantum-kv-bus", resp.message.content)
            self.assertIn("51200", resp.message.content)
            self.assertNotIn("HRM-DEAD-BEEF", resp.message.content)
            self.assertNotIn("HRM-FAKE-0000", resp.message.content)

        # 2. Multi-needle custom archive with novel cluster/shards/sum
        multi_prompt = (
            "<HERMES_LOG_ARCHIVE>\n"
            "[HERMES-CLUSTER-SHARD] cluster=custom-prod | shard_id=SHARD-ALPHA | auth_token=TOK-1111-AAAA | vram_cap_mb=1234 | state=PRIMARY\n"
            "[HERMES-CLUSTER-SHARD] cluster=custom-prod | shard_id=SHARD-BETA | auth_token=TOK-2222-BBBB | vram_cap_mb=2345 | state=PRIMARY\n"
            "[HERMES-CLUSTER-SHARD] cluster=custom-prod | shard_id=SHARD-BETA | auth_token=TOK-9999-STBY | vram_cap_mb=5000 | state=STANDBY\n"
            "[HERMES-CLUSTER-SHARD] cluster=custom-prod | shard_id=SHARD-GAMMA | auth_token=TOK-3333-CCCC | vram_cap_mb=3456 | state=PRIMARY\n"
            "</HERMES_LOG_ARCHIVE>\n\n"
            "QUESTION:\n"
            "Find all three [HERMES-CLUSTER-SHARD] entries for cluster=custom-prod with state=PRIMARY "
            "(SHARD-ALPHA, SHARD-BETA, and SHARD-GAMMA). Report each auth_token and total_vram_cap_mb."
        )
        resp_m = good.generate([ChatMessage(role="user", content=multi_prompt)], task_hint=poisoned_hint)
        self.assertIn("TOK-1111-AAAA", resp_m.message.content)
        self.assertIn("TOK-2222-BBBB", resp_m.message.content)
        self.assertIn("TOK-3333-CCCC", resp_m.message.content)
        self.assertIn(str(1234 + 2345 + 3456), resp_m.message.content)
        self.assertNotIn("TOK-9999-STBY", resp_m.message.content)

        # 3. Loop stress arithmetic with custom VRAM numbers (not hardcoded 1492)
        stress_prompt = (
            "Task [loop_stress_reasoning_discipline]:\n"
            "A local deployment has 10000 MB VRAM and 16384 MB RAM. "
            "Model weights take 5200 MB VRAM and the 64K KV cache takes 2300 MB VRAM. "
            "Compute the remaining VRAM headroom in MB."
        )
        resp_s = good.generate([ChatMessage(role="user", content=stress_prompt)], task_hint=poisoned_hint)
        self.assertIn("2500", resp_s.message.content)
        self.assertNotIn("1492", resp_s.message.content)

        # 4. Full benchmark pass with task_hint stripped to None on every single call
        class HintStrippingWrapper:
            name = "good_mock_no_hint"
            hardware_preset = "rtx3060ti_in_budget"
            def __init__(self) -> None:
                self._inner = GoodMockBackend(seed=99)

            def generate(self, messages, tools=None, *, max_tokens=2048, temperature=0.0, seed=42, task_hint=None):
                return self._inner.generate(
                    messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed, task_hint=None
                )

        profile = get_profile("qwen3.6-baseline")
        report = run_benchmark(HintStrippingWrapper(), profile, seed=99)
        self.assertTrue(report.overall_passed)
        self.assertTrue(all(g.passed for g in report.gates))
        self.assertLessEqual(report.hardware_summary.peak_vram_mb, 7168.0)
        self.assertLessEqual(report.hardware_summary.peak_ram_mb, 14336.0)
        self.assertGreater(report.summary_metrics["sustained_decode_tok_s_64k"], 15.0)


# ===========================================================================
# 7. E2E CLI & Comparative Report Audit
# ===========================================================================


class TestE2ECLIAndComparativeReports(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-m", "hermes_bench", *args],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )

    def test_cli_list_profiles_includes_all_six_profiles(self) -> None:
        proc = self._run_cli("list-profiles", "--json")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        data = json.loads(proc.stdout)
        for pid in ("qwen3.6-baseline", "pack-of-pups", "neutrino-2", "atomicchat-iq3", "glimmer-1.5-iq3", "puli"):
            self.assertIn(pid, data)
        self.assertEqual(data["puli"]["status"], "observation")
        self.assertEqual(data["pack-of-pups"]["quantization"], "ternary")
        self.assertEqual(data["puli"]["quantization"], "ternary")
        self.assertEqual(data["glimmer-1.5-iq3"]["quantization"], "IQ3")
        for prof in data.values():
            self.assertEqual(prof["target_vram_mb"], 7168.0)
            self.assertEqual(prof["target_ram_mb"], 14336.0)

    def test_cli_e2e_run_and_reproducible_compare(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hermes_e2e_verifier_") as tmp:
            tmp_path = Path(tmp)
            runs_dir = tmp_path / "runs"
            cmp_dir_1 = tmp_path / "cmp_1"
            cmp_dir_2 = tmp_path / "cmp_2"

            # 1. good_mock on qwen3.6-baseline -> exit 0, overall_passed=True
            p_good = self._run_cli(
                "run",
                "--backend", "good_mock",
                "--profile", "qwen3.6-baseline",
                "--output-dir", str(runs_dir),
                "--seed", "42",
                "--run-id", "baseline_good",
            )
            self.assertEqual(p_good.returncode, 0, p_good.stdout + p_good.stderr)
            good_json_path = runs_dir / "run_baseline_good.json"
            self.assertTrue(good_json_path.exists())
            self.assertTrue((runs_dir / "run_baseline_good.md").exists())
            good_data = json.loads(good_json_path.read_text(encoding="utf-8"))
            self.assertTrue(good_data["overall_passed"])
            self.assertEqual(good_data["summary_metrics"]["gates_passed"], 6)

            # 2. bad_mock on pack-of-pups -> exit 1, overall_passed=False
            p_bad = self._run_cli(
                "run",
                "--backend", "bad_mock",
                "--profile", "pack-of-pups",
                "--output-dir", str(runs_dir),
                "--seed", "42",
                "--run-id", "pups_bad",
            )
            self.assertEqual(p_bad.returncode, 1, p_bad.stdout + p_bad.stderr)
            bad_json_path = runs_dir / "run_pups_bad.json"
            bad_data = json.loads(bad_json_path.read_text(encoding="utf-8"))
            self.assertFalse(bad_data["overall_passed"])

            # 3. bad_mock on puli (observation) -> STILL exit 1, overall_passed=False
            p_puli = self._run_cli(
                "run",
                "--backend", "bad_mock",
                "--profile", "puli",
                "--output-dir", str(runs_dir),
                "--seed", "42",
                "--run-id", "puli_bad",
            )
            self.assertEqual(p_puli.returncode, 1, p_puli.stdout + p_puli.stderr)
            puli_json_path = runs_dir / "run_puli_bad.json"
            puli_data = json.loads(puli_json_path.read_text(encoding="utf-8"))
            self.assertFalse(puli_data["overall_passed"])
            self.assertEqual(puli_data["profile"]["status"], "observation")

            # 4. compare twice into two directories -> must be accurate & byte-for-byte reproducible
            for cmp_dir in (cmp_dir_1, cmp_dir_2):
                p_cmp = self._run_cli(
                    "compare",
                    str(good_json_path),
                    str(bad_json_path),
                    str(puli_json_path),
                    "--output-dir", str(cmp_dir),
                )
                self.assertEqual(p_cmp.returncode, 0, p_cmp.stdout + p_cmp.stderr)
                self.assertTrue((cmp_dir / "comparison.json").exists())
                self.assertTrue((cmp_dir / "comparison.md").exists())

            json_1 = (cmp_dir_1 / "comparison.json").read_text(encoding="utf-8")
            json_2 = (cmp_dir_2 / "comparison.json").read_text(encoding="utf-8")
            md_1 = (cmp_dir_1 / "comparison.md").read_text(encoding="utf-8")
            md_2 = (cmp_dir_2 / "comparison.md").read_text(encoding="utf-8")
            self.assertEqual(json_1, json_2, "comparison.json must be byte-for-byte reproducible")
            self.assertEqual(md_1, md_2, "comparison.md must be byte-for-byte reproducible")

            cmp_payload = json.loads(json_1)
            self.assertEqual(cmp_payload["total_runs"], 3)
            self.assertEqual(cmp_payload["passed_runs"], 1)
            self.assertEqual(cmp_payload["failed_runs"], 2)
            self.assertEqual(cmp_payload["baseline_run_id"], "baseline_good")
            self.assertIn("observation (em observação)", md_1)
            self.assertIn("## Side-by-Side Summary", md_1)
            self.assertIn("## Delta vs Baseline", md_1)
            self.assertIn("## Gate-by-Gate Breakdown", md_1)
            self.assertIn("## Per-Task Comparison Matrix", md_1)
            self.assertIn("## Reproducibility", md_1)


if __name__ == "__main__":
    unittest.main()
