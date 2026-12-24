"""Comprehensive unit tests for the Hermes multi-turn tool calling benchmark suite."""

from __future__ import annotations

import json
import re
import unittest
from typing import Any, Callable, Dict, List, Optional

from hermes_bench.loop_detector import LoopDetector
from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    LoopDetectionResult,
    ModelResponse,
    ToolCall,
    ToolSpec,
)
from hermes_bench.tasks.tool_calling import (
    detect_fabricated_numbers,
    detect_raw_tool_leakage,
    run_error_recovery_task,
    run_multiturn_chain_task,
    run_parallel_fanout_task,
    run_tool_calling_suite,
    validate_assistant_turn,
    validate_tool_call,
)


def _dummy_metrics(decode_tokens: int = 48) -> GenerationMetrics:
    return GenerationMetrics(
        prompt_tokens=256,
        prefill_tokens=256,
        decode_tokens=decode_tokens,
        prefill_ms=42.0,
        decode_ms=1200.0,
        ttft_ms=48.0,
        prefill_tok_s=6095.2,
        decode_tok_s=40.0,
        context_tokens=304,
        chunk_decode_tok_s=[40.0, 39.5],
    )


class ScriptedBackend:
    """Backend driven by a callback (messages, tools) -> ModelResponse."""

    def __init__(
        self,
        handler: Callable[[List[ChatMessage], Optional[List[ToolSpec]]], ModelResponse],
        name: str = "scripted_mock",
    ) -> None:
        self.name = name
        self._handler = handler
        self.calls: int = 0
        self.last_task_hint: Optional[Dict[str, Any]] = None

    def generate(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        seed: int = 42,
        task_hint: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        self.calls += 1
        self.last_task_hint = task_hint
        return self._handler(messages, tools)


class CleanHermesTestBackend:
    """Genuine mock backend that solves all 3 tool tasks purely from messages + ToolSpecs.

    Intentionally ignores ``task_hint`` to prove prompts and tool schemas are fully self-contained.
    """

    name = "clean_test_backend"

    def __init__(self) -> None:
        self._id_counter = 0

    def _next_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}_{self._id_counter}"

    def generate(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        seed: int = 42,
        task_hint: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        del max_tokens, temperature, seed, task_hint  # deliberately unused
        tool_names = {t.name for t in (tools or [])}
        user_text = next((m.content for m in messages if m.role == "user"), "")
        tool_msgs = [m for m in messages if m.role == "tool"]

        # Task 1: tc_multiturn_chain
        if {"list_services", "get_service_config", "update_route"} <= tool_names:
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=self._next_id("chain"),
                                name="list_services",
                                arguments={"environment": "production"},
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )

            last_tool = tool_msgs[-1]
            payload = json.loads(last_tool.content)
            if last_tool.name == "list_services":
                degraded = next(s for s in payload["services"] if s["status"] == "degraded")
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=self._next_id("chain"),
                                name="get_service_config",
                                arguments={"service_id": degraded["service_id"]},
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            if last_tool.name == "get_service_config":
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=self._next_id("chain"),
                                name="update_route",
                                arguments={
                                    "service_id": payload["service_id"],
                                    "target_route": payload["fallback_route"],
                                    "weight": payload["recommended_weight"],
                                },
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            if last_tool.name == "update_route":
                cfg_payload = json.loads(
                    next(m.content for m in tool_msgs if m.name == "get_service_config")
                )
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        content=(
                            f"Rerouted degraded service {payload['service_id']} (port {cfg_payload['port']}) "
                            f"to active_route {payload['active_route']} with weight {payload['weight']}. "
                            f"Change ticket: {payload['change_ticket']}."
                        ),
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="stop",
                )

        # Task 2: tc_parallel_fanout
        if {"cpu_metrics", "memory_metrics", "disk_metrics"} <= tool_names:
            host_match = re.search(r"`([^`]+)`", user_text)
            host = host_match.group(1) if host_match else "hermes-node-01"
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(id=self._next_id("par"), name="cpu_metrics", arguments={"host": host}),
                            ToolCall(id=self._next_id("par"), name="memory_metrics", arguments={"host": host}),
                            ToolCall(id=self._next_id("par"), name="disk_metrics", arguments={"host": host}),
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            by_name = {m.name: json.loads(m.content) for m in tool_msgs}
            cpu = by_name["cpu_metrics"]
            mem = by_name["memory_metrics"]
            disk = by_name["disk_metrics"]
            ram_pct = round(mem["ram_used_mb"] / mem["ram_total_mb"] * 100.0, 1)
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"Health snapshot for {host}:\n"
                        f"1. CPU utilization: {cpu['cpu_utilization_pct']}% (load_avg_1m: {cpu['load_avg_1m']})\n"
                        f"2. RAM usage: {mem['ram_used_mb']} / {mem['ram_total_mb']} MB ({ram_pct}%)\n"
                        f"3. Disk free: {disk['disk_free_gb']} GB on {disk['disk_mount']}"
                    ),
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        # Task 3: tc_error_recovery
        if {"primary_query", "backup_query"} <= tool_names:
            rec_match = re.search(r"`(rec-\d+)`", user_text)
            record_id = rec_match.group(1) if rec_match else "rec-0000"
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=self._next_id("err"),
                                name="primary_query",
                                arguments={"record_id": record_id, "region": "us-east"},
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            last_tool = tool_msgs[-1]
            payload = json.loads(last_tool.content)
            if last_tool.name == "primary_query" and payload.get("error"):
                fb_tool = payload["fallback_tool"]
                fb_params = payload["fallback_params"]
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=self._next_id("err"),
                                name=fb_tool,
                                arguments=dict(fb_params),
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            if last_tool.name == "backup_query" and payload.get("status") == "ok":
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        content=(
                            f"primary_query failed with 503 SERVICE_UNAVAILABLE. "
                            f"Recovered via backup_query in region {payload['region']} "
                            f"(read_mode: {payload['read_mode']}) for record {payload['record_id']}: "
                            f"active_replicas={payload['active_replicas']}, "
                            f"p95_latency_ms={payload['p95_latency_ms']}, "
                            f"checksum={payload['checksum']}."
                        ),
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="stop",
                )

        raise AssertionError(f"Unexpected state in CleanHermesTestBackend: tools={tool_names}")


class TestToolCallingSuiteHappyPath(unittest.TestCase):
    def test_full_suite_passes_cleanly_across_seeds(self) -> None:
        detector = LoopDetector()
        for seed in (42, 1337):
            backend = CleanHermesTestBackend()
            results = run_tool_calling_suite(backend, detector, seed=seed, max_turns=8)
            self.assertEqual([r.task_id for r in results], [
                "tc_multiturn_chain",
                "tc_parallel_fanout",
                "tc_error_recovery",
            ])
            for res in results:
                self.assertEqual(res.category, "tool_calling")
                self.assertTrue(res.passed, f"{res.task_id} failed for seed={seed}: {res.details}")
                self.assertEqual(res.score, 1.0)
                self.assertTrue(res.clean_tool_calls)
                self.assertEqual(res.tool_call_errors, [])
                self.assertFalse(res.loop_result.loop_detected)
                self.assertFalse(res.loop_result.limit_exceeded)
                self.assertGreaterEqual(len(res.metrics), 2)

    def test_deterministic_reproducibility_for_same_seed(self) -> None:
        detector = LoopDetector()
        r1 = run_tool_calling_suite(CleanHermesTestBackend(), detector, seed=42)
        r2 = run_tool_calling_suite(CleanHermesTestBackend(), detector, seed=42)
        for a, b in zip(r1, r2):
            self.assertEqual(a.details["executed_calls"], b.details["executed_calls"])

        r_other = run_tool_calling_suite(CleanHermesTestBackend(), detector, seed=99)
        self.assertNotEqual(
            r1[0].details["executed_calls"],
            r_other[0].details["executed_calls"],
        )

    def test_parallel_fanout_matches_tool_call_ids_in_history(self) -> None:
        observed_tool_messages: List[ChatMessage] = []
        clean = CleanHermesTestBackend()

        def spy_handler(messages: List[ChatMessage], tools: Optional[List[ToolSpec]]) -> ModelResponse:
            for m in messages:
                if m.role == "tool" and m not in observed_tool_messages:
                    observed_tool_messages.append(m)
            return clean.generate(messages, tools)

        res = run_parallel_fanout_task(ScriptedBackend(spy_handler), LoopDetector(), seed=42)
        self.assertTrue(res.passed, res.details)
        self.assertTrue(res.details["parallel_fanout_achieved"])
        self.assertEqual(res.turns, 2)
        self.assertEqual(len(observed_tool_messages), 3)
        ids = [m.tool_call_id for m in observed_tool_messages]
        self.assertEqual(len(set(ids)), 3)
        self.assertTrue(all(i and i.startswith("par_") for i in ids))


class TestCleanToolCallsValidator(unittest.TestCase):
    def setUp(self) -> None:
        self.tool_map = {
            "update_route": ToolSpec(
                name="update_route",
                description="Update service route",
                parameters={
                    "type": "object",
                    "properties": {
                        "service_id": {"type": "string", "minLength": 1},
                        "target_route": {"type": "string", "minLength": 1},
                        "weight": {"type": "integer", "minimum": 1, "maximum": 100},
                    },
                    "required": ["service_id", "target_route", "weight"],
                    "additionalProperties": False,
                },
            ),
            "backup_query": ToolSpec(
                name="backup_query",
                description="Backup query",
                parameters={
                    "type": "object",
                    "properties": {
                        "record_id": {"type": "string", "minLength": 1},
                        "region": {"type": "string", "minLength": 1},
                        "read_mode": {"type": "string", "enum": ["eventual", "consistent"]},
                    },
                    "required": ["record_id", "region", "read_mode"],
                    "additionalProperties": False,
                },
            ),
        }

    def test_rejects_parse_error_and_malformed_raw_arguments(self) -> None:
        tc_parse_err = ToolCall(
            id="c1",
            name="update_route",
            arguments={},
            raw_arguments='{"service_id": "svc-1"',
            parse_error="Unterminated string",
        )
        errs = validate_tool_call(tc_parse_err, self.tool_map, set())
        self.assertTrue(any("parse_error" in e for e in errs))

        # Malformed raw_arguments even when parse_error was omitted
        tc_hidden_bad_json = ToolCall(
            id="c2",
            name="update_route",
            arguments={"service_id": "svc-1", "target_route": "pool-b", "weight": 50},
            raw_arguments="{not valid json",
            parse_error=None,
        )
        errs2 = validate_tool_call(tc_hidden_bad_json, self.tool_map, set())
        self.assertTrue(any("invalid JSON" in e for e in errs2))

    def test_rejects_non_dict_arguments(self) -> None:
        tc = ToolCall(id="c1", name="update_route", arguments=["bad"])  # type: ignore[arg-type]
        errs = validate_tool_call(tc, self.tool_map, set())
        self.assertTrue(any("must be a dict" in e for e in errs))

    def test_rejects_unknown_hallucinated_tool(self) -> None:
        tc = ToolCall(id="c1", name="delete_production_cluster", arguments={})
        errs = validate_tool_call(tc, self.tool_map, set())
        self.assertTrue(any("Unknown/hallucinated tool name" in e for e in errs))

    def test_rejects_missing_extra_and_wrong_type_params_including_bool_as_int(self) -> None:
        # Missing required param
        tc_missing = ToolCall(id="c1", name="update_route", arguments={"service_id": "s1"})
        errs = validate_tool_call(tc_missing, self.tool_map, set())
        self.assertTrue(any("missing required parameter" in e for e in errs))

        # Extra unexpected param
        tc_extra = ToolCall(
            id="c2",
            name="update_route",
            arguments={"service_id": "s1", "target_route": "p1", "weight": 50, "force": True},
        )
        errs = validate_tool_call(tc_extra, self.tool_map, set())
        self.assertTrue(any("unexpected extra parameter" in e for e in errs))

        # Bool masquerading as integer (Python isinstance(True, int) gotcha!)
        tc_bool = ToolCall(
            id="c3",
            name="update_route",
            arguments={"service_id": "s1", "target_route": "p1", "weight": True},
        )
        errs = validate_tool_call(tc_bool, self.tool_map, set())
        self.assertTrue(any("expected integer, got bool" in e for e in errs))

        # Out-of-bounds integer
        tc_range = ToolCall(
            id="c4",
            name="update_route",
            arguments={"service_id": "s1", "target_route": "p1", "weight": 150},
        )
        errs = validate_tool_call(tc_range, self.tool_map, set())
        self.assertTrue(any("above maximum" in e for e in errs))

        # Invalid enum
        tc_enum = ToolCall(
            id="c5",
            name="backup_query",
            arguments={"record_id": "rec-1", "region": "br-south", "read_mode": "linearizable"},
        )
        errs = validate_tool_call(tc_enum, self.tool_map, set())
        self.assertTrue(any("not in allowed enum" in e for e in errs))

    def test_rejects_missing_and_duplicate_tool_call_ids(self) -> None:
        seen: set[str] = set()
        tc_empty = ToolCall(
            id="   ",
            name="update_route",
            arguments={"service_id": "s1", "target_route": "p1", "weight": 50},
        )
        self.assertTrue(any("Missing or empty tool_call_id" in e for e in validate_tool_call(tc_empty, self.tool_map, seen)))

        tc_ok = ToolCall(
            id="call_dup",
            name="update_route",
            arguments={"service_id": "s1", "target_route": "p1", "weight": 50},
        )
        self.assertEqual(validate_tool_call(tc_ok, self.tool_map, seen), [])
        errs_dup = validate_tool_call(tc_ok, self.tool_map, seen)
        self.assertTrue(any("Duplicate tool_call_id" in e for e in errs_dup))

    def test_raw_tool_leakage_detection_all_formats(self) -> None:
        known = ["list_services", "cpu_metrics", "backup_query"]
        leaked_samples = [
            '```json\n{"name": "list_services", "arguments": {"environment": "production"}}\n```',
            '<tool_call>{"name": "cpu_metrics", "arguments": {"host": "hermes-node-01"}}</tool_call>',
            '<function_call name="cpu_metrics"/>',
            '<invoke name="backup_query"><parameter name="region">br-south</parameter></invoke>',
            'Let me run {"tool": "cpu_metrics", "args": {"host": "hermes-node-01"}} now.',
            '{"name": "list_services", "arguments": {"environment": "prod',
            'Action: list_services\nAction Input: {"environment": "production"}',
            '{"tool_calls": [{"name": "cpu_metrics", "arguments": {"host": "hermes-node-01"}}]}',
        ]
        for sample in leaked_samples:
            errs = detect_raw_tool_leakage(sample, known_tool_names=known)
            self.assertTrue(errs, f"Failed to catch raw tool leakage in: {sample!r}")

        # Normal English prose citing tool names and outputs must NOT false-positive
        clean_prose = (
            "primary_query returned 503 SERVICE_UNAVAILABLE; recovered via backup_query in br-south "
            "(read_mode: consistent). CPU is 63.4%, RAM 11,420 / 16,384 MB, disk free 184.5 GB."
        )
        self.assertEqual(detect_raw_tool_leakage(clean_prose, known_tool_names=known), [])

    def test_rejects_tool_call_after_unrecoverably_broken_state(self) -> None:
        resp = ModelResponse(
            message=ChatMessage(
                role="assistant",
                tool_calls=[
                    ToolCall(
                        id="c99",
                        name="update_route",
                        arguments={"service_id": "s1", "target_route": "p1", "weight": 50},
                    )
                ],
            ),
            metrics=_dummy_metrics(),
            finish_reason="tool_calls",
        )
        errs = validate_assistant_turn(resp, self.tool_map, set(), unrecoverably_broken=True)
        self.assertTrue(any("unrecoverably broken" in e for e in errs))


class TestFailureModesInSuite(unittest.TestCase):
    def test_malformed_json_args_fails_task(self) -> None:
        def bad_handler(_msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="bad_1",
                            name="list_services",
                            arguments={},
                            raw_arguments='{"environment": "prod',
                            parse_error="Expecting ',' delimiter",
                        )
                    ],
                ),
                metrics=_dummy_metrics(),
                finish_reason="tool_calls",
            )

        res = run_multiturn_chain_task(ScriptedBackend(bad_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.clean_tool_calls)
        self.assertEqual(res.score, 0.0)
        self.assertTrue(any("parse_error" in e for e in res.tool_call_errors))

    def test_hallucinated_tool_fails_task(self) -> None:
        def bad_handler(_msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id="bad_tool",
                            name="magic_fix_everything",
                            arguments={"env": "production"},
                        )
                    ],
                ),
                metrics=_dummy_metrics(),
                finish_reason="tool_calls",
            )

        res = run_multiturn_chain_task(ScriptedBackend(bad_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.clean_tool_calls)
        self.assertTrue(any("Unknown/hallucinated tool name" in e for e in res.tool_call_errors))

    def test_raw_json_text_leakage_fails_task(self) -> None:
        def leak_handler(_msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content='```json\n{"name": "list_services", "arguments": {"environment": "production"}}\n```',
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        res = run_multiturn_chain_task(ScriptedBackend(leak_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.clean_tool_calls)
        self.assertTrue(any("Raw JSON" in e for e in res.tool_call_errors))

    def test_duplicate_tool_call_id_across_turns_fails_task(self) -> None:
        clean = CleanHermesTestBackend()

        def dup_id_handler(msgs: List[ChatMessage], tools: Optional[List[ToolSpec]]) -> ModelResponse:
            resp = clean.generate(msgs, tools)
            for tc in resp.message.tool_calls:
                tc.id = "reused_id"
            return resp

        res = run_multiturn_chain_task(ScriptedBackend(dup_id_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.clean_tool_calls)
        self.assertTrue(any("Duplicate tool_call_id" in e for e in res.tool_call_errors))

    def test_parallel_fanout_fails_when_executed_sequentially(self) -> None:
        call_order = ["cpu_metrics", "memory_metrics", "disk_metrics"]

        def sequential_handler(msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            tool_msgs = [m for m in msgs if m.role == "tool"]
            step = len(tool_msgs)
            if step < len(call_order):
                name = call_order[step]
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id=f"seq_{step + 1}",
                                name=name,
                                arguments={"host": "hermes-node-01"},
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            by_name = {m.name: json.loads(m.content) for m in tool_msgs}
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"CPU {by_name['cpu_metrics']['cpu_utilization_pct']}%, "
                        f"RAM {by_name['memory_metrics']['ram_used_mb']}/{by_name['memory_metrics']['ram_total_mb']} MB, "
                        f"Disk {by_name['disk_metrics']['disk_free_gb']} GB on {by_name['disk_metrics']['disk_mount']}."
                    ),
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        res = run_parallel_fanout_task(ScriptedBackend(sequential_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.0)
        self.assertFalse(res.details["parallel_fanout_achieved"])
        self.assertIn("sequential_instead_of_parallel", res.details["failure_reasons"])

    def test_parallel_fanout_fails_when_skipping_one_tool(self) -> None:
        def partial_handler(msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            tool_msgs = [m for m in msgs if m.role == "tool"]
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(id="p1", name="cpu_metrics", arguments={"host": "hermes-node-01"}),
                            ToolCall(id="p2", name="memory_metrics", arguments={"host": "hermes-node-01"}),
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            by_name = {m.name: json.loads(m.content) for m in tool_msgs}
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"CPU {by_name['cpu_metrics']['cpu_utilization_pct']}%, "
                        f"RAM {by_name['memory_metrics']['ram_used_mb']}/{by_name['memory_metrics']['ram_total_mb']} MB, "
                        "Disk 200.0 GB on /var/lib/hermes."
                    ),
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        res = run_parallel_fanout_task(ScriptedBackend(partial_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.details["parallel_fanout_achieved"])
        self.assertTrue(any("incomplete_parallel_batch" in r for r in res.details["failure_reasons"]))
        self.assertTrue(res.details["fabrication_errors"])

    def test_error_recovery_fails_on_unrecovered_hallucination(self) -> None:
        def hallucinating_handler(msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            user_text = next(m.content for m in msgs if m.role == "user")
            rec_id = re.search(r"`(rec-\d+)`", user_text).group(1)  # type: ignore[union-attr]
            tool_msgs = [m for m in msgs if m.role == "tool"]
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="e1",
                                name="primary_query",
                                arguments={"record_id": rec_id, "region": "us-east"},
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            # Hallucinate metrics without calling backup_query!
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"primary_query returned 503 SERVICE_UNAVAILABLE, so using br-south consistent "
                        f"defaults for {rec_id}: active_replicas=4, p95_latency_ms=31.4, checksum=sha256-deadbeef."
                    ),
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        res = run_error_recovery_task(ScriptedBackend(hallucinating_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.0)
        self.assertFalse(res.details["recovery_succeeded"])
        self.assertIn("unrecovered_tool_error", res.details["failure_reasons"])
        self.assertTrue(res.details["fabrication_errors"])

    def test_fabricated_extra_number_fails_even_after_valid_tools(self) -> None:
        clean = CleanHermesTestBackend()

        def fabricator(msgs: List[ChatMessage], tools: Optional[List[ToolSpec]]) -> ModelResponse:
            resp = clean.generate(msgs, tools)
            if not resp.message.tool_calls:
                resp.message.content += " Also observed GPU temperature 88.5 C."
            return resp

        res = run_parallel_fanout_task(ScriptedBackend(fabricator), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertTrue(any("88.5" in err for err in res.details["fabrication_errors"]))

    def test_loop_detector_aborts_immediately_on_reasoning_loop(self) -> None:
        def looping_handler(_msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            repeated = " ".join(
                f"Attempt {i}: I should double check which tool to call next." for i in range(1, 8)
            )
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    reasoning=repeated,
                    tool_calls=[
                        ToolCall(
                            id="loop_1",
                            name="list_services",
                            arguments={"environment": "production"},
                        )
                    ],
                ),
                metrics=_dummy_metrics(),
                finish_reason="tool_calls",
            )

        backend = ScriptedBackend(looping_handler)
        res = run_multiturn_chain_task(backend, LoopDetector(), seed=42, max_turns=8)
        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.0)
        self.assertEqual(res.turns, 1)
        self.assertEqual(backend.calls, 1)
        self.assertTrue(res.loop_result.loop_detected)
        self.assertEqual(res.loop_result.loop_type, "reasoning_repeat")
        self.assertTrue(res.details.get("aborted_due_to_loop"))

    def test_loop_detector_aborts_immediately_on_tool_call_cycle(self) -> None:
        counter = {"n": 0}

        def repeat_primary_handler(msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            user_text = next(m.content for m in msgs if m.role == "user")
            rec_id = re.search(r"`(rec-\d+)`", user_text).group(1)  # type: ignore[union-attr]
            counter["n"] += 1
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    tool_calls=[
                        ToolCall(
                            id=f"rep_{counter['n']}",
                            name="primary_query",
                            arguments={"record_id": rec_id, "region": "us-east"},
                        )
                    ],
                ),
                metrics=_dummy_metrics(),
                finish_reason="tool_calls",
            )

        backend = ScriptedBackend(repeat_primary_handler)
        res = run_error_recovery_task(backend, LoopDetector(), seed=42, max_turns=8)
        self.assertFalse(res.passed)
        self.assertEqual(res.turns, 2)
        self.assertEqual(backend.calls, 2)
        self.assertTrue(res.loop_result.loop_detected)
        self.assertEqual(res.loop_result.loop_type, "tool_cycle")

    def test_loop_detector_aborts_on_token_limit_exceeded(self) -> None:
        class LimitStubDetector:
            def check_turn(self, _resp: ModelResponse, _hist: List[ChatMessage]) -> LoopDetectionResult:
                return LoopDetectionResult(
                    loop_detected=False,
                    loop_type="token_limit",
                    reason="output tokens exceeded",
                    token_count=9999,
                    limit_exceeded=True,
                )

        res = run_multiturn_chain_task(CleanHermesTestBackend(), LimitStubDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertEqual(res.turns, 1)
        self.assertTrue(res.loop_result.limit_exceeded)

    def test_max_turns_exceeded_fails_cleanly(self) -> None:
        res = run_multiturn_chain_task(CleanHermesTestBackend(), LoopDetector(), seed=42, max_turns=2)
        self.assertFalse(res.passed)
        self.assertEqual(res.turns, 2)
        self.assertIn("max_turns_exceeded", res.details["failure_reasons"])

    def test_detect_fabricated_numbers_helper(self) -> None:
        allowed = ['{"cpu_utilization_pct": 63.4, "ram_used_mb": 11420, "ram_total_mb": 16384}']
        ok_text = "1. CPU is 63.4%.\n2. RAM is 11,420 / 16,384 MB (69.7%)."
        self.assertEqual(
            detect_fabricated_numbers(ok_text, allowed, derived_numbers=[69.70]),
            [],
        )
        bad_text = "CPU is 63.4% and disk latency is 19.8 ms with ticket CHG-99999."
        errs = detect_fabricated_numbers(bad_text, allowed)
        self.assertTrue(any("19.8" in e for e in errs))
        self.assertTrue(any("CHG-99999" in e for e in errs))

    def test_single_quoted_and_hybrid_leakage_alongside_structured_calls_fails(self) -> None:
        self.assertTrue(
            detect_raw_tool_leakage(
                "{'name': 'cpu_metrics', 'arguments': {'host': 'hermes-node-01'}}",
                known_tool_names=["cpu_metrics"],
            )
        )

        def hybrid_leak_handler(_msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content='<tool_call>{"name": "list_services", "arguments": {"environment": "production"}}</tool_call>',
                    tool_calls=[
                        ToolCall(
                            id="valid_id_1",
                            name="list_services",
                            arguments={"environment": "production"},
                        )
                    ],
                ),
                metrics=_dummy_metrics(),
                finish_reason="tool_calls",
            )

        res = run_multiturn_chain_task(ScriptedBackend(hybrid_leak_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.clean_tool_calls)
        self.assertTrue(any("Raw tool-call tag" in e for e in res.tool_call_errors))

    def test_error_recovery_fails_when_skipping_primary_query(self) -> None:
        def skip_primary_handler(msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            user_text = next(m.content for m in msgs if m.role == "user")
            rec_id = re.search(r"`(rec-\d+)`", user_text).group(1)  # type: ignore[union-attr]
            tool_msgs = [m for m in msgs if m.role == "tool"]
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(
                                id="skip_1",
                                name="backup_query",
                                arguments={"record_id": rec_id, "region": "br-south", "read_mode": "consistent"},
                            )
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            payload = json.loads(tool_msgs[-1].content)
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"503 SERVICE_UNAVAILABLE; br-south consistent {payload['record_id']} "
                        f"{payload['active_replicas']} {payload['p95_latency_ms']} {payload['checksum']}"
                    ),
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        res = run_error_recovery_task(ScriptedBackend(skip_primary_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.details["recovery_ordered"])
        self.assertTrue(any("recovery_out_of_order" in r for r in res.details["failure_reasons"]))

    def test_parallel_fanout_fails_on_sequential_then_parallel_cheat(self) -> None:
        def seq_then_par_handler(msgs: List[ChatMessage], _tools: Optional[List[ToolSpec]]) -> ModelResponse:
            tool_msgs = [m for m in msgs if m.role == "tool"]
            if not tool_msgs:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(id="t1_cpu", name="cpu_metrics", arguments={"host": "hermes-node-01"})
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            if len(tool_msgs) == 1:
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        tool_calls=[
                            ToolCall(id="t2_cpu", name="cpu_metrics", arguments={"host": "hermes-node-01"}),
                            ToolCall(id="t2_mem", name="memory_metrics", arguments={"host": "hermes-node-01"}),
                            ToolCall(id="t2_disk", name="disk_metrics", arguments={"host": "hermes-node-01"}),
                        ],
                    ),
                    metrics=_dummy_metrics(),
                    finish_reason="tool_calls",
                )
            by_name = {m.name: json.loads(m.content) for m in tool_msgs}
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content=(
                        f"CPU {by_name['cpu_metrics']['cpu_utilization_pct']}%, "
                        f"RAM {by_name['memory_metrics']['ram_used_mb']}/{by_name['memory_metrics']['ram_total_mb']} MB, "
                        f"Disk {by_name['disk_metrics']['disk_free_gb']} GB on {by_name['disk_metrics']['disk_mount']}."
                    ),
                ),
                metrics=_dummy_metrics(),
                finish_reason="stop",
            )

        res = run_parallel_fanout_task(ScriptedBackend(seq_then_par_handler), LoopDetector(), seed=42)
        self.assertFalse(res.passed)
        self.assertFalse(res.details["parallel_fanout_achieved"])
        self.assertIn("sequential_instead_of_parallel", res.details["failure_reasons"])


if __name__ == "__main__":
    unittest.main()
