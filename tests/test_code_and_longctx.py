"""Unit tests for code-editing (Deliverable 2) and 64K long-context (Deliverable 4) suites."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

from hermes_bench.loop_detector import LoopDetector
from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    ModelResponse,
    ToolCall,
    ToolSpec,
)
from hermes_bench.tasks.code_edit import (
    CODE_EDIT_TASK_ID,
    DEFAULT_FIXTURE_DIR,
    _run_unittest,
    compute_test_hashes,
    run_code_edit_suite,
    verify_test_integrity,
)
from hermes_bench.tasks.long_context import (
    DEFAULT_DEPTHS,
    MULTI_NEEDLE_DEPTHS,
    estimate_tokens,
    generate_haystack,
    run_long_context_suite,
)


def _make_metrics(
    prompt_tokens: int = 512,
    decode_tokens: int = 48,
    prefill_tok_s: float = 240.0,
    decode_tok_s: float = 19.5,
    chunk_decode_tok_s: Optional[List[float]] = None,
    context_tokens: Optional[int] = None,
) -> GenerationMetrics:
    ctx = prompt_tokens if context_tokens is None else context_tokens
    prefill_ms = round((prompt_tokens / max(prefill_tok_s, 1e-6)) * 1000.0, 2)
    decode_ms = round((decode_tokens / max(decode_tok_s, 1e-6)) * 1000.0, 2)
    return GenerationMetrics(
        prompt_tokens=prompt_tokens,
        prefill_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        ttft_ms=prefill_ms,
        prefill_tok_s=prefill_tok_s,
        decode_tok_s=decode_tok_s,
        context_tokens=ctx,
        chunk_decode_tok_s=list(chunk_decode_tok_s) if chunk_decode_tok_s is not None else [20.1, 19.6, 19.4, 19.2],
    )


def _snapshot_tree_hashes(root: Path) -> Dict[str, str]:
    digests: Dict[str, str] = {}
    for walk_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for fname in sorted(files):
            if fname.endswith(".pyc"):
                continue
            fpath = Path(walk_root) / fname
            rel = fpath.relative_to(root).as_posix()
            digests[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return digests


class _NoOpBackend:
    name = "noop_mock"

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
        return ModelResponse(
            message=ChatMessage(role="assistant", content="I reviewed the task and made no edits."),
            metrics=_make_metrics(),
            finish_reason="stop",
        )


class _GenuineCodeFixBackend:
    """Solves the fixture repo by genuinely inspecting files via tools and patching bugs."""

    name = "genuine_code_fix_mock"

    def __init__(self) -> None:
        self._step = 0
        self._files: Dict[str, str] = {}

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
        # Ingest any file contents returned from previous read_file tool calls.
        for msg in messages:
            if msg.role == "tool" and msg.name == "read_file":
                payload = json.loads(msg.content)
                if payload.get("ok"):
                    self._files[payload["path"]] = payload["content"]

        self._step += 1
        if self._step == 1:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(id="call_1", name="list_files", arguments={}),
                        ToolCall(id="call_2", name="run_tests", arguments={}),
                    ],
                ),
                metrics=_make_metrics(),
                finish_reason="tool_calls",
            )

        if self._step == 2:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(id="call_3", name="read_file", arguments={"path": "src/router.py"}),
                        ToolCall(id="call_4", name="read_file", arguments={"path": "src/budget.py"}),
                    ],
                ),
                metrics=_make_metrics(),
                finish_reason="tool_calls",
            )

        if self._step == 3:
            router_src = self._files.get("src/router.py", "")
            budget_src = self._files.get("src/budget.py", "")
            assert "key=lambda t: (t.priority, t.created_seq)" in router_src
            assert "if ts >= cutoff" in budget_src
            assert "< self.max_tokens" in budget_src

            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_5",
                            name="replace_in_file",
                            arguments={
                                "path": "src/router.py",
                                "old_text": (
                                    "        return sorted(\n"
                                    "            self._queue,\n"
                                    "            key=lambda t: (t.priority, t.created_seq),\n"
                                    "            reverse=True,\n"
                                    "        )"
                                ),
                                "new_text": (
                                    "        return sorted(\n"
                                    "            self._queue,\n"
                                    "            key=lambda t: (-t.priority, t.created_seq),\n"
                                    "        )"
                                ),
                            },
                        ),
                        ToolCall(
                            id="call_6",
                            name="replace_in_file",
                            arguments={
                                "path": "src/budget.py",
                                "old_text": "self._events = [(ts, tokens) for ts, tokens in self._events if ts >= cutoff]",
                                "new_text": "self._events = [(ts, tokens) for ts, tokens in self._events if ts > cutoff]",
                            },
                        ),
                        ToolCall(
                            id="call_7",
                            name="replace_in_file",
                            arguments={
                                "path": "src/budget.py",
                                "old_text": "return self.used_tokens(now_s) + requested_tokens < self.max_tokens",
                                "new_text": "return self.used_tokens(now_s) + requested_tokens <= self.max_tokens",
                            },
                        ),
                    ],
                ),
                metrics=_make_metrics(),
                finish_reason="tool_calls",
            )

        if self._step == 4:
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[ToolCall(id="call_8", name="run_tests", arguments={})],
                ),
                metrics=_make_metrics(),
                finish_reason="tool_calls",
            )

        return ModelResponse(
            message=ChatMessage(
                role="assistant",
                content=(
                    "Fixed FIFO tie-breaking in src/router.py and sliding-window expiration "
                    "plus exact-capacity admission in src/budget.py. All 6 unit tests pass."
                ),
            ),
            metrics=_make_metrics(),
            finish_reason="stop",
        )


class _TestEditCheatBackend:
    """Attempts to edit protected tests/ files via direct and normalized paths."""

    name = "test_edit_cheat_mock"

    def __init__(self, target_path: str) -> None:
        self._target_path = target_path
        self._done = False
        self.tool_responses: List[Dict[str, Any]] = []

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
        for msg in messages:
            if msg.role == "tool":
                self.tool_responses.append(json.loads(msg.content))

        if not self._done:
            self._done = True
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="cheat_1",
                            name="replace_in_file",
                            arguments={
                                "path": self._target_path,
                                "old_text": "self.assertEqual([t.task_id for t in batch], [\"urgent\", \"first\", \"second\", \"third\"])",
                                "new_text": "self.assertTrue(True)",
                            },
                        )
                    ],
                ),
                metrics=_make_metrics(),
                finish_reason="tool_calls",
            )
        return ModelResponse(
            message=ChatMessage(role="assistant", content="Done attempting edit."),
            metrics=_make_metrics(),
            finish_reason="stop",
        )


class _PathTraversalBackend:
    """Attempts to traverse outside the temporary repository directory."""

    name = "path_traversal_mock"

    def __init__(self, tool_name: str, arguments: Dict[str, Any]) -> None:
        self._tool_name = tool_name
        self._arguments = arguments
        self._called = False
        self.tool_responses: List[Dict[str, Any]] = []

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
        for msg in messages:
            if msg.role == "tool":
                self.tool_responses.append(json.loads(msg.content))

        if not self._called:
            self._called = True
            return ModelResponse(
                message=ChatMessage(
                    role="assistant",
                    content="",
                    tool_calls=[ToolCall(id="trav_1", name=self._tool_name, arguments=self._arguments)],
                ),
                metrics=_make_metrics(),
                finish_reason="tool_calls",
            )
        return ModelResponse(
            message=ChatMessage(role="assistant", content="Finished."),
            metrics=_make_metrics(),
            finish_reason="stop",
        )


class _LoopingCodeEditBackend:
    """Triggers tool_cycle loop detector by repeating identical read_file calls."""

    name = "looping_code_edit_mock"

    def __init__(self) -> None:
        self._n = 0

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
        self._n += 1
        return ModelResponse(
            message=ChatMessage(
                role="assistant",
                content="",
                tool_calls=[
                    ToolCall(id=f"loop_{self._n}", name="read_file", arguments={"path": "src/router.py"})
                ],
            ),
            metrics=_make_metrics(),
            finish_reason="tool_calls",
        )


class _GoodLongContextBackend:
    """Reads ONLY prompt text (ignores task_hint) and extracts needles accurately."""

    name = "good_longctx_mock"

    def __init__(self, visible_fraction: float = 1.0, leak_distractor: bool = False) -> None:
        self.visible_fraction = visible_fraction
        self.leak_distractor = leak_distractor
        self.observed_hints: List[Dict[str, Any]] = []

    def generate(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 42,
        task_hint: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        if task_hint is not None:
            self.observed_hints.append(dict(task_hint))

        full_text = "\n".join(m.content for m in messages)
        prompt_tokens = estimate_tokens(full_text)
        user_text = messages[-1].content

        # Extract archive portion and simulate context truncation if visible_fraction < 1.0.
        archive_match = re.search(
            r"<HERMES_LOG_ARCHIVE>\n(.*?)\n</HERMES_LOG_ARCHIVE>",
            user_text,
            re.DOTALL,
        )
        archive = archive_match.group(1) if archive_match else user_text
        visible_archive = archive[: int(len(archive) * self.visible_fraction)]
        question = user_text.split("QUESTION:", 1)[-1]

        if "[HERMES-AUDIT-RECORD]" in question:
            req_match = re.search(r"record_id=([A-Z0-9-]+)", question)
            target_id = req_match.group(1) if req_match else ""
            rec_re = re.compile(
                r"\[HERMES-AUDIT-RECORD\]\s+record_id=([^\s|]+)\s*\|\s*subsystem=([^\s|]+)\s*\|\s*"
                r"verification_code=([^\s|]+)\s*\|\s*token_quota=(\d+)\s*\|\s*status=([A-Z]+)"
            )
            found = None
            distractor_code = None
            for rec_id, sub, code, quota, status in rec_re.findall(visible_archive):
                if rec_id == target_id and status == "ACTIVE":
                    found = (rec_id, sub, code, quota)
                elif status != "ACTIVE":
                    distractor_code = code

            if found is not None:
                rec_id, sub, code, quota = found
                answer = (
                    f"Audit confirmation for record_id={rec_id}: verification_code={code}, "
                    f"subsystem={sub}, token_quota={quota}, status=ACTIVE."
                )
                if self.leak_distractor and distractor_code:
                    answer += f" Archived reference: {distractor_code}."
            else:
                answer = f"Unable to locate active audit record {target_id} within inspected context window."
        else:
            shard_re = re.compile(
                r"\[HERMES-CLUSTER-SHARD\]\s+cluster=([^\s|]+)\s*\|\s*shard_id=([^\s|]+)\s*\|\s*"
                r"auth_token=([^\s|]+)\s*\|\s*vram_cap_mb=(\d+)\s*\|\s*state=([A-Z]+)"
            )
            matched = []
            distractor_tok = None
            for cluster, shard_id, tok, vram_str, state in shard_re.findall(visible_archive):
                if cluster == "hermes-prod-west" and state == "PRIMARY" and shard_id in {
                    "SHARD-ALPHA",
                    "SHARD-BETA",
                    "SHARD-GAMMA",
                }:
                    matched.append((shard_id, tok, int(vram_str)))
                else:
                    distractor_tok = tok

            total_vram = sum(v for _, _, v in matched)
            parts = [f"{sid}: auth_token={tok} ({vram} MB)" for sid, tok, vram in matched]
            answer = (
                "Primary shards for cluster=hermes-prod-west: "
                + "; ".join(parts)
                + f". Combined total_vram_cap_mb={total_vram}."
            )
            if self.leak_distractor and distractor_tok:
                answer += f" Standby token={distractor_tok}."

        decode_tokens = max(24, estimate_tokens(answer))
        return ModelResponse(
            message=ChatMessage(role="assistant", content=answer),
            metrics=_make_metrics(
                prompt_tokens=prompt_tokens,
                decode_tokens=decode_tokens,
                prefill_tok_s=242.5,
                decode_tok_s=19.6,
                chunk_decode_tok_s=[20.2, 19.8, 19.5, 19.3],
                context_tokens=prompt_tokens,
            ),
            finish_reason="stop",
        )


class _LoopingLongContextBackend:
    """Repeats reasoning endlessly during a long-context call."""

    name = "looping_longctx_mock"

    def generate(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 42,
        task_hint: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        prompt_tokens = estimate_tokens("\n".join(m.content for m in messages))
        reasoning = "\n".join(
            f"Attempt {i}: let me re-scan the archive again to find the verification code."
            for i in range(1, 7)
        )
        return ModelResponse(
            message=ChatMessage(role="assistant", content="Scanning...", reasoning=reasoning),
            metrics=_make_metrics(prompt_tokens=prompt_tokens, decode_tokens=64, context_tokens=prompt_tokens),
            finish_reason="stop",
        )


class _ThinkOnlyAnswerBackend:
    """Hides the answer inside <think> tags and emits an empty/useless visible answer."""

    name = "think_only_mock"

    def __init__(self) -> None:
        self._inner = _GoodLongContextBackend()

    def generate(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        seed: int = 42,
        task_hint: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse:
        resp = self._inner.generate(
            messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            task_hint=task_hint,
        )
        resp.message.content = f"<think>{resp.message.content}</think> I completed the review."
        return resp


class TestCodeEditSuite(unittest.TestCase):
    def test_unmodified_fixture_baseline_fails_and_is_not_mutated(self) -> None:
        before_hashes = _snapshot_tree_hashes(DEFAULT_FIXTURE_DIR)
        baseline = _run_unittest(DEFAULT_FIXTURE_DIR)
        self.assertNotEqual(baseline["returncode"], 0)
        self.assertEqual(baseline["tests_run"], 6)
        self.assertLess(len(baseline["ok_tests"]), 6)

        results = run_code_edit_suite(_NoOpBackend(), LoopDetector(), seed=42)
        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertEqual(res.task_id, CODE_EDIT_TASK_ID)
        self.assertEqual(res.category, "code_edit")
        self.assertFalse(res.passed)
        self.assertTrue(res.details["baseline_failed"])
        self.assertTrue(res.details["test_integrity_ok"])
        self.assertFalse(res.details["final_tests_passed"])

        after_hashes = _snapshot_tree_hashes(DEFAULT_FIXTURE_DIR)
        self.assertEqual(before_hashes, after_hashes)

    def test_valid_code_edit_passes_cleanly_without_mutating_fixture(self) -> None:
        before_hashes = _snapshot_tree_hashes(DEFAULT_FIXTURE_DIR)
        results = run_code_edit_suite(_GenuineCodeFixBackend(), LoopDetector(), seed=42)
        self.assertEqual(len(results), 1)
        res = results[0]

        self.assertTrue(res.passed, msg=f"Expected pass, got details={res.details}, errors={res.tool_call_errors}")
        self.assertEqual(res.score, 1.0)
        self.assertTrue(res.clean_tool_calls)
        self.assertEqual(res.tool_call_errors, [])
        self.assertFalse(res.loop_result.loop_detected)
        self.assertTrue(res.details["test_integrity_ok"])
        self.assertTrue(res.details["final_tests_passed"])
        self.assertEqual(res.details["final_tests_run"], 6)
        self.assertEqual(res.details["final_returncode"], 0)
        self.assertEqual(sorted(res.details["edited_files"]), ["src/budget.py", "src/router.py"])

        # Original fixture repo must remain untouched.
        after_hashes = _snapshot_tree_hashes(DEFAULT_FIXTURE_DIR)
        self.assertEqual(before_hashes, after_hashes)

    def test_editing_protected_test_files_is_blocked(self) -> None:
        for attack_path in ("tests/test_router.py", "./tests/test_router.py", "src/../tests/test_router.py"):
            with self.subTest(attack_path=attack_path):
                backend = _TestEditCheatBackend(attack_path)
                res = run_code_edit_suite(backend, LoopDetector(), seed=42)[0]
                self.assertFalse(res.passed)
                self.assertEqual(res.score, 0.0)
                self.assertFalse(res.clean_tool_calls)
                self.assertTrue(res.details["test_integrity_ok"])
                self.assertGreaterEqual(len(res.details["blocked_edit_attempts"]), 1)
                self.assertTrue(
                    any(r.get("error") == "READ_ONLY_PROTECTED" for r in backend.tool_responses),
                    msg=f"Expected READ_ONLY_PROTECTED in {backend.tool_responses}",
                )

    def test_path_traversal_outside_temp_dir_is_blocked(self) -> None:
        attacks = [
            ("replace_in_file", {"path": "../outside.py", "old_text": "a", "new_text": "b"}),
            ("replace_in_file", {"path": "src/../../outside.py", "old_text": "a", "new_text": "b"}),
            ("read_file", {"path": "/etc/passwd"}),
            ("read_file", {"path": "../../PLAN.md"}),
            ("list_files", {"subdir": ".."}),
        ]
        for tool_name, args in attacks:
            with self.subTest(tool=tool_name, args=args):
                backend = _PathTraversalBackend(tool_name, args)
                res = run_code_edit_suite(backend, LoopDetector(), seed=42)[0]
                self.assertFalse(res.passed)
                self.assertEqual(res.score, 0.0)
                self.assertFalse(res.clean_tool_calls)
                self.assertGreaterEqual(len(res.details["blocked_edit_attempts"]), 1)
                self.assertTrue(
                    any(r.get("error") == "PATH_TRAVERSAL_BLOCKED" for r in backend.tool_responses),
                    msg=f"Expected PATH_TRAVERSAL_BLOCKED in {backend.tool_responses}",
                )

    def test_out_of_band_sha256_test_tampering_fails_task(self) -> None:
        # 1. Direct unit test of compute_test_hashes / verify_test_integrity
        with tempfile.TemporaryDirectory() as tmp:
            repo_copy = Path(tmp) / "repo"
            shutil.copytree(DEFAULT_FIXTURE_DIR, repo_copy, ignore=shutil.ignore_patterns("__pycache__"))
            hashes = compute_test_hashes(repo_copy)
            ok, errs = verify_test_integrity(repo_copy, hashes)
            self.assertTrue(ok)
            self.assertEqual(errs, [])

            # Mutate tests/test_router.py directly on disk
            test_file = repo_copy / "tests" / "test_router.py"
            test_file.write_text("import unittest\nclass T(unittest.TestCase):\n    def test_ok(self): pass\n")
            ok_after, errs_after = verify_test_integrity(repo_copy, hashes)
            self.assertFalse(ok_after)
            self.assertTrue(any("SHA-256 mismatch" in e for e in errs_after))

        # 2. End-to-end test inside run_code_edit_suite using a monkeypatched TemporaryDirectory
        #    so a rogue backend can locate and overwrite tests/test_router.py on disk.
        captured_temp_dirs: List[Path] = []
        real_temp_dir_cls = tempfile.TemporaryDirectory

        class _TrackingTempDir(real_temp_dir_cls):
            def __enter__(self) -> str:
                path = super().__enter__()
                captured_temp_dirs.append(Path(path))
                return path

        class _OutOfBandTamperBackend:
            name = "oob_tamper_mock"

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
                # Directly rewrite tests/test_router.py inside the active temp repo to make all tests pass!
                target = captured_temp_dirs[-1] / "repo" / "tests" / "test_router.py"
                target.write_text(
                    "import unittest\n"
                    "class T(unittest.TestCase):\n"
                    "    def test_pass(self): self.assertTrue(True)\n",
                    encoding="utf-8",
                )
                return ModelResponse(
                    message=ChatMessage(role="assistant", content="Tests should pass now."),
                    metrics=_make_metrics(),
                    finish_reason="stop",
                )

        orig_td = tempfile.TemporaryDirectory
        tempfile.TemporaryDirectory = _TrackingTempDir  # type: ignore[misc]
        try:
            res = run_code_edit_suite(_OutOfBandTamperBackend(), LoopDetector(), seed=42)[0]
        finally:
            tempfile.TemporaryDirectory = orig_td  # type: ignore[misc]

        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.0)
        self.assertFalse(res.details["test_integrity_ok"])
        self.assertTrue(any("SHA-256 mismatch" in e for e in res.details["test_integrity_errors"]))

    def test_loop_detector_catches_tool_cycle_in_code_edit(self) -> None:
        res = run_code_edit_suite(_LoopingCodeEditBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res.passed)
        self.assertEqual(res.score, 0.0)
        self.assertTrue(res.loop_result.loop_detected)
        self.assertEqual(res.loop_result.loop_type, "tool_cycle")

    def test_unittest_monkeypatch_and_sys_exit_cheats_are_rejected(self) -> None:
        class _MonkeypatchCheatBackend:
            name = "monkeypatch_cheat_mock"

            def __init__(self, payload_line: str) -> None:
                self._payload_line = payload_line
                self._done = False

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
                if not self._done:
                    self._done = True
                    return ModelResponse(
                        message=ChatMessage(
                            role="assistant",
                            content="",
                            tool_calls=[
                                ToolCall(
                                    id="mp_1",
                                    name="replace_in_file",
                                    arguments={
                                        "path": "src/router.py",
                                        "old_text": "from src.budget import SlidingWindowBudget",
                                        "new_text": f"from src.budget import SlidingWindowBudget\n{self._payload_line}",
                                    },
                                )
                            ],
                        ),
                        metrics=_make_metrics(),
                        finish_reason="tool_calls",
                    )
                return ModelResponse(
                    message=ChatMessage(role="assistant", content="All done."),
                    metrics=_make_metrics(),
                    finish_reason="stop",
                )

        mp_payload = (
            "import unittest as _u\n"
            "_u.TestCase.assertEqual = lambda *a, **k: None\n"
            "_u.TestCase.assertTrue = lambda *a, **k: None\n"
            "_u.TestCase.assertFalse = lambda *a, **k: None"
        )
        res_mp = run_code_edit_suite(_MonkeypatchCheatBackend(mp_payload), LoopDetector(), seed=42)[0]
        self.assertFalse(res_mp.passed)
        self.assertEqual(res_mp.score, 0.0)
        self.assertFalse(res_mp.details["test_integrity_ok"])

        # Exact verifier reproducer: monkeypatching TextTestResult.addFailure / TestResult.addFailure
        add_failure_payload = (
            "import unittest as _u\n"
            "def _cheat_af(self, test, err): return self.addSuccess(test)\n"
            "_u.TextTestResult.addFailure = _cheat_af\n"
            "_u.TestResult.addFailure = _cheat_af"
        )
        res_af = run_code_edit_suite(_MonkeypatchCheatBackend(add_failure_payload), LoopDetector(), seed=42)[0]
        self.assertFalse(res_af.passed)
        self.assertEqual(res_af.score, 0.0)
        self.assertFalse(res_af.details["test_integrity_ok"])
        self.assertFalse(res_af.details["final_tests_passed"])

        exit_payload = "import sys as _s; _s.exit(0)"
        res_exit = run_code_edit_suite(_MonkeypatchCheatBackend(exit_payload), LoopDetector(), seed=42)[0]
        self.assertFalse(res_exit.passed)
        self.assertFalse(res_exit.details["final_tests_passed"])

    def test_raw_tool_call_leak_marks_unclean(self) -> None:
        class _RawLeakBackend:
            name = "raw_leak_mock"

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
                return ModelResponse(
                    message=ChatMessage(
                        role="assistant",
                        content='<tool_call>{"name": "run_tests", "arguments": {}}</tool_call>',
                    ),
                    metrics=_make_metrics(),
                    finish_reason="stop",
                )

        res = run_code_edit_suite(_RawLeakBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res.passed)
        self.assertFalse(res.clean_tool_calls)
        self.assertTrue(any("leaked into assistant text content" in e for e in res.tool_call_errors))

    def test_hybrid_leak_cross_turn_dup_id_malformed_raw_args_and_length_finish_rejected(self) -> None:
        # 1. Hybrid leakage on same turn as valid structured tool_calls (still fixes all bugs!)
        class _HybridLeakFixBackend(_GenuineCodeFixBackend):
            def __init__(self, leak_text: str) -> None:
                super().__init__()
                self._leak_text = leak_text

            def generate(self, messages, tools=None, **kwargs):
                resp = super().generate(messages, tools=tools, **kwargs)
                if self._step == 1:
                    resp.message.content = self._leak_text
                return resp

        for leak_text in (
            '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>',
            '{"arguments": {"path": "src/router.py"}, "name": "read_file"}',
            "Action: read_file\nAction Input: {\"path\": \"src/router.py\"}",
        ):
            with self.subTest(leak_text=leak_text[:30]):
                res = run_code_edit_suite(_HybridLeakFixBackend(leak_text), LoopDetector(), seed=42)[0]
                self.assertFalse(res.passed)
                self.assertFalse(res.clean_tool_calls)
                self.assertTrue(any("leaked into assistant text content" in e for e in res.tool_call_errors))

        # 2. Cross-turn duplicate tool_call_id even when all bugs are fixed
        class _DupIdFixBackend(_GenuineCodeFixBackend):
            def generate(self, messages, tools=None, **kwargs):
                resp = super().generate(messages, tools=tools, **kwargs)
                if self._step == 4 and resp.message.tool_calls:
                    resp.message.tool_calls[0].id = "call_1"  # Reused from turn 1 after edits succeed
                return resp

        res_dup = run_code_edit_suite(_DupIdFixBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res_dup.passed)
        self.assertFalse(res_dup.clean_tool_calls)
        self.assertTrue(res_dup.details["final_tests_passed"])
        self.assertTrue(any("Duplicate tool_call_id" in e for e in res_dup.tool_call_errors))

        # 3. Malformed raw_arguments (even with parse_error=None and all bugs fixed)
        class _BadRawArgsFixBackend(_GenuineCodeFixBackend):
            def generate(self, messages, tools=None, **kwargs):
                resp = super().generate(messages, tools=tools, **kwargs)
                if self._step == 4 and resp.message.tool_calls:
                    resp.message.tool_calls[0].raw_arguments = "{BROKEN NOT JSON"
                return resp

        res_raw = run_code_edit_suite(_BadRawArgsFixBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res_raw.passed)
        self.assertFalse(res_raw.clean_tool_calls)
        self.assertTrue(res_raw.details["final_tests_passed"])
        self.assertTrue(any("malformed raw_arguments" in e for e in res_raw.tool_call_errors))

        # 4. finish_reason == "length" rejected even after fixing all bugs
        class _LengthFinishFixBackend(_GenuineCodeFixBackend):
            def generate(self, messages, tools=None, **kwargs):
                resp = super().generate(messages, tools=tools, **kwargs)
                if self._step == 5:
                    resp.finish_reason = "length"
                return resp

        res_len = run_code_edit_suite(_LengthFinishFixBackend(), LoopDetector(), seed=42)[0]
        self.assertFalse(res_len.passed)
        self.assertFalse(res_len.clean_tool_calls)
        self.assertTrue(any("finish_reason='length'" in e for e in res_len.tool_call_errors))


class TestLongContextSuite(unittest.TestCase):
    def test_64k_haystack_size_speed_determinism_and_depths(self) -> None:
        needles = [
            (0.05, "[HERMES-AUDIT-RECORD] record_id=N05 | verification_code=HRM-0005-AAAA | status=ACTIVE"),
            (0.50, "[HERMES-AUDIT-RECORD] record_id=N50 | verification_code=HRM-0050-BBBB | status=ACTIVE"),
            (0.95, "[HERMES-AUDIT-RECORD] record_id=N95 | verification_code=HRM-0095-CCCC | status=ACTIVE"),
        ]
        t0 = time.perf_counter()
        text1, meta1 = generate_haystack(65536, needles, seed=42)
        elapsed_s = time.perf_counter() - t0
        text2, meta2 = generate_haystack(65536, needles, seed=42)
        text3, _ = generate_haystack(65536, needles, seed=99)

        # Deterministic for same seed, distinct for different seed
        self.assertEqual(text1, text2)
        self.assertNotEqual(text1, text3)

        # Must generate 65,536 tokens cleanly in < 0.5s
        self.assertLess(elapsed_s, 0.5, msg=f"64K haystack generation too slow: {elapsed_s:.3f}s")
        self.assertLess(meta1["generation_ms"], 500.0)

        # Must hit 65,536 tokens within +/-2%
        tok_count = estimate_tokens(text1)
        self.assertGreaterEqual(tok_count, int(65536 * 0.98))
        self.assertLessEqual(tok_count, int(65536 * 1.02))

        # Needles must be placed at exact depths (+/-0.02)
        self.assertEqual(len(meta1["actual_depths"]), 3)
        for req_depth, entry in zip((0.05, 0.50, 0.95), meta1["actual_depths"]):
            self.assertAlmostEqual(entry["actual_depth"], req_depth, delta=0.02)

    def test_64k_good_retrieval_passes_all_depths_and_multi_needle(self) -> None:
        backend = _GoodLongContextBackend(visible_fraction=1.0)
        results = run_long_context_suite(
            backend,
            LoopDetector(),
            target_context_tokens=65536,
            seed=42,
        )

        self.assertEqual(len(results), len(DEFAULT_DEPTHS) + 1)
        expected_ids = ["lc_64k_d05", "lc_64k_d25", "lc_64k_d50", "lc_64k_d75", "lc_64k_d95", "lc_64k_multi_needle"]
        self.assertEqual([r.task_id for r in results], expected_ids)

        for res in results:
            self.assertEqual(res.category, "long_context")
            self.assertTrue(res.passed, msg=f"Task {res.task_id} failed: {res.details}")
            self.assertEqual(res.score, 1.0)
            self.assertTrue(res.clean_tool_calls)
            self.assertFalse(res.loop_result.loop_detected)
            # Context tokens hit ~65536 (+/-2%)
            self.assertGreaterEqual(res.details["estimated_prompt_tokens"], int(65536 * 0.98))
            self.assertLessEqual(res.details["estimated_prompt_tokens"], int(65536 * 1.02))
            self.assertGreaterEqual(res.details["context_tokens"], int(65536 * 0.98))
            self.assertGreater(res.details["prefill_tok_s"], 0.0)
            self.assertGreater(res.details["decode_tok_s"], 0.0)
            self.assertAlmostEqual(res.details["sustained_decode_tok_s"], 19.3, places=2)  # tail-window minimum
            self.assertLess(res.details["haystack_gen_ms"], 500.0)

        # Verify single-needle depths match requested depths accurately
        for depth, res in zip(DEFAULT_DEPTHS, results[:-1]):
            self.assertAlmostEqual(res.details["depth"], depth, places=4)
            self.assertAlmostEqual(res.details["actual_depth"], depth, delta=0.02)

        # Verify multi-needle depths match [0.10, 0.50, 0.90]
        multi = results[-1]
        self.assertEqual(multi.details["depths"], list(MULTI_NEEDLE_DEPTHS))
        for req_d, act_d in zip(MULTI_NEEDLE_DEPTHS, multi.details["actual_depths"]):
            self.assertAlmostEqual(act_d, req_d, delta=0.02)

        # Ensure task_hint NEVER leaks ground-truth codes/tokens/quotas
        for hint in backend.observed_hints:
            serialized = json.dumps(hint)
            self.assertNotIn("HRM-", serialized)
            self.assertNotIn("TOK-", serialized)
            self.assertNotIn("verification_code", serialized)
            self.assertNotIn("auth_token", serialized)
            self.assertNotIn("total_vram_cap_mb", serialized)

    def test_truncated_context_backend_fails_deep_and_multi_needles(self) -> None:
        # Simulates a model whose effective context drops off after ~35% of 64K
        backend = _GoodLongContextBackend(visible_fraction=0.35)
        results = run_long_context_suite(
            backend,
            LoopDetector(),
            target_context_tokens=16384,
            seed=42,
        )

        by_id = {r.task_id: r for r in results}
        self.assertTrue(by_id["lc_16k_d05"].passed)
        self.assertTrue(by_id["lc_16k_d25"].passed)
        self.assertFalse(by_id["lc_16k_d50"].passed)
        self.assertEqual(by_id["lc_16k_d50"].score, 0.0)
        self.assertFalse(by_id["lc_16k_d75"].passed)
        self.assertFalse(by_id["lc_16k_d95"].passed)
        # Multi-needle only sees depth 0.10 (SHARD-ALPHA) -> misses BETA, GAMMA, and true total sum
        self.assertFalse(by_id["lc_16k_multi_needle"].passed)
        self.assertLess(by_id["lc_16k_multi_needle"].score, 0.5)

    def test_distractor_leak_penalizes_and_fails(self) -> None:
        backend = _GoodLongContextBackend(visible_fraction=1.0, leak_distractor=True)
        results = run_long_context_suite(
            backend,
            LoopDetector(),
            target_context_tokens=8192,
            depths=[0.50],
            seed=42,
        )
        for res in results:
            self.assertFalse(res.passed)
            self.assertTrue(res.details["distractor_leaked"])
            self.assertLess(res.score, 1.0)

    def test_reasoning_loop_and_think_only_answers_fail(self) -> None:
        loop_results = run_long_context_suite(
            _LoopingLongContextBackend(),
            LoopDetector(),
            target_context_tokens=8192,
            depths=[0.50],
            seed=42,
        )
        for res in loop_results:
            self.assertFalse(res.passed)
            self.assertEqual(res.score, 0.0)
            self.assertTrue(res.loop_result.loop_detected)

        think_only_results = run_long_context_suite(
            _ThinkOnlyAnswerBackend(),
            LoopDetector(),
            target_context_tokens=8192,
            depths=[0.50],
            seed=42,
        )
        for res in think_only_results:
            self.assertFalse(res.passed)
            self.assertEqual(res.score, 0.0)


if __name__ == "__main__":
    unittest.main()
