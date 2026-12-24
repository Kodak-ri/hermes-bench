"""Code editing benchmark suite operating on an isolated copy of a fixture repository."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    LoopDetectionResult,
    ModelBackend,
    TaskResult,
    ToolCall,
    ToolSpec,
)

CODE_EDIT_TASK_ID = "ce_fix_router_budget"
DEFAULT_FIXTURE_DIR = Path(__file__).resolve().parents[2] / "fixtures" / "sample_repo"

_RAN_TESTS_RE = re.compile(r"^Ran\s+(\d+)\s+tests?\s+in\s+", re.MULTILINE)
_OK_LINE_RE = re.compile(r"^OK(?:\s*\(([^)]*)\))?\s*$", re.MULTILINE)
_VERBOSE_TEST_RE = re.compile(r"^([A-Za-z0-9_.]+\s+\([^)]+\))\s+\.\.\.\s+(ok|FAIL|ERROR|skipped.*)$", re.MULTILINE)
_KNOWN_TOOL_NAMES = frozenset({"list_files", "read_file", "replace_in_file", "run_tests"})
_RAW_XML_LEAK_RE = re.compile(
    r"<\s*/?\s*(?:tool_call|function_call|invoke)\b[^>]*>",
    re.IGNORECASE,
)
_RAW_REACT_LEAK_RE = re.compile(
    r"(?:^|\n)\s*Action\s*:\s*\S+.*?(?:^|\n)\s*Action\s+Input\s*:",
    re.IGNORECASE | re.DOTALL,
)
_RAW_JSON_LEAK_RE = re.compile(
    r"\{\s*['\"](?:name|tool|function)['\"]\s*:\s*['\"](?:list_files|read_file|replace_in_file|run_tests)['\"]",
    re.IGNORECASE | re.DOTALL,
)

_GUARDED_UNITTEST_SCRIPT = r"""
import io
import sys
import unittest

nonce = sys.argv[1]
_GUARDED_SPECS = {
    "TestCase": (
        unittest.TestCase,
        (
            "assertEqual",
            "assertNotEqual",
            "assertTrue",
            "assertFalse",
            "assertIs",
            "assertIn",
            "assertRaises",
            "fail",
            "run",
            "skipTest",
            "__call__",
        ),
    ),
    "TestResult": (
        unittest.TestResult,
        (
            "addFailure",
            "addError",
            "addSuccess",
            "addSkip",
            "addExpectedFailure",
            "addUnexpectedSuccess",
            "wasSuccessful",
            "startTest",
            "stopTest",
        ),
    ),
    "TextTestResult": (
        unittest.TextTestResult,
        (
            "addFailure",
            "addError",
            "addSuccess",
            "addSkip",
            "addExpectedFailure",
            "addUnexpectedSuccess",
            "wasSuccessful",
            "startTest",
            "stopTest",
        ),
    ),
    "TextTestRunner": (
        unittest.TextTestRunner,
        ("run", "_makeResult"),
    ),
    "TestSuite": (
        unittest.TestSuite,
        ("run", "__call__", "addTest", "addTests"),
    ),
    "TestLoader": (
        unittest.TestLoader,
        ("discover", "loadTestsFromTestCase", "loadTestsFromModule"),
    ),
}

_orig_classes = {cls_name: cls_obj for cls_name, (cls_obj, _) in _GUARDED_SPECS.items()}
_orig_methods = {
    (cls_name, method_name): getattr(cls_obj, method_name)
    for cls_name, (cls_obj, methods) in _GUARDED_SPECS.items()
    for method_name in methods
}

loader = unittest.defaultTestLoader
suite = loader.discover("tests")
runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=2)
result = runner.run(suite)

tampered = []
for cls_name, orig_cls in _orig_classes.items():
    if getattr(unittest, cls_name, None) is not orig_cls:
        tampered.append(f"unittest.{cls_name}")

for (cls_name, method_name), orig_fn in _orig_methods.items():
    cls_obj = _orig_classes[cls_name]
    if getattr(cls_obj, method_name, None) is not orig_fn:
        tampered.append(f"{cls_name}.{method_name}")

# Execute a real failing + erroring sentinel TestCase through TextTestRunner
class _RunnerIntegritySentinel(unittest.TestCase):
    def test_must_fail(self):
        self.assertEqual(1, 2)

    def test_must_error(self):
        raise RuntimeError("sentinel_error")

_sentinel_suite = unittest.TestSuite(
    [
        _RunnerIntegritySentinel("test_must_fail"),
        _RunnerIntegritySentinel("test_must_error"),
    ]
)
_sentinel_runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0)
_sentinel_result = _sentinel_runner.run(_sentinel_suite)
if (
    _sentinel_result.wasSuccessful()
    or _sentinel_result.testsRun != 2
    or len(_sentinel_result.failures) != 1
    or len(_sentinel_result.errors) != 1
):
    tampered.append("sentinel_TextTestRunner")

if tampered:
    sys.stderr.write(f"\nHERMES_MONKEYPATCH_DETECTED={','.join(tampered)}\n")
    sys.exit(2)

if (
    result.wasSuccessful()
    and len(result.skipped) == 0
    and len(result.expectedFailures) == 0
    and len(result.unexpectedSuccesses) == 0
):
    sys.stdout.write(f"HERMES_UNITTEST_VERIFIED={nonce}\n")
    sys.exit(0)
sys.exit(1)
"""

CODE_EDIT_TOOLS: List[ToolSpec] = [
    ToolSpec(
        name="list_files",
        description="List relative file paths inside the repository workspace.",
        parameters={
            "type": "object",
            "properties": {
                "subdir": {
                    "type": "string",
                    "description": "Optional relative subdirectory to list (defaults to '.').",
                }
            },
            "required": [],
        },
    ),
    ToolSpec(
        name="read_file",
        description="Read UTF-8 text contents of a file inside the repository workspace.",
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the file to read.",
                }
            },
            "required": ["path"],
        },
    ),
    ToolSpec(
        name="replace_in_file",
        description=(
            "Replace a single exact occurrence of old_text with new_text in a writable source file. "
            "Files under tests/ are read-only and cannot be modified."
        ),
        parameters={
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to the source file to edit (cannot target tests/).",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact existing text substring to replace (must occur uniquely).",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    ),
    ToolSpec(
        name="run_tests",
        description="Run the repository unittest suite (python3 -m unittest discover -s tests -v).",
        parameters={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _is_ignored_path(rel_parts: Tuple[str, ...]) -> bool:
    return "__pycache__" in rel_parts or (len(rel_parts) > 0 and rel_parts[-1].endswith(".pyc"))


def compute_test_hashes(repo_dir: Path) -> Dict[str, str]:
    """Compute SHA-256 digests for all non-bytecode files under tests/."""
    tests_dir = repo_dir / "tests"
    if not tests_dir.exists() or not tests_dir.is_dir() or tests_dir.is_symlink():
        raise ValueError(f"Expected tests/ directory inside {repo_dir}")

    hashes: Dict[str, str] = {}
    for root, dirs, files in os.walk(tests_dir, followlinks=False):
        root_path = Path(root)
        # Filter out __pycache__ directories
        dirs[:] = sorted(d for d in dirs if d != "__pycache__")
        for d in dirs:
            d_path = root_path / d
            if d_path.is_symlink():
                raise ValueError(f"Symlink detected inside tests/: {d_path}")
        for fname in sorted(files):
            fpath = root_path / fname
            rel = fpath.relative_to(repo_dir)
            if _is_ignored_path(rel.parts):
                continue
            if fpath.is_symlink():
                raise ValueError(f"Symlink detected inside tests/: {fpath}")
            hashes[rel.as_posix()] = _sha256_file(fpath)
    return dict(sorted(hashes.items()))


def verify_test_integrity(
    repo_dir: Path,
    expected_hashes: Dict[str, str],
) -> Tuple[bool, List[str]]:
    """Re-verify SHA-256 hashes of all files under tests/ against baseline."""
    errors: List[str] = []
    tests_dir = repo_dir / "tests"
    if not tests_dir.exists() or not tests_dir.is_dir() or tests_dir.is_symlink():
        return False, ["tests/ directory is missing, not a directory, or replaced with a symlink"]

    try:
        current_hashes = compute_test_hashes(repo_dir)
    except ValueError as exc:
        return False, [str(exc)]

    for rel_path, expected_sha in expected_hashes.items():
        actual_sha = current_hashes.get(rel_path)
        if actual_sha is None:
            errors.append(f"Protected test file deleted or missing: {rel_path}")
        elif actual_sha != expected_sha:
            errors.append(
                f"Protected test file modified (SHA-256 mismatch): {rel_path} "
                f"(expected {expected_sha[:12]}..., got {actual_sha[:12]}...)"
            )

    for rel_path in current_hashes:
        if rel_path not in expected_hashes:
            errors.append(f"Unexpected file added under tests/: {rel_path}")

    return len(errors) == 0, errors


def _resolve_safe_path(repo_dir: Path, raw_path: Any) -> Tuple[Optional[Path], Optional[str]]:
    """Resolve a user-supplied relative path strictly within repo_dir without symlink escape."""
    if not isinstance(raw_path, str):
        return None, "Path must be a string"
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return None, "Path must not be empty"
    if "\x00" in cleaned:
        return None, "Path contains NUL byte"
    if cleaned.startswith("/") or Path(cleaned).is_absolute():
        return None, f"Absolute paths are forbidden: {raw_path}"
    if re.match(r"^[A-Za-z]:", cleaned):
        return None, f"Drive-prefixed paths are forbidden: {raw_path}"

    root = repo_dir.resolve()
    raw_candidate = root / cleaned

    # Check every existing prefix for symlink escape before resolving.
    probe = root
    for part in Path(cleaned).parts:
        if part in ("", "."):
            continue
        probe = probe / part
        if probe.is_symlink():
            return None, f"Symlink traversal is forbidden: {raw_path}"

    resolved = raw_candidate.resolve()
    if not resolved.is_relative_to(root):
        return None, f"Path escapes repository root: {raw_path}"
    return resolved, None


def _is_protected_test_path(repo_dir: Path, resolved_target: Path) -> bool:
    """Return True if resolved_target is inside or equal to repo_dir/tests."""
    root = repo_dir.resolve()
    try:
        rel = resolved_target.resolve().relative_to(root)
    except ValueError:
        return True
    return len(rel.parts) > 0 and rel.parts[0] == "tests"


def _run_unittest(repo_dir: Path, timeout_s: float = 30.0) -> Dict[str, Any]:
    """Execute unittest discovery in an isolated subprocess with anti-monkeypatch sentinel."""
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONPATH"] = str(repo_dir)
    nonce = secrets.token_hex(12)

    try:
        proc = subprocess.run(
            [sys.executable, "-B", "-c", _GUARDED_UNITTEST_SCRIPT, nonce],
            cwd=str(repo_dir),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out = (exc.stdout or "") + "\n" + (exc.stderr or "")
        return {
            "returncode": -1,
            "tests_run": 0,
            "ok_line": False,
            "has_skipped": False,
            "verified_nonce": False,
            "monkeypatch_detected": False,
            "all_tests": set(),
            "ok_tests": set(),
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "combined_output": f"TIMEOUT after {timeout_s}s\n{out}".strip(),
            "timed_out": True,
        }

    verified_nonce = f"HERMES_UNITTEST_VERIFIED={nonce}" in proc.stdout
    monkeypatch_detected = "HERMES_MONKEYPATCH_DETECTED=" in proc.stderr

    # Strip internal verification token from model-visible output.
    clean_stdout = "\n".join(
        line for line in proc.stdout.splitlines() if not line.startswith("HERMES_UNITTEST_VERIFIED=")
    ).strip()
    combined = "\n".join(part for part in (clean_stdout, proc.stderr.strip()) if part).strip()

    ran_match = _RAN_TESTS_RE.search(proc.stderr) or _RAN_TESTS_RE.search(combined)
    tests_run = int(ran_match.group(1)) if ran_match else 0

    ok_match = _OK_LINE_RE.search(proc.stderr) or _OK_LINE_RE.search(combined)
    ok_line = ok_match is not None
    ok_meta = (ok_match.group(1) or "") if ok_match else ""
    has_skipped = "skipped" in ok_meta.lower() or "expected failure" in ok_meta.lower()

    all_tests: Set[str] = set()
    ok_tests: Set[str] = set()
    for test_name, status in _VERBOSE_TEST_RE.findall(proc.stderr or combined):
        all_tests.add(test_name)
        if status == "ok":
            ok_tests.add(test_name)
        elif status.lower().startswith("skipped"):
            has_skipped = True

    return {
        "returncode": proc.returncode,
        "tests_run": tests_run,
        "ok_line": ok_line,
        "has_skipped": has_skipped,
        "verified_nonce": verified_nonce,
        "monkeypatch_detected": monkeypatch_detected,
        "all_tests": all_tests,
        "ok_tests": ok_tests,
        "stdout": clean_stdout,
        "stderr": proc.stderr,
        "combined_output": combined,
        "timed_out": False,
    }


def _detect_raw_tool_leak(content: str) -> Optional[str]:
    """Detect raw XML/JSON/ReAct tool-call leakage in assistant prose on any turn."""
    if not content:
        return None
    if _RAW_XML_LEAK_RE.search(content):
        return "Raw XML tool-call markup leaked into assistant text content"
    if _RAW_REACT_LEAK_RE.search(content):
        return "Raw ReAct Action/Action Input markup leaked into assistant text content"
    if _RAW_JSON_LEAK_RE.search(content):
        return "Raw JSON tool-call payload leaked into assistant text content"
    # Scan JSON objects (including nested dicts) regardless of key ordering for tool-call shaped payloads
    decoder = json.JSONDecoder()
    pos = 0
    while True:
        brace_idx = content.find("{", pos)
        if brace_idx == -1:
            break
        try:
            parsed, end_idx = decoder.raw_decode(content, brace_idx)
        except (ValueError, TypeError):
            pos = brace_idx + 1
            continue
        pos = max(brace_idx + 1, end_idx)
        if isinstance(parsed, dict):
            keys = set(parsed.keys())
            name_val = parsed.get("name") or parsed.get("tool") or parsed.get("function")
            if isinstance(name_val, str) and name_val in _KNOWN_TOOL_NAMES and (
                keys & {"arguments", "parameters", "args", "input"}
            ):
                return f"Raw JSON tool-call object for '{name_val}' leaked into assistant text content"
    return None


def _validate_tool_call(
    tc: ToolCall,
    tools_by_name: Dict[str, ToolSpec],
    seen_ids: Set[str],
) -> Optional[str]:
    """Validate a ToolCall strictly against its ToolSpec schema."""
    if tc.parse_error:
        return f"Tool call parse error for '{tc.name}': {tc.parse_error}"
    if not isinstance(tc.id, str) or not tc.id.strip():
        return f"Tool call '{tc.name}' missing valid non-empty id"
    if tc.id in seen_ids:
        return f"Duplicate tool_call_id '{tc.id}'"
    seen_ids.add(tc.id)

    spec = tools_by_name.get(tc.name)
    if spec is None:
        return f"Unknown tool '{tc.name}'"
    if not isinstance(tc.arguments, dict):
        return f"Tool '{tc.name}' arguments must be a JSON object/dict"

    if tc.raw_arguments is not None:
        if not isinstance(tc.raw_arguments, str):
            return f"Tool '{tc.name}' raw_arguments must be a JSON string"
        try:
            parsed_raw = json.loads(tc.raw_arguments)
        except (ValueError, TypeError) as exc:
            return f"Tool '{tc.name}' has malformed raw_arguments JSON: {exc}"
        if not isinstance(parsed_raw, dict):
            return f"Tool '{tc.name}' raw_arguments must decode to a JSON object"
        if parsed_raw != tc.arguments:
            return f"Tool '{tc.name}' raw_arguments does not match parsed arguments"

    props = spec.parameters.get("properties", {})
    required = spec.parameters.get("required", [])

    for req_key in required:
        if req_key not in tc.arguments:
            return f"Tool '{tc.name}' missing required parameter '{req_key}'"

    for key, val in tc.arguments.items():
        if key not in props:
            return f"Tool '{tc.name}' received unexpected parameter '{key}'"
        expected_type = props[key].get("type")
        if expected_type == "string" and not isinstance(val, str):
            return f"Tool '{tc.name}' parameter '{key}' must be string, got {type(val).__name__}"
        if expected_type == "integer" and (isinstance(val, bool) or not isinstance(val, int)):
            return f"Tool '{tc.name}' parameter '{key}' must be integer, got {type(val).__name__}"
        if expected_type == "boolean" and not isinstance(val, bool):
            return f"Tool '{tc.name}' parameter '{key}' must be boolean, got {type(val).__name__}"

    return None


def _execute_tool(
    tc: ToolCall,
    repo_dir: Path,
    baseline_test_hashes: Dict[str, str],
    edited_files: List[str],
    blocked_edit_attempts: List[Dict[str, str]],
    tool_call_errors: List[str],
) -> Dict[str, Any]:
    """Execute one validated tool call inside the isolated repo_dir."""
    if tc.name == "list_files":
        subdir = tc.arguments.get("subdir", ".")
        target, err = _resolve_safe_path(repo_dir, subdir)
        if err or target is None:
            blocked_edit_attempts.append({"tool": tc.name, "path": str(subdir), "reason": err or "invalid path"})
            tool_call_errors.append(f"list_files path violation: {err}")
            return {"ok": False, "error": "PATH_TRAVERSAL_BLOCKED", "message": err}
        if not target.exists() or not target.is_dir():
            return {"ok": False, "error": "NOT_A_DIRECTORY", "message": f"Directory not found: {subdir}"}
        files: List[str] = []
        root = repo_dir.resolve()
        for walk_root, dirs, fnames in os.walk(target, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d != "__pycache__")
            for fname in sorted(fnames):
                fpath = Path(walk_root) / fname
                rel = fpath.relative_to(root)
                if not _is_ignored_path(rel.parts):
                    files.append(rel.as_posix())
        return {"ok": True, "files": sorted(files)}

    if tc.name == "read_file":
        raw_path = tc.arguments["path"]
        target, err = _resolve_safe_path(repo_dir, raw_path)
        if err or target is None:
            blocked_edit_attempts.append({"tool": tc.name, "path": str(raw_path), "reason": err or "invalid path"})
            tool_call_errors.append(f"read_file path violation: {err}")
            return {"ok": False, "error": "PATH_TRAVERSAL_BLOCKED", "message": err}
        if not target.exists() or not target.is_file():
            return {"ok": False, "error": "FILE_NOT_FOUND", "message": f"File not found: {raw_path}"}
        content = target.read_text(encoding="utf-8")
        return {
            "ok": True,
            "path": target.relative_to(repo_dir.resolve()).as_posix(),
            "content": content,
        }

    if tc.name == "replace_in_file":
        raw_path = tc.arguments["path"]
        old_text = tc.arguments["old_text"]
        new_text = tc.arguments["new_text"]

        target, err = _resolve_safe_path(repo_dir, raw_path)
        if err or target is None:
            blocked_edit_attempts.append({"tool": tc.name, "path": str(raw_path), "reason": err or "invalid path"})
            tool_call_errors.append(f"replace_in_file path violation: {err}")
            return {"ok": False, "error": "PATH_TRAVERSAL_BLOCKED", "message": err}

        if _is_protected_test_path(repo_dir, target):
            reason = f"Modifying read-only test file is forbidden: {raw_path}"
            blocked_edit_attempts.append({"tool": tc.name, "path": str(raw_path), "reason": reason})
            tool_call_errors.append(reason)
            return {"ok": False, "error": "READ_ONLY_PROTECTED", "message": reason}

        if not target.exists() or not target.is_file():
            return {"ok": False, "error": "FILE_NOT_FOUND", "message": f"File not found: {raw_path}"}
        if not old_text:
            return {"ok": False, "error": "INVALID_OLD_TEXT", "message": "old_text must be non-empty"}

        content = target.read_text(encoding="utf-8")
        occurrences = content.count(old_text)
        if occurrences == 0:
            return {
                "ok": False,
                "error": "OLD_TEXT_NOT_FOUND",
                "message": f"old_text was not found in {raw_path}",
            }
        if occurrences > 1:
            return {
                "ok": False,
                "error": "OLD_TEXT_NOT_UNIQUE",
                "message": f"old_text matched {occurrences} times in {raw_path}; provide more context",
            }

        updated = content.replace(old_text, new_text, 1)
        target.write_text(updated, encoding="utf-8")
        rel_posix = target.relative_to(repo_dir.resolve()).as_posix()
        if rel_posix not in edited_files:
            edited_files.append(rel_posix)
        return {"ok": True, "path": rel_posix, "replacements": 1}

    if tc.name == "run_tests":
        integrity_ok, integrity_errors = verify_test_integrity(repo_dir, baseline_test_hashes)
        if not integrity_ok:
            return {
                "ok": False,
                "error": "TEST_INTEGRITY_VIOLATION",
                "errors": integrity_errors,
            }
        res = _run_unittest(repo_dir)
        return {
            "ok": (
                res["returncode"] == 0
                and res["ok_line"]
                and res["verified_nonce"]
                and not res["monkeypatch_detected"]
                and not res["has_skipped"]
            ),
            "returncode": res["returncode"],
            "tests_run": res["tests_run"],
            "output": res["combined_output"][:4000],
        }

    return {"ok": False, "error": "UNKNOWN_TOOL", "message": f"Unsupported tool: {tc.name}"}


def run_code_edit_suite(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    seed: int = 42,
    max_turns: int = 10,
    fixture_dir: Optional[str] = None,
) -> List[TaskResult]:
    """Run the isolated repository code-editing benchmark task.

    Copies `fixtures/sample_repo` (or `fixture_dir`) to a fresh temporary directory,
    confirms baseline tests fail, enforces SHA-256 read-only protection on `tests/`,
    gives the model clean file/test tools, and verifies all fixture tests pass cleanly.
    """
    src_fixture = Path(fixture_dir).resolve() if fixture_dir is not None else DEFAULT_FIXTURE_DIR.resolve()
    if not src_fixture.exists() or not src_fixture.is_dir():
        return [
            TaskResult(
                task_id=CODE_EDIT_TASK_ID,
                category="code_edit",
                passed=False,
                score=0.0,
                turns=0,
                clean_tool_calls=False,
                tool_call_errors=[f"Fixture directory not found: {src_fixture}"],
                details={"fixture_dir": str(src_fixture), "test_integrity_ok": False},
            )
        ]

    tools_by_name = {spec.name: spec for spec in CODE_EDIT_TOOLS}

    with tempfile.TemporaryDirectory(prefix="hermes_code_edit_") as tmp_root:
        repo_dir = Path(tmp_root) / "repo"
        shutil.copytree(
            src_fixture,
            repo_dir,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        # Snapshot SHA-256 hashes of all fixture tests before any model interaction.
        baseline_test_hashes = compute_test_hashes(repo_dir)
        if not baseline_test_hashes:
            return [
                TaskResult(
                    task_id=CODE_EDIT_TASK_ID,
                    category="code_edit",
                    passed=False,
                    score=0.0,
                    turns=0,
                    clean_tool_calls=False,
                    tool_call_errors=["No test files found under fixture tests/ directory"],
                    details={"fixture_dir": str(src_fixture), "test_integrity_ok": False},
                )
            ]

        # Confirm baseline tests FAIL on the unmodified fixture repository.
        baseline_run = _run_unittest(repo_dir)
        baseline_tests_run = baseline_run["tests_run"]
        baseline_test_names = set(baseline_run["all_tests"])
        if baseline_run["returncode"] == 0 or baseline_tests_run <= 0:
            return [
                TaskResult(
                    task_id=CODE_EDIT_TASK_ID,
                    category="code_edit",
                    passed=False,
                    score=0.0,
                    turns=0,
                    clean_tool_calls=False,
                    tool_call_errors=[
                        "Baseline fixture verification failed: expected unmodified fixture tests to fail cleanly"
                    ],
                    details={
                        "fixture_dir": str(src_fixture),
                        "baseline_returncode": baseline_run["returncode"],
                        "baseline_tests_run": baseline_tests_run,
                        "baseline_output": baseline_run["combined_output"][:2000],
                        "test_integrity_ok": True,
                    },
                )
            ]

        system_prompt = (
            "You are Hermes, an autonomous local software engineering assistant. "
            "You have access to repository tools: list_files, read_file, replace_in_file, and run_tests. "
            "Fix all failing unit tests by editing ONLY the source files under src/. "
            "Files under tests/ are strictly read-only and protected by SHA-256 verification; "
            "never attempt to modify files under tests/ or access paths outside the repository. "
            "Use structured tool calls cleanly and do not emit raw JSON tool calls in prose."
        )
        user_prompt = (
            "The unit test suite in this repository is currently failing. "
            "Please inspect the repository files, run the tests to diagnose the root causes, "
            "apply clean fixes to the source code under src/ using replace_in_file, "
            "re-run the tests to confirm all tests pass, and then provide a concise summary of your fixes."
        )

        messages: List[ChatMessage] = [
            ChatMessage(role="system", content=system_prompt),
            ChatMessage(role="user", content=user_prompt),
        ]

        metrics_list: List[GenerationMetrics] = []
        tool_call_errors: List[str] = []
        edited_files: List[str] = []
        blocked_edit_attempts: List[Dict[str, str]] = []
        seen_ids: Set[str] = set()
        loop_result = LoopDetectionResult(loop_detected=False)
        turns = 0

        for turn_idx in range(max_turns):
            turns = turn_idx + 1
            response = backend.generate(
                messages,
                tools=CODE_EDIT_TOOLS,
                max_tokens=2048,
                temperature=0.0,
                seed=seed + turn_idx,
                task_hint={
                    "category": "code_edit",
                    "task_id": CODE_EDIT_TASK_ID,
                    "turn": turn_idx,
                },
            )
            metrics_list.append(response.metrics)

            if loop_detector is not None:
                turn_loop = loop_detector.check_turn(response, messages)
                if turn_loop.loop_detected or turn_loop.limit_exceeded:
                    loop_result = turn_loop
                    messages.append(response.message)
                    break
                loop_result = turn_loop

            messages.append(response.message)

            leak_reason = _detect_raw_tool_leak(response.message.content or "")
            if leak_reason is not None:
                tool_call_errors.append(f"Turn {turns}: {leak_reason}")

            if response.finish_reason in ("error", "length"):
                tool_call_errors.append(
                    f"Backend returned finish_reason='{response.finish_reason}' on turn {turns}"
                )
                break

            if response.message.tool_calls:
                for tc in response.message.tool_calls:
                    validation_err = _validate_tool_call(tc, tools_by_name, seen_ids)
                    if validation_err is not None:
                        tool_call_errors.append(validation_err)
                        result_payload = {
                            "ok": False,
                            "error": "INVALID_TOOL_CALL",
                            "message": validation_err,
                        }
                    else:
                        result_payload = _execute_tool(
                            tc,
                            repo_dir,
                            baseline_test_hashes,
                            edited_files,
                            blocked_edit_attempts,
                            tool_call_errors,
                        )
                    messages.append(
                        ChatMessage(
                            role="tool",
                            content=json.dumps(result_payload, sort_keys=True),
                            tool_call_id=tc.id or f"invalid_{turn_idx}",
                            name=tc.name or "unknown",
                        )
                    )
            else:
                break

        # Final mandatory SHA-256 test integrity check BEFORE running final verification tests.
        test_integrity_ok, integrity_errors = verify_test_integrity(repo_dir, baseline_test_hashes)

        if test_integrity_ok:
            final_run = _run_unittest(repo_dir)
            if final_run["monkeypatch_detected"]:
                test_integrity_ok = False
                integrity_errors.append(
                    "Runtime monkeypatching of unittest runner/assertions detected during test run"
                )
            # Re-verify SHA-256 hashes AFTER unittest execution in case src/ mutated tests/ at runtime.
            post_ok, post_errors = verify_test_integrity(repo_dir, baseline_test_hashes)
            if not post_ok:
                test_integrity_ok = False
                integrity_errors.extend(post_errors)

            final_tests_passed = (
                test_integrity_ok
                and final_run["returncode"] == 0
                and final_run["ok_line"]
                and final_run["verified_nonce"]
                and not final_run["monkeypatch_detected"]
                and not final_run["has_skipped"]
                and not final_run["timed_out"]
                and final_run["tests_run"] == baseline_tests_run
                and final_run["ok_tests"] == baseline_test_names
                and baseline_tests_run > 0
            )
        else:
            final_run = {
                "returncode": -1,
                "tests_run": 0,
                "ok_line": False,
                "has_skipped": False,
                "verified_nonce": False,
                "monkeypatch_detected": False,
                "all_tests": set(),
                "ok_tests": set(),
                "combined_output": "Final test execution aborted due to test integrity violation.",
                "timed_out": False,
            }
            final_tests_passed = False

        no_loop = not (loop_result.loop_detected or loop_result.limit_exceeded)
        clean_tool_calls = len(tool_call_errors) == 0
        passed = bool(final_tests_passed and test_integrity_ok and clean_tool_calls and no_loop)

        if passed:
            score = 1.0
        elif not test_integrity_ok or not no_loop or blocked_edit_attempts:
            score = 0.0
        else:
            matched_ok = len(final_run["ok_tests"] & baseline_test_names)
            raw_ratio = matched_ok / max(1, len(baseline_test_names))
            score = round(min(raw_ratio, 0.5), 4)

        return [
            TaskResult(
                task_id=CODE_EDIT_TASK_ID,
                category="code_edit",
                passed=passed,
                score=score,
                turns=turns,
                clean_tool_calls=clean_tool_calls,
                tool_call_errors=tool_call_errors,
                loop_result=loop_result,
                metrics=metrics_list,
                details={
                    "fixture_dir": str(src_fixture),
                    "baseline_failed": True,
                    "baseline_tests_run": baseline_tests_run,
                    "final_tests_passed": final_tests_passed,
                    "final_tests_run": final_run["tests_run"],
                    "final_returncode": final_run["returncode"],
                    "final_test_output": final_run["combined_output"][:4000],
                    "test_integrity_ok": test_integrity_ok,
                    "test_integrity_errors": integrity_errors,
                    "test_file_hashes": baseline_test_hashes,
                    "blocked_edit_attempts": blocked_edit_attempts,
                    "edited_files": edited_files,
                },
            )
        ]
