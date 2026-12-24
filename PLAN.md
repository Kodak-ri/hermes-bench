# Hermes Local LLM Benchmark Suite — Master Plan & Interface Contracts

## Goal
Build a reproducible, zero-closed-runtime, zero-model-download benchmark suite (`hermes_bench`) in pure Python 3.12 stdlib to evaluate local LLMs as the brain of the **Hermes** agent targeting:
- **Context window:** `65536` tokens (64K)
- **Hardware target:** NVIDIA RTX 3060 Ti (`8192` MB VRAM) + `16384` MB system RAM
- **Git branch:** `feat/hermes-local-benchmark`

## Deliverables & Worker Ownership (Strict Non-Overlapping Files)

> **CRITICAL RULE FOR ALL WORKERS:** Edit ONLY the files you own. Do NOT run `git commit`, `git checkout`, or `git stash` while other workers are active in the shared working tree (the coordinator handles git commits after verification). Use pure Python 3.12 standard library only (no `pip install`, no external packages, no downloading models, no closed runtimes).

| Worker | Owns | Deliverables |
|---|---|---|
| `runner-metrics` | `pyproject.toml`, `hermes_bench/__init__.py`, `hermes_bench/schemas.py`, `hermes_bench/loop_detector.py`, `hermes_bench/hardware.py`, `hermes_bench/backends/*`, `hermes_bench/tasks/__init__.py`, `hermes_bench/runner.py`, `hermes_bench/cli.py`, `hermes_bench/__main__.py`, `tests/__init__.py`, `tests/test_runner_metrics.py` | (3) Loop & repetition detector + token limits; (5) Separate prefill/decode metrics + VRAM/RAM sampler interface & mock; Mock backends (`good_mock`, `bad_mock`) + stdlib OpenAI-compatible HTTP backend; Runner & CLI |
| `tool-calling` | `hermes_bench/tasks/tool_calling.py`, `tests/test_tool_calling.py` | (1) Multi-turn tool calling tasks with mocked Hermes tools, parallel calls, tool error injection & recovery, strict clean tool-call validation |
| `code-longctx` | `hermes_bench/tasks/code_edit.py`, `hermes_bench/tasks/long_context.py`, `fixtures/sample_repo/*`, `tests/test_code_and_longctx.py` | (2) Code editing in isolated temp copy of fixture repo with SHA-256 test integrity guard & `unittest` execution; (4) 64K long-context needle-in-a-haystack at multiple depths + cross-needle synthesis |
| `report-profiles` | `hermes_bench/profiles/*`, `hermes_bench/reporting/*`, `README.md`, `tests/test_report_profiles.py` | (6) Configurable profiles (`qwen3.6-baseline`, `pack-of-pups`, `neutrino-2`, `atomicchat-iq3`, `puli` in observation) & cutoff gates; (7) Comparable Markdown & JSON reports across runs |
| `verifier` | `tests/test_adversarial_verifier.py` | Adversarial verification: audit all modules, craft adversarial bad mocks attempting to bypass every gate, verify bad mock fails, good mock passes, and comparative Markdown/JSON reports are generated & reproducible |

---

## Frozen Interface Contracts (`hermes_bench/schemas.py`)

All workers build against these exact dataclasses and protocols. `runner-metrics` MUST create `hermes_bench/schemas.py` first with these exact names and signatures.

```python
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Callable, Dict, List, Optional, Protocol

@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: Dict[str, Any]  # JSON-schema-like dict with "required": [...], "properties": {...}

@dataclass
class ToolCall:
    id: str
    name: str
    arguments: Dict[str, Any]
    raw_arguments: Optional[str] = None
    parse_error: Optional[str] = None

@dataclass
class ChatMessage:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    reasoning: str = ""
    tool_calls: List[ToolCall] = field(default_factory=list)
    tool_call_id: Optional[str] = None
    name: Optional[str] = None

@dataclass
class GenerationMetrics:
    prompt_tokens: int
    prefill_tokens: int
    decode_tokens: int
    prefill_ms: float
    decode_ms: float
    ttft_ms: float
    prefill_tok_s: float
    decode_tok_s: float
    context_tokens: int = 0
    chunk_decode_tok_s: List[float] = field(default_factory=list)  # per-window decode rates for sustained throughput

@dataclass
class ModelResponse:
    message: ChatMessage
    metrics: GenerationMetrics
    finish_reason: str = "stop"  # "stop" | "tool_calls" | "length" | "error"
    raw_text: str = ""

@dataclass
class LoopDetectionResult:
    loop_detected: bool
    loop_type: str = "none"  # "none" | "reasoning_repeat" | "content_repeat" | "tool_cycle" | "token_limit"
    reason: str = ""
    token_count: int = 0
    limit_exceeded: bool = False
    offending_span: str = ""

@dataclass
class MemorySample:
    timestamp_s: float
    vram_used_mb: float
    vram_total_mb: float
    ram_used_mb: float
    ram_total_mb: float
    source: str = "mock"
    context_tokens: int = 0

@dataclass
class HardwareSummary:
    target_vram_mb: float
    target_ram_mb: float
    peak_vram_mb: float
    peak_ram_mb: float
    avg_vram_mb: float
    avg_ram_mb: float
    vram_within_budget: bool
    ram_within_budget: bool
    samples_count: int
    source: str = "mock"
    samples: List[MemorySample] = field(default_factory=list)

@dataclass
class TaskResult:
    task_id: str
    category: str  # "tool_calling" | "code_edit" | "long_context" | "loop_stress"
    passed: bool
    score: float  # 0.0 to 1.0
    turns: int
    clean_tool_calls: bool
    tool_call_errors: List[str] = field(default_factory=list)
    loop_result: LoopDetectionResult = field(default_factory=lambda: LoopDetectionResult(loop_detected=False))
    metrics: List[GenerationMetrics] = field(default_factory=list)
    details: Dict[str, Any] = field(default_factory=dict)

@dataclass
class GateResult:
    name: str
    passed: bool
    observed: Any
    threshold: Any
    message: str

@dataclass
class ModelProfile:
    id: str
    display_name: str
    status: str  # "baseline" | "candidate" | "observation"
    quantization: str
    notes: str
    target_context_tokens: int = 65536
    target_vram_mb: float = 8192.0
    target_ram_mb: float = 16384.0
    min_sustained_decode_tok_s_at_64k: float = 15.0
    require_clean_tool_calls: bool = True
    require_no_loop: bool = True
    min_code_edit_pass_rate: float = 1.0
    min_long_context_recall: float = 0.90
    max_reasoning_tokens: int = 2048
    max_output_tokens: int = 4096
    extra: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RunReport:
    schema_version: str
    run_id: str
    timestamp_utc: str
    git_branch: str
    git_commit: str
    seed: int
    backend_name: str
    profile: ModelProfile
    overall_passed: bool
    gates: List[GateResult]
    summary_metrics: Dict[str, Any]
    hardware_summary: HardwareSummary
    tasks: List[TaskResult]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

class ModelBackend(Protocol):
    name: str
    def generate(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]] = None,
        *,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        seed: int = 42,
        task_hint: Optional[Dict[str, Any]] = None,
    ) -> ModelResponse: ...

class HardwareSampler(Protocol):
    source: str
    def sample(self, context_tokens: int = 0) -> MemorySample: ...
    def summarize(self, target_vram_mb: float = 8192.0, target_ram_mb: float = 16384.0) -> HardwareSummary: ...
```

## Module Entrypoints Expected by `runner.py`

1. `hermes_bench/tasks/tool_calling.py`:
   - `run_tool_calling_suite(backend: ModelBackend, loop_detector: Any, *, seed: int = 42, max_turns: int = 8) -> List[TaskResult]`
   - Must cover at least 3 distinct tasks:
     - `tc_multiturn_chain`: multi-turn sequential tool use with state/data dependencies
     - `tc_parallel_fanout`: single assistant turn issuing multiple parallel tool calls simultaneously, then synthesizing results
     - `tc_error_recovery`: tool returns structured error (e.g. `FILE_NOT_FOUND` / `RATE_LIMITED` / `INVALID_PARAM`); assistant must inspect error, recover with fallback/corrected call, and finish cleanly
2. `hermes_bench/tasks/code_edit.py`:
   - `run_code_edit_suite(backend: ModelBackend, loop_detector: Any, *, seed: int = 42, max_turns: int = 10, fixture_dir: Optional[str] = None) -> List[TaskResult]`
   - Copies `fixtures/sample_repo` to temp dir, verifies baseline tests FAIL before edits, exposes `list_files`, `read_file`, `apply_patch` (or `write_file`), `run_tests` tools, enforces read-only SHA-256 lock on test files (`tests/*.py`) and path-traversal jail inside temp dir, verifies all fixture tests PASS after edits.
3. `hermes_bench/tasks/long_context.py`:
   - `run_long_context_suite(backend: ModelBackend, loop_detector: Any, *, target_context_tokens: int = 65536, depths: Optional[List[float]] = None, seed: int = 42) -> List[TaskResult]`
   - Default depths: `[0.05, 0.25, 0.50, 0.75, 0.95]` plus a multi-needle cross-reference task (`lc_64k_multi_needle`) at 64K tokens (`65536`).
   - Records `context_tokens`, `prefill_tok_s`, `decode_tok_s`, sustained decode throughput at 64K (`sustained_decode_tok_s`), and needle recall accuracy.
4. `hermes_bench/loop_detector.py`:
   - `LoopDetector(max_reasoning_tokens: int = 2048, max_output_tokens: int = 4096, max_identical_tool_calls: int = 2, ...)`
   - `check_turn(response: ModelResponse, history: List[ChatMessage]) -> LoopDetectionResult`
   - `check_trace(messages: List[ChatMessage], metrics: List[GenerationMetrics]) -> LoopDetectionResult`
   - Also provides a dedicated loop-stress task helper or runner runs loop detection on every turn of every task PLUS a dedicated `loop_stress` task so looping models are deterministically caught.
5. `hermes_bench/profiles/registry.py`:
   - `load_profiles(config_path: Optional[str] = None) -> Dict[str, ModelProfile]`
   - `get_profile(profile_id: str, config_path: Optional[str] = None) -> ModelProfile`
   - Built-in profile IDs: `"qwen3.6-baseline"`, `"pack-of-pups"`, `"neutrino-2"`, `"atomicchat-iq3"`, `"puli"` (with `status="observation"`).
6. `hermes_bench/reporting/evaluator.py`:
   - `evaluate_run(profile: ModelProfile, tasks: List[TaskResult], hardware_summary: HardwareSummary) -> tuple[bool, List[GateResult], Dict[str, Any]]`
   - Enforces all hard gates:
     - `clean_tool_calls` (zero tool call errors, all tool-calling tasks passed & clean)
     - `no_reasoning_loop` (zero tasks with `loop_result.loop_detected == True` or `limit_exceeded == True`)
     - `sustained_decode_64k` (sustained decode at >=64K context strictly `> profile.min_sustained_decode_tok_s_at_64k`, i.e., `> 15.0` tok/s; MUST FAIL if no 64K task was actually executed or if decode tokens are trivially small / synthetic burst!)
     - `code_edit_tests` (code edit pass rate >= `profile.min_code_edit_pass_rate`, i.e. 1.0, and test integrity verified)
     - `long_context_recall` (mean needle recall >= `profile.min_long_context_recall`, i.e. 0.90)
     - `hardware_budget` (`vram_within_budget` <= 8192 MB AND `ram_within_budget` <= 16384 MB)
   - Note: `status == "observation"` (Puli) is displayed clearly as observation status in metadata/reports, NEVER exempted from gate failures!
7. `hermes_bench/reporting/comparator.py`:
   - `save_run_report(report: RunReport, output_dir: str) -> Dict[str, str]` (writes `.json` and `.md`, returns paths)
   - `load_run_report(path: str) -> Dict[str, Any]`
   - `compare_runs(run_dicts: List[Dict[str, Any]], output_dir: Optional[str] = None) -> Dict[str, Any]` (returns comparison payload + writes `comparison.json` and `comparison.md` if `output_dir` provided)
   - `render_run_markdown(report_dict: Dict[str, Any]) -> str`
   - `render_comparison_markdown(comparison: Dict[str, Any]) -> str`

## Mock Backends Contract (`hermes_bench/backends/mock.py`)
Must support deterministic, realistic simulation without downloading any model:
- `good_mock`: solves all tool calling tasks cleanly (multi-turn, parallel calls, error recovery), edits the fixture repo cleanly without touching test files so all fixture tests pass, retrieves all 64K needles accurately without looping, achieves realistic RTX 3060 Ti 8 GB telemetry (e.g., ~6900 MB VRAM, ~11200 MB RAM, prefill ~240 tok/s, sustained decode ~19.5 tok/s at 64K).
- `bad_mock`: exhibits realistic local-LLM failure modes (configurable presets + default composite `bad_mock` that fails multiple gates: malformed/unrecovered tool call, reasoning repetition loop, slow sustained decode ~11.2 tok/s at 64K, broken code edit or missed deep needle, VRAM pressure > 8192 MB).
- `OpenAICompatibleBackend` in `hermes_bench/backends/base.py`: pure stdlib `urllib.request` client for any local OpenAI-compatible server (`llama.cpp` server, `vLLM`, `ollama` OpenAI endpoint, etc.) with streaming SSE TTFT/prefill/decode timing — zero closed runtime required.

## CLI Contract (`hermes_bench/cli.py`)
- `python3 -m hermes_bench list-profiles [--config PATH]`
- `python3 -m hermes_bench run --backend good_mock|bad_mock|openai_compat --profile PROFILE_ID --output-dir DIR [--seed 42] [--context-tokens 65536] [--config PATH]`
  - Returns exit code `0` if `overall_passed` is True, exit code `1` if `overall_passed` is False (so CI/automation reliably distinguishes pass vs fail!).
- `python3 -m hermes_bench compare RUN1.json RUN2.json [RUN3.json ...] --output-dir DIR`
  - Generates `comparison.json` and `comparison.md`.
