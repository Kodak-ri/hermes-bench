"""Frozen dataclass and protocol contracts for hermes_bench."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
    category: str  # "tool_calling" | "code_edit" | "long_context" | "sustained_decode" | "loop_stress"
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
    # Gate budgets (tetos), NOT physical totals: the RTX 3060 Ti has 8192 MB
    # VRAM and the host 16384 MB RAM, but a run must leave headroom for the
    # desktop/OS, so peaks are gated at 7168 MB VRAM / 14336 MB RAM.
    target_vram_mb: float = 7168.0
    target_ram_mb: float = 14336.0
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
    # Defaults are the gate budgets (7168/14336 MB), not the physical totals.
    def summarize(self, target_vram_mb: float = 7168.0, target_ram_mb: float = 14336.0) -> HardwareSummary: ...
