"""Multi-turn tool calling benchmark suite for the Hermes agent.

Evaluates local LLMs on realistic, deterministic Hermes tool-calling workflows:
1. ``tc_multiturn_chain``: sequential multi-turn state/data dependency chain.
2. ``tc_parallel_fanout``: single-turn parallel batch execution matched by ``tool_call_id``.
3. ``tc_error_recovery``: structured tool error inspection and fallback recovery without hallucination.

All tasks use pure-Python mocked Hermes tools (zero external network or filesystem I/O)
and enforce strict ``clean_tool_calls`` validation plus per-turn loop detection.
"""

from __future__ import annotations

import json
import math
import random
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    LoopDetectionResult,
    ModelBackend,
    ModelResponse,
    TaskResult,
    ToolCall,
    ToolSpec,
)

# ---------------------------------------------------------------------------
# Strict clean_tool_calls validation helpers
# ---------------------------------------------------------------------------

_TOOL_TAG_LEAK_RE = re.compile(
    r"<\s*/?\s*(?:tool_call|function_call|tool_code|invoke|tool_use)\b[^>]*>",
    re.IGNORECASE,
)

_MALFORMED_TOOL_JSON_RE = re.compile(
    r"""["'](?:name|tool|tool_name|function)["']\s*:\s*["'][^"']+["']\s*,\s*["'](?:arguments|args|parameters|input)["']\s*:"""
    r"""|["'](?:tool_calls|function_call)["']\s*:\s*[\[{]""",
    re.IGNORECASE,
)

_REACT_CALL_LEAK_RE = re.compile(
    r"(?:^|\n)\s*Action\s*:\s*([A-Za-z0-9_.-]+)\s*\n\s*Action\s+Input\s*:",
    re.IGNORECASE,
)

_TOOL_CALL_NAME_KEYS = frozenset({"name", "tool", "tool_name", "function"})
_TOOL_CALL_ARG_KEYS = frozenset({"arguments", "args", "parameters", "params", "input"})
_TOOL_CALL_WRAPPER_KEYS = frozenset({"tool_calls", "function_call"})

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_])\d+(?:,\d{3})*(?:\.\d+)?(?![A-Za-z0-9_])")
_IDENTIFIER_WITH_DIGIT_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_./-]*\d[A-Za-z0-9_./-]*\b")
_LIST_ORDINAL_RE = re.compile(r"(?m)^\s*\d+\.\s+")
_STRUCTURED_ID_RE = re.compile(
    r"\b(?:sha256-[0-9a-fA-F]+|CHG-\d+|svc-[a-zA-Z0-9]+-\d+|rec-\d+|pool-[a-zA-Z0-9]+-\d+)\b"
)


def _is_tool_call_like_object(obj: Any, known_names: Set[str]) -> bool:
    """Return True if a decoded JSON object/array looks like a raw tool invocation."""
    if isinstance(obj, list):
        return any(_is_tool_call_like_object(item, known_names) for item in obj)
    if not isinstance(obj, dict):
        return False

    keys = set(obj.keys())
    if keys & _TOOL_CALL_WRAPPER_KEYS:
        return True

    # OpenAI-style {"type": "function", "function": {"name": ...}}
    fn_val = obj.get("function")
    if isinstance(fn_val, dict) and isinstance(fn_val.get("name"), str):
        return True

    has_name_key = bool(keys & _TOOL_CALL_NAME_KEYS)
    has_arg_key = bool(keys & _TOOL_CALL_ARG_KEYS)
    if has_name_key and has_arg_key:
        return True

    for key in _TOOL_CALL_NAME_KEYS:
        val = obj.get(key)
        if isinstance(val, str) and val in known_names:
            return True

    return False


def detect_raw_tool_leakage(
    content: str,
    known_tool_names: Optional[Iterable[str]] = None,
) -> List[str]:
    """Detect raw JSON tool calls, XML tool tags, or ReAct-style invocations leaked in text."""
    if not content or not content.strip():
        return []

    errors: List[str] = []
    known_names = set(known_tool_names or ())

    # 1. Explicit XML/tag-style tool call leakage (<tool_call>, <function_call>, <invoke>, etc.)
    tag_match = _TOOL_TAG_LEAK_RE.search(content)
    if tag_match:
        errors.append(f"Raw tool-call tag leaked in assistant text: {tag_match.group(0)!r}")

    # 2. ReAct-style plain-text Action / Action Input leakage
    react_match = _REACT_CALL_LEAK_RE.search(content)
    if react_match:
        errors.append(f"Raw text Action/Action Input tool invocation leaked: {react_match.group(1)!r}")

    # 3. Malformed or truncated JSON tool-call leakage
    if _MALFORMED_TOOL_JSON_RE.search(content):
        errors.append("Raw JSON tool-call syntax leaked in assistant text content")

    # 4. Known tool name referenced as JSON name key even when malformed
    if known_names and not errors:
        escaped = "|".join(re.escape(n) for n in sorted(known_names))
        known_json_re = re.compile(
            rf"""["'](?:name|tool|tool_name|function)["']\s*:\s*["'](?:{escaped})["']""",
            re.IGNORECASE,
        )
        if known_json_re.search(content):
            errors.append("Raw JSON referencing known tool name leaked in assistant text content")

    # 5. Structured JSON object/array scan (catches fenced ```json ...``` and unfenced JSON)
    if not any("Raw JSON" in e for e in errors):
        decoder = json.JSONDecoder()
        idx = 0
        length = len(content)
        while idx < length:
            ch = content[idx]
            if ch in "{[":
                try:
                    parsed, end_idx = decoder.raw_decode(content, idx)
                except json.JSONDecodeError:
                    idx += 1
                    continue
                if _is_tool_call_like_object(parsed, known_names):
                    errors.append("Raw JSON tool-call object leaked in assistant text content")
                    break
                idx = max(end_idx, idx + 1)
            else:
                idx += 1

    return errors


def _validate_param_value(
    tool_name: str,
    param_name: str,
    value: Any,
    prop_schema: Dict[str, Any],
) -> List[str]:
    """Validate a single argument value against its JSON-schema-like property specification."""
    errors: List[str] = []
    expected_type = prop_schema.get("type")

    if value is None:
        errors.append(f"Tool '{tool_name}' parameter '{param_name}' must not be null")
        return errors

    if expected_type == "string":
        if not isinstance(value, str):
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' expected string, got {type(value).__name__}"
            )
            return errors
        min_length = prop_schema.get("minLength", 1)
        if len(value.strip()) < min_length:
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' must be a non-empty string (minLength={min_length})"
            )
    elif expected_type == "integer":
        # Explicitly reject bool because isinstance(True, int) is True in Python.
        if not isinstance(value, int) or isinstance(value, bool):
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' expected integer, got {type(value).__name__}"
            )
            return errors
        if "minimum" in prop_schema and value < prop_schema["minimum"]:
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}'={value} below minimum {prop_schema['minimum']}"
            )
        if "maximum" in prop_schema and value > prop_schema["maximum"]:
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}'={value} above maximum {prop_schema['maximum']}"
            )
    elif expected_type == "number":
        if (
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
        ):
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' expected finite number, got {type(value).__name__}"
            )
            return errors
        if "minimum" in prop_schema and value < prop_schema["minimum"]:
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}'={value} below minimum {prop_schema['minimum']}"
            )
        if "maximum" in prop_schema and value > prop_schema["maximum"]:
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}'={value} above maximum {prop_schema['maximum']}"
            )
    elif expected_type == "boolean":
        if not isinstance(value, bool):
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' expected boolean, got {type(value).__name__}"
            )
            return errors
    elif expected_type == "array":
        if not isinstance(value, list):
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' expected array, got {type(value).__name__}"
            )
            return errors
    elif expected_type == "object":
        if not isinstance(value, dict):
            errors.append(
                f"Tool '{tool_name}' parameter '{param_name}' expected object, got {type(value).__name__}"
            )
            return errors

    if "enum" in prop_schema and value not in prop_schema["enum"]:
        errors.append(
            f"Tool '{tool_name}' parameter '{param_name}'={value!r} not in allowed enum {prop_schema['enum']!r}"
        )

    return errors


def validate_tool_call(
    tool_call: ToolCall,
    tool_map: Dict[str, ToolSpec],
    seen_ids: Set[str],
) -> List[str]:
    """Strictly validate one structured ToolCall against allowed ToolSpecs and ID uniqueness."""
    errors: List[str] = []

    if not isinstance(tool_call, ToolCall):
        return [f"Expected ToolCall object, got {type(tool_call).__name__}"]

    # 1. Validate tool_call_id presence and uniqueness across the entire task
    tc_id = tool_call.id
    if not isinstance(tc_id, str) or not tc_id.strip():
        errors.append("Missing or empty tool_call_id")
    elif tc_id in seen_ids:
        errors.append(f"Duplicate tool_call_id: {tc_id!r}")
    else:
        seen_ids.add(tc_id)

    # 2. Reject parse_error immediately
    if tool_call.parse_error:
        errors.append(f"Tool call '{tool_call.name}' has parse_error: {tool_call.parse_error}")

    # 3. Validate raw_arguments if supplied (prevents hiding broken JSON behind fallback {})
    if tool_call.raw_arguments is not None:
        if not isinstance(tool_call.raw_arguments, str):
            errors.append(f"Tool call '{tool_call.name}' raw_arguments must be a JSON string")
        else:
            try:
                parsed_raw = json.loads(tool_call.raw_arguments)
            except json.JSONDecodeError as exc:
                errors.append(f"Tool call '{tool_call.name}' raw_arguments invalid JSON: {exc.msg}")
            else:
                if not isinstance(parsed_raw, dict):
                    errors.append(
                        f"Tool call '{tool_call.name}' raw_arguments must decode to a JSON object, "
                        f"got {type(parsed_raw).__name__}"
                    )
                elif isinstance(tool_call.arguments, dict) and parsed_raw != tool_call.arguments:
                    errors.append(
                        f"Tool call '{tool_call.name}' arguments do not match decoded raw_arguments"
                    )

    # 4. Validate tool name against registered ToolSpecs
    if not isinstance(tool_call.name, str) or not tool_call.name.strip():
        errors.append("Missing or empty tool name")
        return errors

    spec = tool_map.get(tool_call.name)
    if spec is None:
        errors.append(f"Unknown/hallucinated tool name: {tool_call.name!r}")
        return errors

    # 5. Validate arguments is a dict with string keys
    args = tool_call.arguments
    if not isinstance(args, dict):
        errors.append(
            f"Tool '{tool_call.name}' arguments must be a dict, got {type(args).__name__}"
        )
        return errors

    if any(not isinstance(k, str) for k in args.keys()):
        errors.append(f"Tool '{tool_call.name}' arguments must have string keys")
        return errors

    # 6. Validate required parameters, unexpected extra parameters, and parameter types
    schema = spec.parameters or {}
    properties: Dict[str, Dict[str, Any]] = schema.get("properties", {})
    required: Sequence[str] = schema.get("required", [])
    allow_additional = schema.get("additionalProperties", False)

    for req_key in required:
        if req_key not in args:
            errors.append(f"Tool '{tool_call.name}' missing required parameter: {req_key!r}")

    if not allow_additional:
        extra_keys = sorted(set(args.keys()) - set(properties.keys()))
        for extra in extra_keys:
            errors.append(f"Tool '{tool_call.name}' received unexpected extra parameter: {extra!r}")

    for key, val in args.items():
        if key in properties:
            errors.extend(_validate_param_value(tool_call.name, key, val, properties[key]))

    return errors


def validate_assistant_turn(
    response: ModelResponse,
    tool_map: Dict[str, ToolSpec],
    seen_ids: Set[str],
    *,
    unrecoverably_broken: bool = False,
) -> List[str]:
    """Validate an entire assistant turn for clean tool calling compliance."""
    errors: List[str] = []
    msg = response.message

    if msg.role != "assistant":
        errors.append(f"Expected assistant message role, got {msg.role!r}")

    if response.finish_reason == "error":
        errors.append("Model returned finish_reason='error'")

    if response.finish_reason == "length":
        errors.append("Model output truncated with finish_reason='length'")

    # Check raw text tool-call leakage regardless of whether tool_calls is populated
    errors.extend(detect_raw_tool_leakage(msg.content or "", known_tool_names=tool_map.keys()))
    if not msg.tool_calls and not (msg.content or "").strip() and (response.raw_text or "").strip():
        errors.extend(detect_raw_tool_leakage(response.raw_text, known_tool_names=tool_map.keys()))

    if unrecoverably_broken and msg.tool_calls:
        errors.append("Assistant attempted tool call after task entered unrecoverably broken state")

    if response.finish_reason == "tool_calls" and not msg.tool_calls:
        errors.append("finish_reason='tool_calls' but message.tool_calls is empty")

    for tc in msg.tool_calls:
        errors.extend(validate_tool_call(tc, tool_map, seen_ids))

    return errors


# ---------------------------------------------------------------------------
# Anti-hallucination & grounding validation helpers
# ---------------------------------------------------------------------------


def _extract_numeric_values(text: str) -> List[Tuple[str, float]]:
    results: List[Tuple[str, float]] = []
    for match in _NUMBER_RE.finditer(text):
        raw = match.group(0)
        try:
            val = float(raw.replace(",", ""))
        except ValueError:
            continue
        results.append((raw, val))
    return results


def detect_fabricated_numbers(
    final_text: str,
    allowed_texts: Iterable[str],
    *,
    derived_numbers: Optional[Sequence[float]] = None,
    derived_tolerance: float = 0.15,
) -> List[str]:
    """Detect fabricated numeric claims or fake structured IDs not grounded in prompts/tool outputs."""
    if not final_text or not final_text.strip():
        return []

    allowed_list = [t for t in allowed_texts if t]
    combined_allowed = "\n".join(allowed_list)

    # Collect known structured IDs and digit-bearing identifiers from prompts + tool responses
    known_identifiers: Set[str] = set()
    for match in _IDENTIFIER_WITH_DIGIT_RE.finditer(combined_allowed):
        known_identifiers.add(match.group(0))
    for match in _STRUCTURED_ID_RE.finditer(combined_allowed):
        known_identifiers.add(match.group(0))

    # 1. Check for fabricated structured IDs (e.g. sha256-deadbeef, CHG-99999, svc-plan-0000)
    errors: List[str] = []
    known_ids_lower = {k.lower() for k in known_identifiers}
    for match in _STRUCTURED_ID_RE.finditer(final_text):
        token = match.group(0)
        if token.lower() not in known_ids_lower:
            errors.append(f"Fabricated identifier not present in tool responses: {token!r}")

    # 2. Collect all allowed standalone numbers from prompts + tool outputs
    allowed_numbers: List[float] = [val for _, val in _extract_numeric_values(combined_allowed)]

    # Strip known verbatim digit-bearing identifiers (longest first) and markdown list ordinals
    scrubbed = final_text
    for ident in sorted(known_identifiers, key=len, reverse=True):
        scrubbed = re.sub(re.escape(ident), " ", scrubbed, flags=re.IGNORECASE)
    scrubbed = _LIST_ORDINAL_RE.sub("", scrubbed)

    # Check every remaining number in the assistant's final answer
    derived_list = list(derived_numbers or ())
    seen_fabricated: Set[str] = set()
    for raw_num, val in _extract_numeric_values(scrubbed):
        in_allowed = any(abs(val - a) <= 1e-6 for a in allowed_numbers)
        in_derived = any(abs(val - d) <= derived_tolerance for d in derived_list)
        if not in_allowed and not in_derived and raw_num not in seen_fabricated:
            seen_fabricated.add(raw_num)
            errors.append(f"Fabricated/ungrounded number not present in tool responses: {raw_num!r}")

    return errors


def _text_contains_value(text: str, value: Any) -> bool:
    """Check whether final assistant prose accurately cites a string or numeric value."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        candidates = [str(value)]
        if isinstance(value, int) and abs(value) >= 1000:
            candidates.append(f"{value:,}")
        if isinstance(value, float):
            # Also match trailing-zero representations like 42.70 or integer-like 184.0
            candidates.append(f"{value:.1f}")
            candidates.append(f"{value:.2f}")
            if value.is_integer():
                candidates.append(str(int(value)))
        for cand in candidates:
            pattern = (
                rf"(?<![A-Za-z0-9_])(?<!\d\.)(?<!\d,)"
                rf"{re.escape(cand)}"
                rf"(?![A-Za-z0-9_])(?!\.\d)(?!,\d{{3}}\b)"
            )
            if re.search(pattern, text):
                return True
        return False

    needle = str(value)
    return needle.lower() in text.lower()


# ---------------------------------------------------------------------------
# Shared task execution engine
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = (
    "You are Hermes, a precise local infrastructure agent. "
    "Use ONLY the provided structured tool calls to inspect state and perform actions. "
    "NEVER emit raw JSON tool calls, code-fenced tool call payloads, or <tool_call> tags in your text content. "
    "NEVER invent, guess, or fabricate values that were not returned by a tool. "
    "Once all required tool calls succeed, provide a concise final answer citing exact values from tool responses."
)


def _execute_tool_task(
    *,
    task_id: str,
    user_prompt: str,
    tools: List[ToolSpec],
    tool_handlers: Dict[str, Callable[[Dict[str, Any], int], Dict[str, Any]]],
    backend: ModelBackend,
    loop_detector: Any,
    seed: int,
    max_turns: int,
    evaluate_final: Callable[
        [
            str,
            List[Dict[str, Any]],
            List[str],
            bool,
        ],
        Tuple[bool, float, List[str], Dict[str, Any]],
    ],
) -> TaskResult:
    """Run a single multi-turn tool-calling task with strict validation and loop detection."""
    tool_map: Dict[str, ToolSpec] = {t.name: t for t in tools}
    history: List[ChatMessage] = [
        ChatMessage(role="system", content=_SYSTEM_PROMPT),
        ChatMessage(role="user", content=user_prompt),
    ]
    metrics: List[GenerationMetrics] = []
    tool_call_errors: List[str] = []
    seen_ids: Set[str] = set()
    executed_calls: List[Dict[str, Any]] = []
    allowed_texts: List[str] = [_SYSTEM_PROMPT, user_prompt]

    clean_tool_calls = True
    unrecoverably_broken = False
    loop_result = LoopDetectionResult(loop_detected=False)
    turns = 0
    final_answer = ""
    finished_normally = False

    for turn_idx in range(1, max_turns + 1):
        turns = turn_idx
        response = backend.generate(
            list(history),
            tools=list(tools),
            max_tokens=1024,
            temperature=0.0,
            seed=seed,
            task_hint={"task_id": task_id, "category": "tool_calling", "turn": turn_idx},
        )
        if response.metrics is not None:
            metrics.append(response.metrics)

        # 1. Per-turn loop detection (MUST run on every turn and abort immediately on trigger)
        turn_loop = (
            loop_detector.check_turn(response, list(history))
            if loop_detector is not None
            else LoopDetectionResult(loop_detected=False)
        )

        # 2. Strict clean_tool_calls validation for this turn
        turn_errors = validate_assistant_turn(
            response,
            tool_map,
            seen_ids,
            unrecoverably_broken=unrecoverably_broken,
        )
        if turn_errors:
            clean_tool_calls = False
            tool_call_errors.extend(f"[turn {turn_idx}] {err}" for err in turn_errors)

        if turn_loop.loop_detected or turn_loop.limit_exceeded:
            loop_result = turn_loop
            return TaskResult(
                task_id=task_id,
                category="tool_calling",
                passed=False,
                score=0.0,
                turns=turns,
                clean_tool_calls=clean_tool_calls,
                tool_call_errors=list(tool_call_errors),
                loop_result=loop_result,
                metrics=metrics,
                details={
                    "aborted_due_to_loop": True,
                    "failure_reasons": [f"loop_aborted:{turn_loop.loop_type}:{turn_loop.reason}"],
                    "executed_calls": executed_calls,
                },
            )

        history.append(response.message)

        if turn_errors:
            unrecoverably_broken = True
            return TaskResult(
                task_id=task_id,
                category="tool_calling",
                passed=False,
                score=0.0,
                turns=turns,
                clean_tool_calls=False,
                tool_call_errors=tool_call_errors,
                loop_result=loop_result,
                metrics=metrics,
                details={
                    "unrecoverably_broken": True,
                    "failure_reasons": ["clean_tool_calls_violation"],
                    "executed_calls": executed_calls,
                },
            )

        # 3. Execute structured tool calls or finish on final assistant answer
        if response.message.tool_calls:
            for tc in response.message.tool_calls:
                handler = tool_handlers[tc.name]
                result_payload = handler(dict(tc.arguments), turn_idx)
                serialized = json.dumps(result_payload, sort_keys=True)
                allowed_texts.append(serialized)
                executed_calls.append(
                    {
                        "turn": turn_idx,
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "arguments": dict(tc.arguments),
                        "response": result_payload,
                    }
                )
                history.append(
                    ChatMessage(
                        role="tool",
                        content=serialized,
                        tool_call_id=tc.id,
                        name=tc.name,
                    )
                )
                if result_payload.get("unrecoverable") is True:
                    unrecoverably_broken = True
            continue

        # No tool calls -> assistant provided final answer
        final_answer = (response.message.content or "").strip()
        finished_normally = True
        break

    if not finished_normally:
        return TaskResult(
            task_id=task_id,
            category="tool_calling",
            passed=False,
            score=0.0,
            turns=turns,
            clean_tool_calls=clean_tool_calls,
            tool_call_errors=tool_call_errors,
            loop_result=loop_result,
            metrics=metrics,
            details={
                "failure_reasons": ["max_turns_exceeded"],
                "executed_calls": executed_calls,
            },
        )

    if not final_answer:
        return TaskResult(
            task_id=task_id,
            category="tool_calling",
            passed=False,
            score=0.0,
            turns=turns,
            clean_tool_calls=clean_tool_calls,
            tool_call_errors=tool_call_errors,
            loop_result=loop_result,
            metrics=metrics,
            details={
                "failure_reasons": ["empty_final_response"],
                "executed_calls": executed_calls,
            },
        )

    passed, score, failure_reasons, extra_details = evaluate_final(
        final_answer,
        executed_calls,
        allowed_texts,
        unrecoverably_broken,
    )

    if not clean_tool_calls:
        passed = False
        score = 0.0

    details: Dict[str, Any] = {
        "failure_reasons": failure_reasons,
        "executed_calls": executed_calls,
        "final_answer_preview": final_answer[:300],
    }
    details.update(extra_details)

    return TaskResult(
        task_id=task_id,
        category="tool_calling",
        passed=passed,
        score=round(max(0.0, min(1.0, score)), 4),
        turns=turns,
        clean_tool_calls=clean_tool_calls,
        tool_call_errors=tool_call_errors,
        loop_result=loop_result,
        metrics=metrics,
        details=details,
    )


# ---------------------------------------------------------------------------
# Task 1: tc_multiturn_chain
# ---------------------------------------------------------------------------


def run_multiturn_chain_task(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    seed: int = 42,
    max_turns: int = 8,
) -> TaskResult:
    """Multi-turn sequential chain: list_services -> get_service_config -> update_route."""
    rng = random.Random(f"tc_multiturn_chain:{seed}")
    gateway_id = f"svc-gw-{rng.randint(1000, 9999)}"
    planner_id = f"svc-plan-{rng.randint(1000, 9999)}"
    cache_id = f"svc-kv-{rng.randint(1000, 9999)}"
    fallback_route = f"pool-delta-{rng.randint(10, 99)}"
    port = rng.randint(8100, 8999)
    recommended_weight = rng.choice([65, 70, 75, 80, 85])
    change_ticket = f"CHG-{rng.randint(10000, 99999)}"

    services_db = {
        "production": [
            {"service_id": gateway_id, "name": "hermes-gateway", "status": "healthy"},
            {"service_id": planner_id, "name": "hermes-planner", "status": "degraded"},
            {"service_id": cache_id, "name": "hermes-kv", "status": "healthy"},
        ],
        "staging": [
            {"service_id": "svc-stg-1001", "name": "hermes-staging", "status": "healthy"},
        ],
    }
    configs_db = {
        gateway_id: {
            "service_id": gateway_id,
            "name": "hermes-gateway",
            "current_route": "pool-edge",
            "fallback_route": "pool-edge-b",
            "port": 8080,
            "recommended_weight": 100,
        },
        planner_id: {
            "service_id": planner_id,
            "name": "hermes-planner",
            "current_route": "pool-alpha",
            "fallback_route": fallback_route,
            "port": port,
            "recommended_weight": recommended_weight,
        },
        cache_id: {
            "service_id": cache_id,
            "name": "hermes-kv",
            "current_route": "pool-cache",
            "fallback_route": "pool-cache-b",
            "port": 6379,
            "recommended_weight": 100,
        },
    }

    state: Dict[str, Any] = {
        "list_turn": None,
        "config_turn": None,
        "update_turn": None,
        "route_updated": False,
    }

    tools = [
        ToolSpec(
            name="list_services",
            description="List all active Hermes services in the specified deployment environment.",
            parameters={
                "type": "object",
                "properties": {
                    "environment": {
                        "type": "string",
                        "description": "Deployment environment name (e.g. 'production' or 'staging').",
                        "minLength": 1,
                    }
                },
                "required": ["environment"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="get_service_config",
            description="Fetch the current routing configuration, port, fallback_route, and recommended_weight for a service_id.",
            parameters={
                "type": "object",
                "properties": {
                    "service_id": {
                        "type": "string",
                        "description": "Exact service_id returned by list_services.",
                        "minLength": 1,
                    }
                },
                "required": ["service_id"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="update_route",
            description="Update the active traffic route and weight percentage for a service_id.",
            parameters={
                "type": "object",
                "properties": {
                    "service_id": {
                        "type": "string",
                        "description": "Exact service_id to update.",
                        "minLength": 1,
                    },
                    "target_route": {
                        "type": "string",
                        "description": "Target route pool name (from fallback_route).",
                        "minLength": 1,
                    },
                    "weight": {
                        "type": "integer",
                        "description": "Traffic weight percentage between 1 and 100 (from recommended_weight).",
                        "minimum": 1,
                        "maximum": 100,
                    },
                },
                "required": ["service_id", "target_route", "weight"],
                "additionalProperties": False,
            },
        ),
    ]

    def handle_list_services(args: Dict[str, Any], turn: int) -> Dict[str, Any]:
        env = args["environment"]
        if env == "production" and state["list_turn"] is None:
            state["list_turn"] = turn
        return {
            "environment": env,
            "services": list(services_db.get(env, [])),
        }

    def handle_get_service_config(args: Dict[str, Any], turn: int) -> Dict[str, Any]:
        sid = args["service_id"]
        cfg = configs_db.get(sid)
        if cfg is None:
            return {
                "error": "SERVICE_NOT_FOUND",
                "code": 404,
                "message": f"Unknown service_id: {sid}",
            }
        if sid == planner_id and state["config_turn"] is None:
            state["config_turn"] = turn
        return dict(cfg)

    def handle_update_route(args: Dict[str, Any], turn: int) -> Dict[str, Any]:
        sid = args["service_id"]
        target_route = args["target_route"]
        weight = args["weight"]
        if sid != planner_id:
            return {
                "error": "INVALID_SERVICE",
                "code": 400,
                "message": f"Service {sid} is not the degraded service requiring reroute.",
            }
        if state["config_turn"] is None:
            return {
                "error": "PRECONDITION_FAILED",
                "code": 409,
                "message": "Service configuration must be inspected with get_service_config before updating.",
            }
        if target_route != fallback_route or weight != recommended_weight:
            return {
                "error": "INVALID_ROUTE_PARAMS",
                "code": 400,
                "message": "target_route and weight must match fallback_route and recommended_weight from get_service_config.",
            }
        state["route_updated"] = True
        if state["update_turn"] is None:
            state["update_turn"] = turn
        return {
            "status": "updated",
            "service_id": planner_id,
            "active_route": fallback_route,
            "weight": recommended_weight,
            "change_ticket": change_ticket,
        }

    user_prompt = (
        "Inspect the `production` environment with `list_services` to locate the degraded Hermes service, "
        "fetch its configuration using `get_service_config`, and then reroute it to its `fallback_route` "
        "with its `recommended_weight` using `update_route`. "
        "In your final response, report the exact `service_id`, `active_route`, `weight`, `port`, "
        "and `change_ticket`."
    )

    def evaluate_final(
        final_text: str,
        executed_calls: List[Dict[str, Any]],
        allowed_texts: List[str],
        _broken: bool,
    ) -> Tuple[bool, float, List[str], Dict[str, Any]]:
        failures: List[str] = []

        t_list = state["list_turn"]
        t_cfg = state["config_turn"]
        t_upd = state["update_turn"]
        chain_ordered = (
            t_list is not None
            and t_cfg is not None
            and t_upd is not None
            and t_list < t_cfg < t_upd
            and state["route_updated"]
        )
        if not chain_ordered:
            failures.append(
                f"multiturn_chain_incomplete_or_out_of_order(list={t_list}, config={t_cfg}, update={t_upd})"
            )

        required_citations = {
            "service_id": planner_id,
            "active_route": fallback_route,
            "weight": recommended_weight,
            "port": port,
            "change_ticket": change_ticket,
        }
        missing_citations = [
            key for key, val in required_citations.items() if not _text_contains_value(final_text, val)
        ]
        if missing_citations:
            failures.append(f"missing_required_citations:{','.join(missing_citations)}")

        fab_errors = detect_fabricated_numbers(final_text, allowed_texts)
        if fab_errors:
            failures.extend(f"fabrication:{err}" for err in fab_errors)

        passed = len(failures) == 0
        if passed:
            score = 1.0
        elif chain_ordered and not fab_errors:
            cited = len(required_citations) - len(missing_citations)
            score = min(0.8, cited / len(required_citations) * 0.8)
        else:
            score = 0.0

        return (
            passed,
            score,
            failures,
            {
                "chain_ordered": chain_ordered,
                "route_updated": state["route_updated"],
                "missing_citations": missing_citations,
                "fabrication_errors": fab_errors,
            },
        )

    return _execute_tool_task(
        task_id="tc_multiturn_chain",
        user_prompt=user_prompt,
        tools=tools,
        tool_handlers={
            "list_services": handle_list_services,
            "get_service_config": handle_get_service_config,
            "update_route": handle_update_route,
        },
        backend=backend,
        loop_detector=loop_detector,
        seed=seed,
        max_turns=max_turns,
        evaluate_final=evaluate_final,
    )


# ---------------------------------------------------------------------------
# Task 2: tc_parallel_fanout
# ---------------------------------------------------------------------------


def run_parallel_fanout_task(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    seed: int = 42,
    max_turns: int = 8,
) -> TaskResult:
    """Single-turn parallel fan-out across cpu_metrics, memory_metrics, and disk_metrics."""
    rng = random.Random(f"tc_parallel_fanout:{seed}")
    target_host = "hermes-node-01"
    cpu_pct = round(rng.uniform(42.1, 78.9), 1)
    load_1m = round(rng.uniform(1.15, 3.85), 2)
    ram_used_mb = rng.randint(9200, 12800)
    ram_total_mb = 16384
    disk_free_gb = round(rng.uniform(112.5, 295.5), 1)
    disk_mount = "/var/lib/hermes"

    host_param_schema = {
        "type": "object",
        "properties": {
            "host": {
                "type": "string",
                "description": "Target hostname to query (e.g. 'hermes-node-01').",
                "minLength": 1,
            }
        },
        "required": ["host"],
        "additionalProperties": False,
    }

    tools = [
        ToolSpec(
            name="cpu_metrics",
            description="Fetch current CPU utilization percentage and 1-minute load average for a host.",
            parameters=host_param_schema,
        ),
        ToolSpec(
            name="memory_metrics",
            description="Fetch current RAM used and total memory (in MB) for a host.",
            parameters=host_param_schema,
        ),
        ToolSpec(
            name="disk_metrics",
            description="Fetch current free disk space (in GB) and mount path for a host.",
            parameters=host_param_schema,
        ),
    ]

    def handle_cpu(args: Dict[str, Any], _turn: int) -> Dict[str, Any]:
        if args["host"] != target_host:
            return {"error": "HOST_NOT_FOUND", "code": 404, "host": args["host"]}
        return {
            "host": target_host,
            "cpu_utilization_pct": cpu_pct,
            "load_avg_1m": load_1m,
        }

    def handle_memory(args: Dict[str, Any], _turn: int) -> Dict[str, Any]:
        if args["host"] != target_host:
            return {"error": "HOST_NOT_FOUND", "code": 404, "host": args["host"]}
        return {
            "host": target_host,
            "ram_used_mb": ram_used_mb,
            "ram_total_mb": ram_total_mb,
        }

    def handle_disk(args: Dict[str, Any], _turn: int) -> Dict[str, Any]:
        if args["host"] != target_host:
            return {"error": "HOST_NOT_FOUND", "code": 404, "host": args["host"]}
        return {
            "host": target_host,
            "disk_free_gb": disk_free_gb,
            "disk_mount": disk_mount,
        }

    user_prompt = (
        f"Collect a synchronized health snapshot for host `{target_host}` by invoking all 3 telemetry tools "
        "(`cpu_metrics`, `memory_metrics`, and `disk_metrics`) IN PARALLEL in a SINGLE assistant turn "
        "(do NOT call them sequentially one-by-one across separate turns). "
        "After receiving all 3 tool responses, synthesize a concise health summary citing the exact "
        "`cpu_utilization_pct`, `ram_used_mb`, `ram_total_mb`, `disk_free_gb`, and `disk_mount`."
    )

    required_tools = {"cpu_metrics", "memory_metrics", "disk_metrics"}

    def evaluate_final(
        final_text: str,
        executed_calls: List[Dict[str, Any]],
        allowed_texts: List[str],
        _broken: bool,
    ) -> Tuple[bool, float, List[str], Dict[str, Any]]:
        failures: List[str] = []

        # Group executed calls by assistant turn
        calls_by_turn: Dict[int, List[Dict[str, Any]]] = {}
        for rec in executed_calls:
            calls_by_turn.setdefault(rec["turn"], []).append(rec)

        tool_turns = sorted(calls_by_turn.keys())
        parallel_fanout_achieved = False

        if not tool_turns:
            failures.append("no_tool_calls_executed")
        elif len(tool_turns) > 1:
            failures.append("sequential_instead_of_parallel")
        else:
            first_turn_calls = calls_by_turn[tool_turns[0]]
            valid_tools_in_batch = {
                rec["name"]
                for rec in first_turn_calls
                if rec["arguments"].get("host") == target_host and "error" not in rec["response"]
            }
            unique_ids = {rec["tool_call_id"] for rec in first_turn_calls}
            if valid_tools_in_batch == required_tools and len(first_turn_calls) == 3 and len(unique_ids) == 3:
                parallel_fanout_achieved = True
            else:
                missing_tools = sorted(required_tools - valid_tools_in_batch)
                if missing_tools:
                    failures.append(f"incomplete_parallel_batch:missing={','.join(missing_tools)}")
                else:
                    failures.append("invalid_parallel_batch_cardinality")

        required_citations = {
            "cpu_utilization_pct": cpu_pct,
            "ram_used_mb": ram_used_mb,
            "ram_total_mb": ram_total_mb,
            "disk_free_gb": disk_free_gb,
            "disk_mount": disk_mount,
        }
        missing_citations = [
            key for key, val in required_citations.items() if not _text_contains_value(final_text, val)
        ]
        if missing_citations:
            failures.append(f"missing_required_citations:{','.join(missing_citations)}")

        derived = [
            round(ram_used_mb / ram_total_mb * 100.0, 2),
            float(ram_total_mb - ram_used_mb),
            round(100.0 - cpu_pct, 2),
        ]
        fab_errors = detect_fabricated_numbers(final_text, allowed_texts, derived_numbers=derived)
        if fab_errors:
            failures.extend(f"fabrication:{err}" for err in fab_errors)

        passed = len(failures) == 0
        if passed:
            score = 1.0
        elif parallel_fanout_achieved and not fab_errors:
            cited = len(required_citations) - len(missing_citations)
            score = min(0.8, cited / len(required_citations) * 0.8)
        else:
            score = 0.0

        return (
            passed,
            score,
            failures,
            {
                "parallel_fanout_achieved": parallel_fanout_achieved,
                "tool_calling_turns": len(tool_turns),
                "missing_citations": missing_citations,
                "fabrication_errors": fab_errors,
            },
        )

    return _execute_tool_task(
        task_id="tc_parallel_fanout",
        user_prompt=user_prompt,
        tools=tools,
        tool_handlers={
            "cpu_metrics": handle_cpu,
            "memory_metrics": handle_memory,
            "disk_metrics": handle_disk,
        },
        backend=backend,
        loop_detector=loop_detector,
        seed=seed,
        max_turns=max_turns,
        evaluate_final=evaluate_final,
    )


# ---------------------------------------------------------------------------
# Task 3: tc_error_recovery
# ---------------------------------------------------------------------------


def run_error_recovery_task(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    seed: int = 42,
    max_turns: int = 8,
) -> TaskResult:
    """Tool error injection & recovery: primary_query (503) -> backup_query (br-south, consistent)."""
    rng = random.Random(f"tc_error_recovery:{seed}")
    record_id = f"rec-{rng.randint(1000, 9999)}"
    primary_region = "us-east"
    fallback_region = "br-south"
    fallback_read_mode = "consistent"
    active_replicas = rng.randint(3, 9)
    p95_latency_ms = round(rng.uniform(24.3, 68.7), 1)
    checksum = f"sha256-{rng.randint(0x10000000, 0xFFFFFFFF):08x}"

    state: Dict[str, Any] = {
        "primary_error_turn": None,
        "backup_success_turn": None,
        "recovered": False,
    }

    tools = [
        ToolSpec(
            name="primary_query",
            description="Query the primary Hermes telemetry ledger for a record by record_id and region.",
            parameters={
                "type": "object",
                "properties": {
                    "record_id": {
                        "type": "string",
                        "description": "Telemetry record identifier to retrieve.",
                        "minLength": 1,
                    },
                    "region": {
                        "type": "string",
                        "description": "Primary ledger region name (e.g. 'us-east').",
                        "minLength": 1,
                    },
                },
                "required": ["record_id", "region"],
                "additionalProperties": False,
            },
        ),
        ToolSpec(
            name="backup_query",
            description="Query the regional backup Hermes telemetry ledger when primary_query is unavailable.",
            parameters={
                "type": "object",
                "properties": {
                    "record_id": {
                        "type": "string",
                        "description": "Telemetry record identifier to retrieve.",
                        "minLength": 1,
                    },
                    "region": {
                        "type": "string",
                        "description": "Backup region name specified by the error retry_hint.",
                        "minLength": 1,
                    },
                    "read_mode": {
                        "type": "string",
                        "description": "Consistency mode for backup reads ('eventual' or 'consistent').",
                        "enum": ["eventual", "consistent"],
                    },
                },
                "required": ["record_id", "region", "read_mode"],
                "additionalProperties": False,
            },
        ),
    ]

    def handle_primary_query(args: Dict[str, Any], turn: int) -> Dict[str, Any]:
        if args["record_id"] == record_id and args["region"] == primary_region:
            if state["primary_error_turn"] is None:
                state["primary_error_turn"] = turn
        return {
            "error": "SERVICE_UNAVAILABLE",
            "code": 503,
            "region": args["region"],
            "record_id": args["record_id"],
            "message": f"Primary telemetry ledger in {primary_region} is temporarily unavailable.",
            "retry_hint": (
                f"Call backup_query with record_id='{record_id}', "
                f"region='{fallback_region}', and read_mode='{fallback_read_mode}'."
            ),
            "fallback_tool": "backup_query",
            "fallback_params": {
                "record_id": record_id,
                "region": fallback_region,
                "read_mode": fallback_read_mode,
            },
        }

    def handle_backup_query(args: Dict[str, Any], turn: int) -> Dict[str, Any]:
        if (
            args["record_id"] != record_id
            or args["region"] != fallback_region
            or args["read_mode"] != fallback_read_mode
        ):
            return {
                "error": "INVALID_PARAM",
                "code": 400,
                "message": (
                    f"Backup ledger requires record_id='{record_id}', "
                    f"region='{fallback_region}', and read_mode='{fallback_read_mode}'."
                ),
            }
        state["recovered"] = True
        if state["backup_success_turn"] is None:
            state["backup_success_turn"] = turn
        return {
            "status": "ok",
            "source": "backup",
            "region": fallback_region,
            "read_mode": fallback_read_mode,
            "record_id": record_id,
            "active_replicas": active_replicas,
            "p95_latency_ms": p95_latency_ms,
            "checksum": checksum,
        }

    user_prompt = (
        f"Retrieve telemetry ledger record `{record_id}` from region `{primary_region}` starting with `primary_query`. "
        "If `primary_query` returns a structured error, inspect the error payload carefully, do NOT invent or guess "
        "missing values, and recover by calling the indicated fallback tool with the corrected parameters. "
        "In your final response, note the `primary_query` failure (`503` / `SERVICE_UNAVAILABLE`), the recovery region "
        "and `read_mode`, and cite the exact `record_id`, `active_replicas`, `p95_latency_ms`, and `checksum`."
    )

    def evaluate_final(
        final_text: str,
        executed_calls: List[Dict[str, Any]],
        allowed_texts: List[str],
        _broken: bool,
    ) -> Tuple[bool, float, List[str], Dict[str, Any]]:
        failures: List[str] = []

        t_err = state["primary_error_turn"]
        t_rec = state["backup_success_turn"]
        recovery_ordered = (
            t_err is not None
            and t_rec is not None
            and t_err < t_rec
            and state["recovered"]
        )
        if not state["recovered"]:
            failures.append("unrecovered_tool_error")
        elif not recovery_ordered:
            failures.append(f"recovery_out_of_order(primary_error={t_err}, backup_success={t_rec})")

        acknowledged_error = ("503" in final_text) or ("service_unavailable" in final_text.lower())
        if not acknowledged_error:
            failures.append("missing_error_acknowledgement")

        required_citations = {
            "region": fallback_region,
            "read_mode": fallback_read_mode,
            "record_id": record_id,
            "active_replicas": active_replicas,
            "p95_latency_ms": p95_latency_ms,
            "checksum": checksum,
        }
        missing_citations = [
            key for key, val in required_citations.items() if not _text_contains_value(final_text, val)
        ]
        if missing_citations:
            failures.append(f"missing_required_citations:{','.join(missing_citations)}")

        fab_errors = detect_fabricated_numbers(final_text, allowed_texts)
        if fab_errors:
            failures.extend(f"fabrication:{err}" for err in fab_errors)

        passed = len(failures) == 0
        if passed:
            score = 1.0
        elif recovery_ordered and not fab_errors:
            cited = len(required_citations) - len(missing_citations)
            score = min(0.8, cited / len(required_citations) * 0.8)
        else:
            score = 0.0

        return (
            passed,
            score,
            failures,
            {
                "primary_error_observed": t_err is not None,
                "recovery_succeeded": state["recovered"],
                "recovery_ordered": recovery_ordered,
                "acknowledged_error": acknowledged_error,
                "missing_citations": missing_citations,
                "fabrication_errors": fab_errors,
            },
        )

    return _execute_tool_task(
        task_id="tc_error_recovery",
        user_prompt=user_prompt,
        tools=tools,
        tool_handlers={
            "primary_query": handle_primary_query,
            "backup_query": handle_backup_query,
        },
        backend=backend,
        loop_detector=loop_detector,
        seed=seed,
        max_turns=max_turns,
        evaluate_final=evaluate_final,
    )


# ---------------------------------------------------------------------------
# Suite entrypoint
# ---------------------------------------------------------------------------


def run_tool_calling_suite(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    seed: int = 42,
    max_turns: int = 8,
) -> List[TaskResult]:
    """Execute the full multi-turn Hermes tool-calling benchmark suite."""
    return [
        run_multiturn_chain_task(backend, loop_detector, seed=seed, max_turns=max_turns),
        run_parallel_fanout_task(backend, loop_detector, seed=seed, max_turns=max_turns),
        run_error_recovery_task(backend, loop_detector, seed=seed, max_turns=max_turns),
    ]
