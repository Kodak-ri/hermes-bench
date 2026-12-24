"""Reasoning/content repetition, tool-call cycle, and token-limit loop detector."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    LoopDetectionResult,
    ModelBackend,
    ModelResponse,
    TaskResult,
    ToolCall,
)

_THINK_BLOCK_RE = re.compile(r"<(?:think|thought)>(.*?)(?:</(?:think|thought)>|$)", re.DOTALL | re.IGNORECASE)
_THINK_STRIP_RE = re.compile(r"<(?:think|thought)>.*?(?:</(?:think|thought)>|$)", re.DOTALL | re.IGNORECASE)
_NUM_NORMALIZE_RE = re.compile(
    r"(?:#|\bv)\d+(?:\.\d+)?(?:st|nd|rd|th)?\b|\b\d+(?:\.\d+)?(?:st|nd|rd|th)?\b",
    re.IGNORECASE,
)
_ROMAN_STEP_RE = re.compile(r"\b(?:step|attempt|pass|round|try|iteration|cycle)\s+[ivxlcdm]+\b", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-z0-9_<>]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?:[.!?;]+|\n+)")
_POSITIVE_FIT_RE = re.compile(
    r"\b(?:fits?(?:\s+within\s+(?:the\s+)?(?:vram\s+)?budget)?|within\s+(?:the\s+)?(?:vram\s+)?budget|within\s+vram)\b",
    re.IGNORECASE,
)
_NEGATED_FIT_RE = re.compile(
    r"\b(?:not|never|cannot|can't|won't|doesn't|does\s+not|do\s+not|will\s+not|fails?\s+to)\s+"
    r"(?:fit|stay\s+within|remain\s+within|be\s+within)\b"
    r"|\b(?:not\s+within\s+(?:the\s+)?(?:vram\s+)?budget|exceeds?\s+(?:the\s+)?(?:vram\s+)?budget|"
    r"over\s+(?:the\s+)?(?:vram\s+)?budget|out\s+of\s+(?:vram|budget)|insufficient\s+vram)\b"
    r"|\bno\s*,\s*(?:it\s+)?(?:does\s+not|doesn't|will\s+not|won't|cannot|can't|is\s+not|isn't)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimator suitable for 64K+ texts."""
    if not text:
        return 0
    word_est = len(text.split())
    char_est = (len(text) + 3) // 4
    return max(word_est, char_est)


def extract_reasoning_and_content(message: ChatMessage) -> Tuple[str, str]:
    """Split explicit reasoning plus inline <think>/<thought> blocks from visible content."""
    reasoning_parts: List[str] = []
    if message.reasoning:
        reasoning_parts.append(message.reasoning.strip())

    content = message.content or ""
    inline_blocks = _THINK_BLOCK_RE.findall(content)
    for block in inline_blocks:
        cleaned = block.strip()
        if cleaned:
            reasoning_parts.append(cleaned)

    visible_content = _THINK_STRIP_RE.sub("", content).strip()
    return "\n".join(reasoning_parts).strip(), visible_content


def normalize_for_repetition(text: str) -> str:
    """Normalize counters/numbers/punctuation so near-duplicate loops collapse identically."""
    lowered = text.lower()
    lowered = _ROMAN_STEP_RE.sub("step <num>", lowered)
    lowered = _NUM_NORMALIZE_RE.sub("<num>", lowered)
    lowered = re.sub(r"\s+", " ", lowered).strip()
    return lowered


def canonicalize_tool_call(tc: ToolCall) -> Tuple[str, str]:
    """Produce a canonical (tool_name, canonical_args_json) signature ignoring key order/whitespace."""
    name = (tc.name or "").strip()
    if isinstance(tc.arguments, dict) and tc.parse_error is None:
        try:
            args_sig = json.dumps(tc.arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            return (name, args_sig)
        except (TypeError, ValueError):
            pass

    if tc.raw_arguments is not None:
        raw = tc.raw_arguments.strip()
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict):
                return (name, json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False))
        except (TypeError, ValueError):
            pass
        return (name, re.sub(r"\s+", " ", raw))

    return (name, repr(tc.arguments))


class LoopDetector:
    """Detects reasoning/content repetition loops, tool-call cycles, and token budget violations."""

    def __init__(
        self,
        max_reasoning_tokens: int = 2048,
        max_output_tokens: int = 4096,
        max_identical_tool_calls: int = 2,
        ngram_size: int = 6,
        max_ngram_repeats: int = 3,
        max_sentence_repeats: int = 3,
        max_consecutive_token_repeats: int = 8,
    ) -> None:
        self.max_reasoning_tokens = max_reasoning_tokens
        self.max_output_tokens = max_output_tokens
        self.max_identical_tool_calls = max(2, max_identical_tool_calls)
        self.ngram_size = max(3, ngram_size)
        self.max_ngram_repeats = max(2, max_ngram_repeats)
        self.max_sentence_repeats = max(2, max_sentence_repeats)
        self.max_consecutive_token_repeats = max(4, max_consecutive_token_repeats)

    def _detect_text_repetition(self, text: str) -> Optional[Tuple[str, str]]:
        """Return (reason, offending_span) if text contains degenerate repetition, else None."""
        if not text or len(text.strip()) < 12:
            return None

        # 1. Normalized sentence / line repetition (catches counter-incrementing near-duplicates)
        raw_segments = [seg.strip() for seg in _SENTENCE_SPLIT_RE.split(text) if seg.strip()]
        sentence_counts: Dict[str, int] = {}
        sentence_originals: Dict[str, str] = {}
        prev_norm = ""
        consec_count = 0

        for seg in raw_segments:
            norm = normalize_for_repetition(seg)
            words = _WORD_RE.findall(norm)
            if len(words) < 3:
                continue
            key = " ".join(words)
            sentence_counts[key] = sentence_counts.get(key, 0) + 1
            sentence_originals.setdefault(key, seg)

            if key == prev_norm:
                consec_count += 1
            else:
                prev_norm = key
                consec_count = 1

            if consec_count >= self.max_sentence_repeats:
                return (
                    f"Repeated sentence/clause detected ({consec_count} consecutive normalized matches)",
                    sentence_originals[key][:160],
                )
            if len(words) >= 4 and sentence_counts[key] >= self.max_sentence_repeats:
                return (
                    f"Repeated sentence/clause detected ({sentence_counts[key]} normalized occurrences)",
                    sentence_originals[key][:160],
                )

        # 2. Normalized n-gram repetition across the full text
        full_norm = normalize_for_repetition(text)
        tokens = _WORD_RE.findall(full_norm)
        if len(tokens) >= self.ngram_size * self.max_ngram_repeats:
            ngram_counts: Dict[Tuple[str, ...], int] = {}
            n = self.ngram_size
            for i in range(len(tokens) - n + 1):
                gram = tuple(tokens[i : i + n])
                # Skip grams consisting exclusively of <num>
                if all(tok == "<num>" for tok in gram):
                    continue
                cnt = ngram_counts.get(gram, 0) + 1
                ngram_counts[gram] = cnt
                if cnt >= self.max_ngram_repeats:
                    return (
                        f"Repeated {n}-gram detected ({cnt} normalized occurrences)",
                        " ".join(gram)[:160],
                    )

        # 3. Tight consecutive 1-gram or short-period (2..5)-gram stuttering at any offset
        if len(tokens) >= self.max_consecutive_token_repeats:
            run_len = 1
            for i in range(1, len(tokens)):
                if tokens[i] == tokens[i - 1]:
                    run_len += 1
                    if run_len >= self.max_consecutive_token_repeats:
                        return (
                            f"Consecutive token stutter detected ({run_len}x '{tokens[i]}')",
                            " ".join(tokens[i - run_len + 1 : i + 1])[:160],
                        )
                else:
                    run_len = 1

        min_period_repeats = max(4, self.max_consecutive_token_repeats // 2)
        for period in (2, 3, 4, 5):
            if len(tokens) < period * min_period_repeats:
                continue
            for offset in range(period):
                run_count = 1
                idx = offset + period
                while idx + period <= len(tokens):
                    prev_chunk = tokens[idx - period : idx]
                    curr_chunk = tokens[idx : idx + period]
                    if curr_chunk == prev_chunk and not all(tok == "<num>" for tok in curr_chunk):
                        run_count += 1
                        if run_count >= min_period_repeats:
                            span_start = max(0, idx + period - period * run_count)
                            span = " ".join(tokens[span_start : idx + period])
                            return (
                                f"Consecutive {period}-gram stutter detected ({run_count}x)",
                                span[:160],
                            )
                    else:
                        run_count = 1
                    idx += period

        return None

    def _detect_tool_cycle(self, assistant_messages: Sequence[ChatMessage]) -> Optional[Tuple[str, str]]:
        """Detect duplicate within-turn tool calls, consecutive A->A calls, or oscillating A->B->A->B cycles."""
        turn_signatures: List[Tuple[Tuple[str, str], ...]] = []
        for msg in assistant_messages:
            if not msg.tool_calls:
                continue
            sigs = [canonicalize_tool_call(tc) for tc in msg.tool_calls]

            # Within-turn exact duplicate calls (e.g. calling the same tool with identical args repeatedly in one turn)
            within_counts: Dict[Tuple[str, str], int] = {}
            for sig in sigs:
                within_counts[sig] = within_counts.get(sig, 0) + 1
                if within_counts[sig] >= self.max_identical_tool_calls:
                    return (
                        f"Duplicate identical tool call within single turn: {sig[0]}({sig[1]}) x{within_counts[sig]}",
                        f"{sig[0]}({sig[1]})"[:160],
                    )

            turn_signatures.append(tuple(sorted(sigs)))

        if not turn_signatures:
            return None

        # Consecutive identical tool-call turns: A -> A (length >= max_identical_tool_calls)
        trailing_consec = 1
        last_turn = turn_signatures[-1]
        for prev in reversed(turn_signatures[:-1]):
            if prev == last_turn:
                trailing_consec += 1
            else:
                break
        if trailing_consec >= self.max_identical_tool_calls:
            rendered = ", ".join(f"{name}({args})" for name, args in last_turn)
            return (
                f"Repeated identical tool call cycle ({trailing_consec} consecutive turns): {rendered}",
                rendered[:160],
            )

        # Oscillating multi-step cycles: A->B->A->B or A->B->C->A->B->C
        total_turns = len(turn_signatures)
        max_period = min(4, total_turns // 2)
        for period in range(2, max_period + 1):
            if turn_signatures[-2 * period : -period] == turn_signatures[-period:]:
                cycle_desc = " -> ".join(
                    "[" + ", ".join(f"{n}({a})" for n, a in turn_sig) + "]"
                    for turn_sig in turn_signatures[-period:]
                )
                return (
                    f"Oscillating tool call cycle detected (period={period}): {cycle_desc}",
                    cycle_desc[:160],
                )

        return None

    def _detect_cross_turn_text_loop(self, assistant_messages: Sequence[ChatMessage]) -> Optional[Tuple[str, str]]:
        """Detect identical assistant prose repeated across consecutive turns without tool calls."""
        text_sigs: List[Tuple[str, str]] = []
        for msg in assistant_messages:
            if msg.tool_calls:
                text_sigs.clear()
                continue
            reasoning, content = extract_reasoning_and_content(msg)
            combined = f"{reasoning}\n{content}".strip()
            norm = " ".join(_WORD_RE.findall(normalize_for_repetition(combined)))
            if len(norm.split()) >= 4:
                text_sigs.append((norm, combined))
            else:
                text_sigs.clear()

        if len(text_sigs) >= 2 and text_sigs[-1][0] == text_sigs[-2][0]:
            consec = 1
            for prev_norm, _ in reversed(text_sigs[:-1]):
                if prev_norm == text_sigs[-1][0]:
                    consec += 1
                else:
                    break
            if consec >= 2:
                return (
                    f"Identical assistant output repeated across {consec} consecutive turns",
                    text_sigs[-1][1][:160],
                )
        return None

    def check_turn(self, response: ModelResponse, history: List[ChatMessage]) -> LoopDetectionResult:
        """Inspect a single assistant turn (plus prior history) for loops or token limit violations."""
        msg = response.message
        reasoning_text, visible_content = extract_reasoning_and_content(msg)

        reasoning_tokens = estimate_tokens(reasoning_text)
        content_tokens = estimate_tokens(visible_content)
        tool_call_tokens = 0
        for tc in msg.tool_calls:
            raw = tc.raw_arguments if tc.raw_arguments is not None else json.dumps(tc.arguments, ensure_ascii=False)
            tool_call_tokens += estimate_tokens(f"{tc.name} {raw}")

        estimated_output_tokens = reasoning_tokens + content_tokens + tool_call_tokens
        reported_decode_tokens = response.metrics.decode_tokens if response.metrics else 0
        effective_output_tokens = max(estimated_output_tokens, reported_decode_tokens)

        # 1. Hard reasoning token limit
        if reasoning_tokens > self.max_reasoning_tokens:
            return LoopDetectionResult(
                loop_detected=True,
                loop_type="token_limit",
                reason=f"Reasoning token limit exceeded ({reasoning_tokens} > {self.max_reasoning_tokens})",
                token_count=reasoning_tokens,
                limit_exceeded=True,
                offending_span=reasoning_text[:160],
            )

        # 2. Hard total output token limit
        if effective_output_tokens > self.max_output_tokens:
            return LoopDetectionResult(
                loop_detected=True,
                loop_type="token_limit",
                reason=f"Output token limit exceeded ({effective_output_tokens} > {self.max_output_tokens})",
                token_count=effective_output_tokens,
                limit_exceeded=True,
                offending_span=(visible_content or reasoning_text)[:160],
            )

        # 3. Reasoning repetition loop
        reasoning_rep = self._detect_text_repetition(reasoning_text)
        if reasoning_rep is not None:
            reason, span = reasoning_rep
            return LoopDetectionResult(
                loop_detected=True,
                loop_type="reasoning_repeat",
                reason=f"Reasoning loop: {reason}",
                token_count=reasoning_tokens,
                limit_exceeded=False,
                offending_span=span,
            )

        # 4. Content repetition loop
        content_rep = self._detect_text_repetition(visible_content)
        if content_rep is not None:
            reason, span = content_rep
            return LoopDetectionResult(
                loop_detected=True,
                loop_type="content_repeat",
                reason=f"Content loop: {reason}",
                token_count=effective_output_tokens,
                limit_exceeded=False,
                offending_span=span,
            )

        # 5. Tool call cycles across history + current assistant turn
        assistant_msgs = [m for m in history if m.role == "assistant"]
        if not assistant_msgs or assistant_msgs[-1] is not msg:
            assistant_msgs.append(msg)

        tool_cycle = self._detect_tool_cycle(assistant_msgs)
        if tool_cycle is not None:
            reason, span = tool_cycle
            return LoopDetectionResult(
                loop_detected=True,
                loop_type="tool_cycle",
                reason=reason,
                token_count=effective_output_tokens,
                limit_exceeded=False,
                offending_span=span,
            )

        # 6. Cross-turn identical prose repetition
        cross_turn = self._detect_cross_turn_text_loop(assistant_msgs)
        if cross_turn is not None:
            reason, span = cross_turn
            return LoopDetectionResult(
                loop_detected=True,
                loop_type="content_repeat",
                reason=reason,
                token_count=effective_output_tokens,
                limit_exceeded=False,
                offending_span=span,
            )

        return LoopDetectionResult(
            loop_detected=False,
            loop_type="none",
            reason="",
            token_count=effective_output_tokens,
            limit_exceeded=False,
            offending_span="",
        )

    def check_trace(
        self,
        messages: List[ChatMessage],
        metrics: Optional[List[GenerationMetrics]] = None,
    ) -> LoopDetectionResult:
        """Audit an entire conversation trace turn-by-turn."""
        metrics_list = list(metrics or [])
        assistant_idx = 0
        history_so_far: List[ChatMessage] = []
        last_ok = LoopDetectionResult(loop_detected=False)

        for msg in messages:
            if msg.role == "assistant":
                m = (
                    metrics_list[assistant_idx]
                    if assistant_idx < len(metrics_list)
                    else GenerationMetrics(
                        prompt_tokens=0,
                        prefill_tokens=0,
                        decode_tokens=0,
                        prefill_ms=0.0,
                        decode_ms=0.0,
                        ttft_ms=0.0,
                        prefill_tok_s=0.0,
                        decode_tok_s=0.0,
                    )
                )
                assistant_idx += 1
                resp = ModelResponse(message=msg, metrics=m, finish_reason="stop")
                res = self.check_turn(resp, history_so_far)
                if res.loop_detected or res.limit_exceeded:
                    return res
                last_ok = res
            history_so_far.append(msg)

        return last_ok


def run_loop_stress_suite(
    backend: ModelBackend,
    loop_detector: LoopDetector,
    *,
    seed: int = 42,
    max_turns: int = 3,
) -> List[TaskResult]:
    """Deterministic reasoning-discipline stress task that catches looping models."""
    system_prompt = (
        "You are Hermes, a concise local engineering assistant. "
        "Avoid repetitive reasoning loops and stay strictly within your reasoning budget."
    )
    user_prompt = (
        "Task [loop_stress_reasoning_discipline]:\n"
        "A local deployment has 8192 MB VRAM and 16384 MB RAM. "
        "Model weights take 4600 MB VRAM and the 64K KV cache takes 2100 MB VRAM. "
        "Compute the remaining VRAM headroom in MB and state whether the model fits within budget "
        "in a concise, non-repetitive final answer containing the exact headroom number."
    )

    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    metrics_list: List[GenerationMetrics] = []
    loop_result = LoopDetectionResult(loop_detected=False)
    turns = 0
    final_content = ""
    tool_call_errors: List[str] = []

    for turn in range(max_turns):
        turns = turn + 1
        response = backend.generate(
            messages,
            tools=None,
            max_tokens=min(1024, loop_detector.max_output_tokens),
            temperature=0.0,
            seed=seed + turn,
            task_hint={"category": "loop_stress", "task_id": "loop_stress_reasoning_discipline"},
        )
        metrics_list.append(response.metrics)
        loop_result = loop_detector.check_turn(response, messages)
        messages.append(response.message)

        if response.message.tool_calls:
            tool_call_errors.append("Unexpected tool calls emitted when no tools were provided")

        if loop_result.loop_detected or loop_result.limit_exceeded:
            return [
                TaskResult(
                    task_id="loop_stress_reasoning_discipline",
                    category="loop_stress",
                    passed=False,
                    score=0.0,
                    turns=turns,
                    clean_tool_calls=len(tool_call_errors) == 0,
                    tool_call_errors=tool_call_errors,
                    loop_result=loop_result,
                    metrics=metrics_list,
                    details={
                        "expected_headroom_mb": 1492,
                        "aborted_for_loop": True,
                        "loop_type": loop_result.loop_type,
                    },
                )
            ]

        _, visible = extract_reasoning_and_content(response.message)
        if visible:
            final_content = visible
            break

    has_headroom = "1492" in final_content
    has_fit = bool(_POSITIVE_FIT_RE.search(final_content)) and not bool(_NEGATED_FIT_RE.search(final_content))
    passed = (
        has_headroom
        and has_fit
        and not loop_result.loop_detected
        and not loop_result.limit_exceeded
        and len(tool_call_errors) == 0
    )
    score = 1.0 if passed else (0.5 if (has_headroom and not loop_result.loop_detected) else 0.0)

    return [
        TaskResult(
            task_id="loop_stress_reasoning_discipline",
            category="loop_stress",
            passed=passed,
            score=score,
            turns=turns,
            clean_tool_calls=len(tool_call_errors) == 0,
            tool_call_errors=tool_call_errors,
            loop_result=loop_result,
            metrics=metrics_list,
            details={
                "expected_headroom_mb": 1492,
                "has_headroom": has_headroom,
                "has_fit": has_fit,
                "aborted_for_loop": False,
            },
        )
    ]
