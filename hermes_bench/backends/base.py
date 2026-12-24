"""OpenAI-compatible pure-stdlib HTTP/SSE backend and generation metrics helpers."""

from __future__ import annotations

import json
import math
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

from hermes_bench.loop_detector import estimate_tokens
from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    ModelResponse,
    ToolCall,
    ToolSpec,
)


def estimate_messages_tokens(messages: List[ChatMessage], tools: Optional[List[ToolSpec]] = None) -> int:
    """Estimate total prompt/context tokens across messages and tool specifications."""
    total = 0
    for msg in messages:
        total += 4  # role/framing overhead
        total += estimate_tokens(msg.content)
        if msg.reasoning:
            total += estimate_tokens(msg.reasoning)
        for tc in msg.tool_calls:
            raw = tc.raw_arguments if tc.raw_arguments is not None else json.dumps(tc.arguments, ensure_ascii=False)
            total += estimate_tokens(f"{tc.name} {raw}")
    if tools:
        for spec in tools:
            total += estimate_tokens(spec.name) + estimate_tokens(spec.description)
            total += estimate_tokens(json.dumps(spec.parameters, sort_keys=True, ensure_ascii=False))
    return max(1, total)


def build_generation_metrics(
    *,
    prompt_tokens: int,
    decode_tokens: int,
    prefill_ms: float,
    decode_ms: float,
    ttft_ms: Optional[float] = None,
    context_tokens: Optional[int] = None,
    chunk_decode_tok_s: Optional[List[float]] = None,
) -> GenerationMetrics:
    """Build a consistent GenerationMetrics record with separated prefill and decode rates."""
    prefill_tokens = max(0, int(prompt_tokens))
    dec_tokens = max(0, int(decode_tokens))
    p_ms = max(0.001, float(prefill_ms))
    d_ms = max(0.001, float(decode_ms)) if dec_tokens > 0 else 0.0
    effective_ttft = p_ms if ttft_ms is None else max(0.001, float(ttft_ms))

    prefill_tok_s = (prefill_tokens / (p_ms / 1000.0)) if prefill_tokens > 0 else 0.0
    decode_tok_s = (dec_tokens / (d_ms / 1000.0)) if (dec_tokens > 0 and d_ms > 0.0) else 0.0
    ctx = int(context_tokens) if context_tokens is not None else prefill_tokens

    chunks = [round(float(x), 3) for x in (chunk_decode_tok_s or [])]
    if not chunks and decode_tok_s > 0.0:
        chunks = [round(decode_tok_s, 3)]

    return GenerationMetrics(
        prompt_tokens=prefill_tokens,
        prefill_tokens=prefill_tokens,
        decode_tokens=dec_tokens,
        prefill_ms=round(p_ms, 3),
        decode_ms=round(d_ms, 3),
        ttft_ms=round(effective_ttft, 3),
        prefill_tok_s=round(prefill_tok_s, 3),
        decode_tok_s=round(decode_tok_s, 3),
        context_tokens=ctx,
        chunk_decode_tok_s=chunks,
    )


def _serialize_message(msg: ChatMessage) -> Dict[str, Any]:
    payload: Dict[str, Any] = {"role": msg.role, "content": msg.content}
    if msg.name:
        payload["name"] = msg.name
    if msg.tool_call_id:
        payload["tool_call_id"] = msg.tool_call_id
    if msg.tool_calls:
        payload["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.name,
                    "arguments": (
                        tc.raw_arguments
                        if tc.raw_arguments is not None
                        else json.dumps(tc.arguments, ensure_ascii=False)
                    ),
                },
            }
            for tc in msg.tool_calls
        ]
    return payload


def _serialize_tool(spec: ToolSpec) -> Dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        },
    }


def _parse_tool_call_obj(raw_tc: Dict[str, Any], fallback_idx: int) -> ToolCall:
    tc_id = str(raw_tc.get("id") or f"call_{fallback_idx}")
    fn = raw_tc.get("function") or {}
    name = str(fn.get("name") or "")
    raw_args = fn.get("arguments")
    if isinstance(raw_args, dict):
        return ToolCall(id=tc_id, name=name, arguments=raw_args, raw_arguments=json.dumps(raw_args))

    raw_str = "" if raw_args is None else str(raw_args)
    try:
        parsed = json.loads(raw_str) if raw_str.strip() else {}
        if not isinstance(parsed, dict):
            return ToolCall(
                id=tc_id,
                name=name,
                arguments={},
                raw_arguments=raw_str,
                parse_error=f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}",
            )
        return ToolCall(id=tc_id, name=name, arguments=parsed, raw_arguments=raw_str, parse_error=None)
    except json.JSONDecodeError as exc:
        return ToolCall(
            id=tc_id,
            name=name,
            arguments={},
            raw_arguments=raw_str,
            parse_error=f"Malformed JSON arguments: {exc}",
        )


DEFAULT_TIMEOUT_S = 600.0


class OpenAICompatibleBackend:
    """Pure-stdlib OpenAI-compatible HTTP client (llama.cpp server, vLLM, Ollama, etc.).

    ``timeout_s`` defaults to 600s: a 64K prefill plus a 512-1024 token
    sustained decode on an 8 GB card legitimately takes minutes, so the old
    120s default aborted valid runs. It is the per-request socket timeout
    handed to ``urllib.request.urlopen``.
    """

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080/v1",
        model: str = "local-model",
        api_key: Optional[str] = None,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        stream: bool = True,
        chunk_window_tokens: int = 32,
        name: Optional[str] = None,
    ) -> None:
        if (
            isinstance(timeout_s, bool)
            or not isinstance(timeout_s, (int, float))
            or not math.isfinite(float(timeout_s))
            or float(timeout_s) <= 0.0
        ):
            raise ValueError("timeout_s must be a positive finite number of seconds.")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.stream = stream
        self.chunk_window_tokens = max(4, chunk_window_tokens)
        self.name = name or f"openai_compat:{model}"

    def _build_request(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]],
        *,
        max_tokens: int,
        temperature: float,
        seed: int,
    ) -> urllib.request.Request:
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": [_serialize_message(m) for m in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": self.stream,
        }
        if self.stream:
            body["stream_options"] = {"include_usage": True}
        if tools:
            body["tools"] = [_serialize_tool(t) for t in tools]
            body["tool_choice"] = "auto"

        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if self.stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"
        data = json.dumps(body).encode("utf-8")
        return urllib.request.Request(url=url, data=data, headers=headers, method="POST")

    def _consume_sse(
        self,
        resp_stream: Any,
        t_start: float,
    ) -> Tuple[str, str, List[ToolCall], str, Optional[Dict[str, Any]], Optional[Dict[str, Any]], float, float, List[float]]:
        content_parts: List[str] = []
        reasoning_parts: List[str] = []
        tool_accum: Dict[int, Dict[str, Any]] = {}
        finish_reason = "stop"
        usage: Optional[Dict[str, Any]] = None
        timings: Optional[Dict[str, Any]] = None

        t_first_token: Optional[float] = None
        t_window_start: Optional[float] = None
        window_tokens = 0
        chunk_rates: List[float] = []

        for raw_line in resp_stream:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                break
            try:
                chunk = json.loads(payload_str)
            except json.JSONDecodeError:
                continue

            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            if isinstance(chunk.get("timings"), dict):
                timings = chunk["timings"]

            choices = chunk.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            if choice.get("finish_reason"):
                finish_reason = str(choice["finish_reason"])
            delta = choice.get("delta") or {}

            delta_emitted_tokens = 0
            c_piece = delta.get("content")
            if isinstance(c_piece, str) and c_piece:
                content_parts.append(c_piece)
                delta_emitted_tokens += max(1, estimate_tokens(c_piece))

            r_piece = delta.get("reasoning_content")
            if r_piece is None:
                r_piece = delta.get("reasoning")
            if isinstance(r_piece, str) and r_piece:
                reasoning_parts.append(r_piece)
                delta_emitted_tokens += max(1, estimate_tokens(r_piece))

            tc_deltas = delta.get("tool_calls") or []
            for tc_delta in tc_deltas:
                idx = int(tc_delta.get("index", 0))
                slot = tool_accum.setdefault(
                    idx,
                    {"id": "", "function": {"name": "", "arguments": ""}},
                )
                if tc_delta.get("id"):
                    slot["id"] = str(tc_delta["id"])
                fn_delta = tc_delta.get("function") or {}
                if fn_delta.get("name"):
                    slot["function"]["name"] += str(fn_delta["name"])
                    delta_emitted_tokens += 1
                if fn_delta.get("arguments"):
                    arg_chunk = str(fn_delta["arguments"])
                    slot["function"]["arguments"] += arg_chunk
                    delta_emitted_tokens += max(1, estimate_tokens(arg_chunk))

            if delta_emitted_tokens > 0:
                now = time.perf_counter()
                if t_first_token is None:
                    t_first_token = now
                    t_window_start = now
                window_tokens += delta_emitted_tokens
                if t_window_start is not None and window_tokens >= self.chunk_window_tokens:
                    elapsed = max(1e-4, now - t_window_start)
                    chunk_rates.append(round(window_tokens / elapsed, 3))
                    t_window_start = now
                    window_tokens = 0

        t_end = time.perf_counter()
        if t_first_token is None:
            t_first_token = t_end
        elif t_window_start is not None and window_tokens > 0:
            elapsed = max(1e-4, t_end - t_window_start)
            chunk_rates.append(round(window_tokens / elapsed, 3))

        parsed_calls = [
            _parse_tool_call_obj(tool_accum[idx], idx)
            for idx in sorted(tool_accum.keys())
        ]
        ttft_ms = max(0.001, (t_first_token - t_start) * 1000.0)
        decode_ms = max(0.001, (t_end - t_first_token) * 1000.0)
        return (
            "".join(content_parts),
            "".join(reasoning_parts),
            parsed_calls,
            finish_reason,
            usage,
            timings,
            ttft_ms,
            decode_ms,
            chunk_rates,
        )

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
        del task_hint  # Real HTTP backends never inspect task_hint
        est_prompt = estimate_messages_tokens(messages, tools)
        req = self._build_request(
            messages,
            tools,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
        t_start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                if self.stream:
                    (
                        content,
                        reasoning,
                        tool_calls,
                        finish_reason,
                        usage,
                        timings,
                        ttft_ms,
                        decode_ms,
                        chunk_rates,
                    ) = self._consume_sse(resp, t_start)
                    prefill_ms = ttft_ms
                else:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                    t_end = time.perf_counter()
                    total_ms = max(0.001, (t_end - t_start) * 1000.0)
                    data = json.loads(raw_body)
                    usage = data.get("usage")
                    timings = data.get("timings")
                    choice = (data.get("choices") or [{}])[0]
                    finish_reason = str(choice.get("finish_reason") or "stop")
                    raw_msg = choice.get("message") or {}
                    content = str(raw_msg.get("content") or "")
                    reasoning = str(raw_msg.get("reasoning_content") or raw_msg.get("reasoning") or "")
                    tool_calls = [
                        _parse_tool_call_obj(tc, idx)
                        for idx, tc in enumerate(raw_msg.get("tool_calls") or [])
                    ]
                    if isinstance(timings, dict) and timings.get("prompt_ms") and timings.get("predicted_ms"):
                        prefill_ms = float(timings["prompt_ms"])
                        decode_ms = float(timings["predicted_ms"])
                        ttft_ms = prefill_ms
                    else:
                        prefill_ms = total_ms * 0.35
                        decode_ms = total_ms * 0.65
                        ttft_ms = prefill_ms
                    chunk_rates = []
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            elapsed_ms = max(0.001, (time.perf_counter() - t_start) * 1000.0)
            return ModelResponse(
                message=ChatMessage(role="assistant", content=f"Backend error: {exc}"),
                metrics=build_generation_metrics(
                    prompt_tokens=est_prompt,
                    decode_tokens=0,
                    prefill_ms=elapsed_ms,
                    decode_ms=0.0,
                    ttft_ms=elapsed_ms,
                    context_tokens=est_prompt,
                ),
                finish_reason="error",
                raw_text=str(exc),
            )

        # Prefer authoritative server usage/timings when available
        prompt_tokens = est_prompt
        if isinstance(usage, dict) and usage.get("prompt_tokens"):
            prompt_tokens = int(usage["prompt_tokens"])
        elif isinstance(timings, dict) and timings.get("prompt_n"):
            prompt_tokens = int(timings["prompt_n"])

        est_decode = estimate_tokens(content) + estimate_tokens(reasoning)
        for tc in tool_calls:
            est_decode += estimate_tokens(f"{tc.name} {tc.raw_arguments or json.dumps(tc.arguments)}")
        decode_tokens = max(1, est_decode) if (content or reasoning or tool_calls) else 0
        if isinstance(usage, dict) and usage.get("completion_tokens"):
            decode_tokens = int(usage["completion_tokens"])
        elif isinstance(timings, dict) and timings.get("predicted_n"):
            decode_tokens = int(timings["predicted_n"])

        if isinstance(timings, dict):
            if timings.get("prompt_ms"):
                prefill_ms = float(timings["prompt_ms"])
                ttft_ms = prefill_ms
            if timings.get("predicted_ms"):
                decode_ms = float(timings["predicted_ms"])

        metrics = build_generation_metrics(
            prompt_tokens=prompt_tokens,
            decode_tokens=decode_tokens,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            ttft_ms=ttft_ms,
            context_tokens=prompt_tokens,
            chunk_decode_tok_s=chunk_rates or None,
        )
        return ModelResponse(
            message=ChatMessage(
                role="assistant",
                content=content,
                reasoning=reasoning,
                tool_calls=tool_calls,
            ),
            metrics=metrics,
            finish_reason=finish_reason,
            raw_text=content,
        )
