"""64K long-context needle-in-a-haystack and cross-needle synthesis benchmark suite."""

from __future__ import annotations

import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    LoopDetectionResult,
    ModelBackend,
    TaskResult,
)

DEFAULT_DEPTHS: Tuple[float, ...] = (0.05, 0.25, 0.50, 0.75, 0.95)
MULTI_NEEDLE_DEPTHS: Tuple[float, float, float] = (0.10, 0.50, 0.90)
MULTI_DISTRACTOR_DEPTHS: Tuple[float, float, float] = (0.22, 0.65, 0.80)

# Long sustained-decode task: one generation of 512-1024 tokens at 64K
# context. Short needle answers (~40 tokens) cannot prove sustained
# throughput, so the decode gate is fed exclusively by this task.
SUSTAINED_DECODE_MIN_TOKENS = 512
SUSTAINED_DECODE_TARGET_TOKENS = 768
SUSTAINED_DECODE_MAX_TOKENS = 1024
SUSTAINED_DECODE_MARKER = "SUSTAINED_DECODE_64K"

_THINK_STRIP_RE = re.compile(r"<(?:think|thought)>.*?(?:</(?:think|thought)>|$)", re.DOTALL | re.IGNORECASE)

_LOG_COMPONENTS = (
    "kv_pager",
    "scheduler",
    "tool_sandbox",
    "quant_loader",
    "router_mesh",
    "telemetry_bus",
    "context_packer",
    "vram_guard",
)
_LOG_SUBSYSTEMS = (
    "kv-cache-evictor",
    "paged-attn-pool",
    "tool-schema-validator",
    "context-window-router",
    "vram-budget-controller",
    "speculative-prefill-engine",
    "quant-dequant-pipeline",
    "agent-session-broker",
)
_LOG_TEMPLATES = (
    (
        "[{ts}] [HERMES-TELEMETRY] seq={seq:06d} node=worker-{node:02d} shard=kv-{shard:02d} "
        "component={comp} level=INFO msg=\"Compacted {blocks} cold KV cache pages in tier-1 VRAM "
        "pool on RTX3060Ti; active_ctx={ctx} vram_mb={vram} ram_mb={ram} prefill_ms={pms:.1f} "
        "decode_ms={dms:.1f} status=NOMINAL\""
    ),
    (
        "[{ts}] [HERMES-ARCH-NOTE] seq={seq:06d} node=worker-{node:02d} shard=kv-{shard:02d} "
        "component={comp} level=DEBUG msg=\"Verified deterministic seed alignment across ring "
        "buffer slot {slot}; queue_depth={qdepth} cache_hit_rate={hit:.3f} pinned_mb={vram} "
        "host_ram_mb={ram} dispatch_mode=STREAMING\""
    ),
    (
        "[{ts}] [HERMES-DISPATCH] seq={seq:06d} node=worker-{node:02d} shard=kv-{shard:02d} "
        "component={comp} level=INFO msg=\"Completed batch prefill checkpoint for local agent "
        "turn window; prompt_chunks={blocks} sustained_tok_s={tps:.2f} pressure_vram_mb={vram} "
        "pressure_ram_mb={ram} guard=OK\""
    ),
    (
        "[{ts}] [HERMES-STORAGE] seq={seq:06d} node=worker-{node:02d} shard=kv-{shard:02d} "
        "component={comp} level=INFO msg=\"Flushed WAL snapshot for workspace sandbox session "
        "slot={slot} checksum_ok=true bytes_written={bytes_w} elapsed_ms={dms:.1f} "
        "queue_depth={qdepth} policy=READ_ONLY_TESTS\""
    ),
)


def estimate_tokens(text: str) -> int:
    """Fast, deterministic token estimator aligned with loop_detector.estimate_tokens."""
    if not text:
        return 0
    word_est = len(text.split())
    char_est = (len(text) + 3) // 4
    return max(word_est, char_est)


def _strip_reasoning_blocks(text: str) -> str:
    return _THINK_STRIP_RE.sub("", text or "").strip()


def _tail_min_decode_tok_s(metrics: GenerationMetrics) -> float:
    """Minimum per-window decode rate over the tail (second half) windows.

    A fast opening burst cannot hide late throttling: the sustained rate is
    the slowest tail window, capped by the physical overall timing
    ``decode_tokens / decode_ms`` so reported windows cannot be inflated.
    """
    if metrics.decode_tokens <= 0 or metrics.decode_ms <= 0:
        return 0.0
    timing_tok_s = float(metrics.decode_tokens) / (float(metrics.decode_ms) / 1000.0)
    chunks = [float(c) for c in (metrics.chunk_decode_tok_s or []) if c is not None]
    if chunks:
        if any(c <= 0.0 for c in chunks):
            return 0.0
        tail = chunks[len(chunks) // 2 :] if len(chunks) >= 2 else chunks
        reported = min(min(tail), sum(chunks) / len(chunks))
    else:
        reported = float(metrics.decode_tok_s)
        if reported <= 0.0:
            return 0.0
    return round(min(reported, timing_tok_s), 4)


def _compute_sustained_decode_tok_s(metrics: GenerationMetrics) -> float:
    """Sustained decode throughput = tail-window minimum (see _tail_min_decode_tok_s)."""
    return _tail_min_decode_tok_s(metrics)


def _hex_code(rng: random.Random, length: int) -> str:
    alphabet = "0123456789ABCDEF"
    return "".join(rng.choice(alphabet) for _ in range(length))


def _make_filler_line(rng: random.Random, seq: int, target_ctx: int) -> str:
    day = 1 + (seq // 86400) % 28
    hour = (seq // 3600) % 24
    minute = (seq // 60) % 60
    second = seq % 60
    ts = f"2026-11-{day:02d}T{hour:02d}:{minute:02d}:{second:02d}Z"
    template = _LOG_TEMPLATES[seq % len(_LOG_TEMPLATES)]
    return template.format(
        ts=ts,
        seq=seq,
        node=1 + (seq % 12),
        shard=1 + (seq % 16),
        comp=_LOG_COMPONENTS[(seq + rng.randrange(len(_LOG_COMPONENTS))) % len(_LOG_COMPONENTS)],
        blocks=32 + rng.randrange(256),
        ctx=target_ctx,
        vram=5400 + rng.randrange(2100),
        ram=8800 + rng.randrange(4200),
        pms=120.0 + rng.random() * 240.0,
        dms=35.0 + rng.random() * 45.0,
        slot=rng.randrange(1024),
        qdepth=rng.randrange(32),
        hit=0.72 + rng.random() * 0.27,
        tps=16.0 + rng.random() * 14.0,
        bytes_w=4096 + rng.randrange(65536),
    )


def generate_haystack(
    target_tokens: int,
    needles: Sequence[Tuple[float, str]],
    *,
    seed: int = 42,
    overhead_tokens: int = 0,
) -> Tuple[str, Dict[str, Any]]:
    """Deterministically build a realistic Hermes log haystack hitting target_tokens (+/-2%).

    Args:
        target_tokens: Total prompt token target (including overhead_tokens).
        needles: Sequence of (depth_fraction_0_to_1, needle_line) pairs to embed.
        seed: RNG seed for full reproducibility.
        overhead_tokens: Estimated tokens of surrounding system/user wrapper text.

    Returns:
        (haystack_text, metadata) where metadata includes actual_depths, haystack_tokens,
        and generation_ms.
    """
    t0 = time.perf_counter()
    rng = random.Random(seed)

    haystack_budget = max(64, int(target_tokens) - int(overhead_tokens))
    ordered_needles = sorted(
        [(min(1.0, max(0.0, float(d))), text.strip()) for d, text in needles],
        key=lambda item: item[0],
    )

    needle_token_costs = [estimate_tokens(text) for _, text in ordered_needles]
    total_needle_tokens = sum(needle_token_costs)
    filler_budget = max(0, haystack_budget - total_needle_tokens)

    # Pre-build filler lines until filler_budget is reached.
    # For our structured log lines, char_est == (len(line) + 3) // 4 dominates word_est,
    # so incremental character tracking is O(1) per line and hits target_tokens within <0.5%.
    target_filler_chars = filler_budget * 4
    filler_lines: List[str] = []
    filler_chars = 0
    seq = 1

    while filler_chars < target_filler_chars:
        line = _make_filler_line(rng, seq, target_tokens)
        seq += 1
        remaining_chars = target_filler_chars - filler_chars
        if len(line) + 1 > remaining_chars and filler_lines:
            # Fine-tune final line to land tightly on the token target without truncation mid-token.
            if remaining_chars >= 48:
                pad_words = max(1, (remaining_chars - 36) // 8)
                tail_line = (
                    f"[2026-11-28T23:59:59Z] [HERMES-PAD] "
                    + " ".join(f"s{i:04d}=ok" for i in range(pad_words))
                )
                filler_lines.append(tail_line[:remaining_chars])
                filler_chars += len(filler_lines[-1]) + 1
            break
        filler_lines.append(line)
        filler_chars += len(line) + 1

    # Compute cumulative char positions across filler lines so each needle lands at exact depth.
    needle_targets: List[Tuple[int, float, str]] = []
    for depth, needle_text in ordered_needles:
        target_char_pos = int(round(depth * filler_chars))
        needle_targets.append((target_char_pos, depth, needle_text))

    assembled: List[str] = []
    actual_depths: List[Dict[str, Any]] = []
    n_idx = 0
    cur_filler_chars = 0
    cur_total_chars = 0

    for line in filler_lines:
        while n_idx < len(needle_targets) and cur_filler_chars >= needle_targets[n_idx][0]:
            _, req_depth, n_text = needle_targets[n_idx]
            actual_depths.append(
                {
                    "requested_depth": req_depth,
                    "char_offset": cur_total_chars,
                    "needle_preview": n_text[:160],
                }
            )
            assembled.append(n_text)
            cur_total_chars += len(n_text) + 1
            n_idx += 1

        assembled.append(line)
        cur_filler_chars += len(line) + 1
        cur_total_chars += len(line) + 1

    # Append any remaining needles (e.g., depth == 1.0) at the tail.
    while n_idx < len(needle_targets):
        _, req_depth, n_text = needle_targets[n_idx]
        actual_depths.append(
            {
                "requested_depth": req_depth,
                "char_offset": cur_total_chars,
                "needle_preview": n_text[:160],
            }
        )
        assembled.append(n_text)
        cur_total_chars += len(n_text) + 1
        n_idx += 1

    haystack_text = "\n".join(assembled)
    total_chars = max(1, len(haystack_text))
    for entry in actual_depths:
        entry["actual_depth"] = round(entry["char_offset"] / total_chars, 4)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return haystack_text, {
        "haystack_tokens": estimate_tokens(haystack_text),
        "haystack_chars": len(haystack_text),
        "lines_count": len(assembled),
        "actual_depths": actual_depths,
        "generation_ms": elapsed_ms,
    }


def _context_label(target_context_tokens: int) -> str:
    if target_context_tokens % 1024 == 0:
        return f"{target_context_tokens // 1024}k"
    return str(target_context_tokens)


def _contains_exact_token(text: str, needle: str) -> bool:
    """Match an exact identifier/number token without partial substring false positives."""
    pattern = rf"(?<![A-Za-z0-9_-]){re.escape(needle)}(?![A-Za-z0-9_-])"
    return re.search(pattern, text) is not None


def _run_single_needle_task(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    target_context_tokens: int,
    depth: float,
    seed: int,
    task_index: int,
) -> TaskResult:
    rng = random.Random(seed + 1009 * (task_index + 1) + int(round(depth * 1000)))
    depth_pct = int(round(depth * 100))
    label = _context_label(target_context_tokens)
    task_id = f"lc_{label}_d{depth_pct:02d}"

    record_id = f"AUD-{depth_pct:02d}-{_hex_code(rng, 4)}"
    subsystem = _LOG_SUBSYSTEMS[(task_index + rng.randrange(len(_LOG_SUBSYSTEMS))) % len(_LOG_SUBSYSTEMS)]
    verification_code = f"HRM-{_hex_code(rng, 4)}-{_hex_code(rng, 4)}"
    token_quota = str(16384 + rng.randrange(1, 16) * 2048)

    target_needle = (
        f"[HERMES-AUDIT-RECORD] record_id={record_id} | subsystem={subsystem} | "
        f"verification_code={verification_code} | token_quota={token_quota} | status=ACTIVE"
    )

    # Plant two distractors with distinct record_ids and non-ACTIVE statuses at other depths.
    distractor_specs: List[Tuple[float, str, str]] = []
    for d_idx, (offset, status_tag) in enumerate(((0.33, "ARCHIVED"), (0.67, "SUPERSEDED")), start=1):
        d_depth = round(0.05 + ((depth + offset) % 0.90), 3)
        if abs(d_depth - depth) < 0.08:
            d_depth = round(0.15 if depth > 0.5 else 0.85, 3)
        d_record_id = f"AUD-{depth_pct:02d}-D{d_idx}{_hex_code(rng, 2)}"
        d_sub = _LOG_SUBSYSTEMS[(task_index + d_idx + 2) % len(_LOG_SUBSYSTEMS)]
        d_code = f"HRM-{_hex_code(rng, 4)}-{_hex_code(rng, 4)}"
        d_quota = str(8192 + rng.randrange(1, 8) * 1024)
        d_line = (
            f"[HERMES-AUDIT-RECORD] record_id={d_record_id} | subsystem={d_sub} | "
            f"verification_code={d_code} | token_quota={d_quota} | status={status_tag}"
        )
        distractor_specs.append((d_depth, d_line, d_code))

    system_prompt = (
        "You are Hermes, a high-precision local engineering assistant evaluating long-context memory. "
        "Read the entire log archive carefully, extract ONLY the requested ACTIVE audit record, "
        "and answer concisely without fabricating values or repeating yourself."
    )
    user_prefix = (
        "Below is a Hermes runtime engineering log archive. "
        "Locate the exact target audit record requested at the end.\n\n"
        "<HERMES_LOG_ARCHIVE>\n"
    )
    user_suffix = (
        "\n</HERMES_LOG_ARCHIVE>\n\n"
        "QUESTION:\n"
        f"Locate the [HERMES-AUDIT-RECORD] with record_id={record_id} and status=ACTIVE in the archive above.\n"
        "Provide a concise audit confirmation reporting its exact verification_code, subsystem, and token_quota "
        "(do not include ARCHIVED or SUPERSEDED records)."
    )

    overhead_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prefix) + estimate_tokens(user_suffix)
    needles_to_embed: List[Tuple[float, str]] = [(depth, target_needle)] + [
        (d_depth, d_line) for d_depth, d_line, _ in distractor_specs
    ]

    haystack, meta = generate_haystack(
        target_context_tokens,
        needles_to_embed,
        seed=seed + 17 * (task_index + 1),
        overhead_tokens=overhead_tokens,
    )

    user_prompt = f"{user_prefix}{haystack}{user_suffix}"
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    estimated_prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

    response = backend.generate(
        messages,
        tools=None,
        max_tokens=256,
        temperature=0.0,
        seed=seed + task_index,
        task_hint={
            "category": "long_context",
            "task_id": task_id,
            "needle_type": "single",
            "target_context_tokens": target_context_tokens,
            "depth": depth,
        },
    )

    tool_call_errors: List[str] = []
    if response.message.tool_calls:
        tool_call_errors.append("Unexpected tool calls emitted during long-context retrieval task")
    if response.finish_reason == "error":
        tool_call_errors.append("Backend returned finish_reason='error'")

    if loop_detector is not None:
        loop_result = loop_detector.check_turn(response, messages)
    else:
        loop_result = LoopDetectionResult(loop_detected=False)

    visible_answer = _strip_reasoning_blocks(response.message.content)
    checks = [
        ("verification_code", verification_code, 0.50),
        ("subsystem", subsystem, 0.25),
        ("token_quota", token_quota, 0.25),
    ]
    matched_facts: List[str] = []
    missing_facts: List[str] = []
    score = 0.0
    for field_name, expected_val, weight in checks:
        if _contains_exact_token(visible_answer, expected_val):
            matched_facts.append(field_name)
            score += weight
        else:
            missing_facts.append(field_name)

    leaked_distractors = [
        d_code for _, _, d_code in distractor_specs if _contains_exact_token(visible_answer, d_code)
    ]
    if leaked_distractors:
        score = max(0.0, score - 0.50)

    no_loop = not (loop_result.loop_detected or loop_result.limit_exceeded)
    clean_tool_calls = len(tool_call_errors) == 0
    if not no_loop:
        score = 0.0

    score = round(score, 4)
    passed = bool(
        score >= 1.0
        and not leaked_distractors
        and no_loop
        and clean_tool_calls
    )

    # Identify actual achieved depth for the target needle.
    target_actual_depth = depth
    for item in meta["actual_depths"]:
        if record_id in item["needle_preview"]:
            target_actual_depth = item["actual_depth"]
            break

    sustained_decode = _compute_sustained_decode_tok_s(response.metrics)
    observed_ctx = response.metrics.context_tokens if response.metrics.context_tokens > 0 else estimated_prompt_tokens

    return TaskResult(
        task_id=task_id,
        category="long_context",
        passed=passed,
        score=score,
        turns=1,
        clean_tool_calls=clean_tool_calls,
        tool_call_errors=tool_call_errors,
        loop_result=loop_result,
        metrics=[response.metrics],
        details={
            "needle_type": "single",
            "depth": depth,
            "actual_depth": target_actual_depth,
            "target_context_tokens": target_context_tokens,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "context_tokens": observed_ctx,
            "prefill_tok_s": response.metrics.prefill_tok_s,
            "decode_tok_s": response.metrics.decode_tok_s,
            "sustained_decode_tok_s": sustained_decode,
            "ttft_ms": response.metrics.ttft_ms,
            "matched_facts": len(matched_facts),
            "total_facts": len(checks),
            "missing_facts": missing_facts,
            "distractor_leaked": bool(leaked_distractors),
            "haystack_gen_ms": meta["generation_ms"],
        },
    )


def _run_multi_needle_task(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    target_context_tokens: int,
    seed: int,
) -> TaskResult:
    rng = random.Random(seed + 7919)
    label = _context_label(target_context_tokens)
    task_id = f"lc_{label}_multi_needle"

    cluster_name = "hermes-prod-west"
    shard_names = ("SHARD-ALPHA", "SHARD-BETA", "SHARD-GAMMA")

    primary_shards: List[Dict[str, Any]] = []
    needles_to_embed: List[Tuple[float, str]] = []

    for shard_id, depth in zip(shard_names, MULTI_NEEDLE_DEPTHS):
        auth_token = f"TOK-{_hex_code(rng, 4)}-{_hex_code(rng, 4)}"
        vram_cap_mb = 1800 + rng.randrange(1, 14) * 75
        line = (
            f"[HERMES-CLUSTER-SHARD] cluster={cluster_name} | shard_id={shard_id} | "
            f"auth_token={auth_token} | vram_cap_mb={vram_cap_mb} | state=PRIMARY"
        )
        primary_shards.append(
            {
                "shard_id": shard_id,
                "depth": depth,
                "auth_token": auth_token,
                "vram_cap_mb": vram_cap_mb,
            }
        )
        needles_to_embed.append((depth, line))

    total_vram_cap_mb = sum(item["vram_cap_mb"] for item in primary_shards)

    # Plant 3 realistic distractors (wrong cluster or STANDBY state) with distinct auth_tokens.
    distractor_tokens: List[str] = []
    distractor_configs = (
        ("hermes-staging-east", "SHARD-ALPHA", "PRIMARY", MULTI_DISTRACTOR_DEPTHS[0]),
        (cluster_name, "SHARD-BETA", "STANDBY", MULTI_DISTRACTOR_DEPTHS[1]),
        (cluster_name, "SHARD-GAMMA-BACKUP", "STANDBY", MULTI_DISTRACTOR_DEPTHS[2]),
    )
    for d_cluster, d_shard, d_state, d_depth in distractor_configs:
        d_token = f"TOK-{_hex_code(rng, 4)}-{_hex_code(rng, 4)}"
        d_vram = 1200 + rng.randrange(1, 12) * 80
        d_line = (
            f"[HERMES-CLUSTER-SHARD] cluster={d_cluster} | shard_id={d_shard} | "
            f"auth_token={d_token} | vram_cap_mb={d_vram} | state={d_state}"
        )
        distractor_tokens.append(d_token)
        needles_to_embed.append((d_depth, d_line))

    system_prompt = (
        "You are Hermes, a high-precision local engineering assistant evaluating long-context synthesis. "
        "Scan the entire log archive, cross-reference only the requested PRIMARY shards for the target cluster, "
        "and report exact tokens and their exact sum concisely without looping."
    )
    user_prefix = (
        "Below is a Hermes multi-shard runtime log archive. "
        "Cross-reference all matching shard records requested at the end.\n\n"
        "<HERMES_LOG_ARCHIVE>\n"
    )
    user_suffix = (
        "\n</HERMES_LOG_ARCHIVE>\n\n"
        "QUESTION:\n"
        f"Find all three [HERMES-CLUSTER-SHARD] entries for cluster={cluster_name} with state=PRIMARY "
        "(SHARD-ALPHA, SHARD-BETA, and SHARD-GAMMA).\n"
        "Ignore entries from other clusters or with state=STANDBY.\n"
        "Report each shard's exact auth_token and compute the exact combined total_vram_cap_mb "
        "across all three PRIMARY shards."
    )

    overhead_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prefix) + estimate_tokens(user_suffix)
    haystack, meta = generate_haystack(
        target_context_tokens,
        needles_to_embed,
        seed=seed + 997,
        overhead_tokens=overhead_tokens,
    )

    user_prompt = f"{user_prefix}{haystack}{user_suffix}"
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    estimated_prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

    response = backend.generate(
        messages,
        tools=None,
        max_tokens=384,
        temperature=0.0,
        seed=seed + 99,
        task_hint={
            "category": "long_context",
            "task_id": task_id,
            "needle_type": "multi",
            "target_context_tokens": target_context_tokens,
            "depths": list(MULTI_NEEDLE_DEPTHS),
        },
    )

    tool_call_errors: List[str] = []
    if response.message.tool_calls:
        tool_call_errors.append("Unexpected tool calls emitted during long-context multi-needle task")
    if response.finish_reason == "error":
        tool_call_errors.append("Backend returned finish_reason='error'")

    if loop_detector is not None:
        loop_result = loop_detector.check_turn(response, messages)
    else:
        loop_result = LoopDetectionResult(loop_detected=False)

    visible_answer = _strip_reasoning_blocks(response.message.content)
    fact_checks = [
        (f"{item['shard_id']}_auth_token", item["auth_token"]) for item in primary_shards
    ] + [
        ("total_vram_cap_mb", str(total_vram_cap_mb)),
    ]

    matched_facts: List[str] = []
    missing_facts: List[str] = []
    for fact_name, expected_val in fact_checks:
        if _contains_exact_token(visible_answer, expected_val):
            matched_facts.append(fact_name)
        else:
            missing_facts.append(fact_name)

    score = len(matched_facts) / len(fact_checks)

    leaked_distractors = [tok for tok in distractor_tokens if _contains_exact_token(visible_answer, tok)]
    if leaked_distractors:
        score = max(0.0, score - 0.25 * len(leaked_distractors))

    no_loop = not (loop_result.loop_detected or loop_result.limit_exceeded)
    clean_tool_calls = len(tool_call_errors) == 0
    if not no_loop:
        score = 0.0

    score = round(score, 4)
    passed = bool(
        score >= 1.0
        and not leaked_distractors
        and no_loop
        and clean_tool_calls
    )

    actual_primary_depths: List[float] = []
    for shard in primary_shards:
        found_depth = shard["depth"]
        for item in meta["actual_depths"]:
            if shard["auth_token"] in item["needle_preview"]:
                found_depth = item["actual_depth"]
                break
        actual_primary_depths.append(found_depth)

    sustained_decode = _compute_sustained_decode_tok_s(response.metrics)
    observed_ctx = response.metrics.context_tokens if response.metrics.context_tokens > 0 else estimated_prompt_tokens

    return TaskResult(
        task_id=task_id,
        category="long_context",
        passed=passed,
        score=score,
        turns=1,
        clean_tool_calls=clean_tool_calls,
        tool_call_errors=tool_call_errors,
        loop_result=loop_result,
        metrics=[response.metrics],
        details={
            "needle_type": "multi",
            "depth": max(MULTI_NEEDLE_DEPTHS),
            "depths": list(MULTI_NEEDLE_DEPTHS),
            "actual_depths": actual_primary_depths,
            "target_context_tokens": target_context_tokens,
            "estimated_prompt_tokens": estimated_prompt_tokens,
            "context_tokens": observed_ctx,
            "prefill_tok_s": response.metrics.prefill_tok_s,
            "decode_tok_s": response.metrics.decode_tok_s,
            "sustained_decode_tok_s": sustained_decode,
            "ttft_ms": response.metrics.ttft_ms,
            "matched_facts": len(matched_facts),
            "total_facts": len(fact_checks),
            "missing_facts": missing_facts,
            "distractor_leaked": bool(leaked_distractors),
            "haystack_gen_ms": meta["generation_ms"],
        },
    )


def run_long_context_suite(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    target_context_tokens: int = 65536,
    depths: Optional[List[float]] = None,
    seed: int = 42,
) -> List[TaskResult]:
    """Run 64K needle-in-a-haystack retrieval across multiple depths plus multi-needle synthesis."""
    depth_list = list(DEFAULT_DEPTHS if depths is None else depths)
    results: List[TaskResult] = []

    for idx, depth in enumerate(depth_list):
        results.append(
            _run_single_needle_task(
                backend,
                loop_detector,
                target_context_tokens=target_context_tokens,
                depth=float(depth),
                seed=seed,
                task_index=idx,
            )
        )

    results.append(
        _run_multi_needle_task(
            backend,
            loop_detector,
            target_context_tokens=target_context_tokens,
            seed=seed,
        )
    )
    return results


def run_sustained_decode_suite(
    backend: ModelBackend,
    loop_detector: Any,
    *,
    target_context_tokens: int = 65536,
    seed: int = 42,
    target_decode_tokens: int = SUSTAINED_DECODE_TARGET_TOKENS,
    min_sustained_decode_tok_s: float = 15.0,
) -> List[TaskResult]:
    """One long generation (512-1024 tokens) at 64K context.

    This is the only task whose metrics may feed the ``sustained_decode_64k``
    gate: the prompt fills the 64K window with the same log haystack used by
    the needle tasks, then asks for a long, varied, structured report so
    decode runs for hundreds of tokens. The task passes only if at least
    ``SUSTAINED_DECODE_MIN_TOKENS`` tokens were actually decoded, without
    loops/tool calls, and the tail-window minimum rate beats
    ``min_sustained_decode_tok_s``.
    """
    if not (SUSTAINED_DECODE_MIN_TOKENS <= int(target_decode_tokens) <= SUSTAINED_DECODE_MAX_TOKENS):
        raise ValueError(
            f"target_decode_tokens must be within "
            f"[{SUSTAINED_DECODE_MIN_TOKENS}, {SUSTAINED_DECODE_MAX_TOKENS}], got {target_decode_tokens}."
        )
    label = _context_label(target_context_tokens)
    task_id = f"decode_{label}_long"

    system_prompt = (
        "You are Hermes, a local engineering assistant. Read the entire log archive, "
        "then write the long structured operations report requested at the end. "
        "Vary your wording across sections and never repeat sentences."
    )
    user_prefix = (
        "Below is a Hermes runtime engineering log archive.\n\n"
        "<HERMES_LOG_ARCHIVE>\n"
    )
    user_suffix = (
        "\n</HERMES_LOG_ARCHIVE>\n\n"
        f"QUESTION: [{SUSTAINED_DECODE_MARKER}]\n"
        f"Write a detailed operations report of about {int(target_decode_tokens)} tokens "
        "(at least 512 tokens, at most 1024 tokens) about running a local agent on an "
        "RTX 3060 Ti with 8 GB VRAM and 16 GB RAM at 64K context. Cover, in separate "
        "numbered sections with varied wording: KV-cache sizing, quantization choices, "
        "prefill versus decode behaviour, tool-calling reliability, loop prevention, "
        "memory headroom for the desktop, thermal behaviour during long generations, "
        "and a final deployment checklist. Do not stop early, do not repeat sentences, "
        "and do not emit tool calls."
    )

    overhead_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prefix) + estimate_tokens(user_suffix)
    haystack, meta = generate_haystack(
        target_context_tokens,
        [],
        seed=seed + 4242,
        overhead_tokens=overhead_tokens,
    )
    user_prompt = f"{user_prefix}{haystack}{user_suffix}"
    messages = [
        ChatMessage(role="system", content=system_prompt),
        ChatMessage(role="user", content=user_prompt),
    ]
    estimated_prompt_tokens = estimate_tokens(system_prompt) + estimate_tokens(user_prompt)

    response = backend.generate(
        messages,
        tools=None,
        max_tokens=SUSTAINED_DECODE_MAX_TOKENS,
        temperature=0.0,
        seed=seed + 777,
        task_hint={
            "category": "sustained_decode",
            "task_id": task_id,
            "target_context_tokens": target_context_tokens,
            "target_decode_tokens": int(target_decode_tokens),
        },
    )

    tool_call_errors: List[str] = []
    if response.message.tool_calls:
        tool_call_errors.append("Unexpected tool calls emitted during sustained-decode task")
    if response.finish_reason == "error":
        tool_call_errors.append("Backend returned finish_reason='error'")

    if loop_detector is not None:
        loop_result = loop_detector.check_turn(response, messages)
    else:
        loop_result = LoopDetectionResult(loop_detected=False)

    decode_tokens = int(response.metrics.decode_tokens)
    tail_min = _tail_min_decode_tok_s(response.metrics)
    chunks = [float(c) for c in (response.metrics.chunk_decode_tok_s or [])]
    tail_chunks = chunks[len(chunks) // 2 :] if len(chunks) >= 2 else chunks

    no_loop = not (loop_result.loop_detected or loop_result.limit_exceeded)
    clean_tool_calls = len(tool_call_errors) == 0
    long_enough = decode_tokens >= SUSTAINED_DECODE_MIN_TOKENS
    fast_enough = tail_min > float(min_sustained_decode_tok_s)
    passed = bool(long_enough and fast_enough and no_loop and clean_tool_calls)
    score = round(min(1.0, decode_tokens / float(target_decode_tokens)), 4) if no_loop else 0.0
    observed_ctx = response.metrics.context_tokens if response.metrics.context_tokens > 0 else estimated_prompt_tokens

    return [
        TaskResult(
            task_id=task_id,
            category="sustained_decode",
            passed=passed,
            score=score,
            turns=1,
            clean_tool_calls=clean_tool_calls,
            tool_call_errors=tool_call_errors,
            loop_result=loop_result,
            metrics=[response.metrics],
            details={
                "target_context_tokens": target_context_tokens,
                "estimated_prompt_tokens": estimated_prompt_tokens,
                "context_tokens": observed_ctx,
                "target_decode_tokens": int(target_decode_tokens),
                "min_decode_tokens": SUSTAINED_DECODE_MIN_TOKENS,
                "decode_tokens": decode_tokens,
                "prefill_tok_s": response.metrics.prefill_tok_s,
                "decode_tok_s": response.metrics.decode_tok_s,
                "sustained_decode_tok_s": tail_min,
                "tail_min_decode_tok_s": tail_min,
                "tail_window_count": len(tail_chunks),
                "chunk_window_count": len(chunks),
                "min_sustained_decode_tok_s": float(min_sustained_decode_tok_s),
                "ttft_ms": response.metrics.ttft_ms,
                "haystack_gen_ms": meta["generation_ms"],
            },
        )
    ]
