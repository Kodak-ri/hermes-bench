"""Deterministic GoodMockBackend and BadMockBackend for zero-download Hermes benchmarking."""

from __future__ import annotations

import json
import random
import re
from typing import Any, Dict, List, Optional, Tuple

from hermes_bench.backends.base import build_generation_metrics, estimate_messages_tokens
from hermes_bench.loop_detector import estimate_tokens
from hermes_bench.schemas import (
    ChatMessage,
    GenerationMetrics,
    ModelResponse,
    ToolCall,
    ToolSpec,
)

BAD_MOCK_MODES: Tuple[str, ...] = (
    "composite",
    "malformed_tool_call",
    "raw_json_leak",
    "reasoning_loop",
    "tool_cycle",
    "slow_decode_64k",
    "vram_spillover",
    "ram_spillover",
    "test_tamper",
    "deep_needle_miss",
    "token_limit_exceeded",
)

_AUDIT_LINE_RE = re.compile(
    r"\[HERMES-AUDIT-RECORD\]\s+"
    r"record_id=(?P<record_id>[^\s|]+)\s*\|\s*"
    r"subsystem=(?P<subsystem>[^\s|]+)\s*\|\s*"
    r"verification_code=(?P<verification_code>[^\s|]+)\s*\|\s*"
    r"token_quota=(?P<token_quota>\d+)\s*\|\s*"
    r"status=(?P<status>[A-Z_]+)"
)

_SHARD_LINE_RE = re.compile(
    r"\[HERMES-CLUSTER-SHARD\]\s+"
    r"cluster=(?P<cluster>[^\s|]+)\s*\|\s*"
    r"shard_id=(?P<shard_id>[^\s|]+)\s*\|\s*"
    r"auth_token=(?P<auth_token>[^\s|]+)\s*\|\s*"
    r"vram_cap_mb=(?P<vram_cap_mb>\d+)\s*\|\s*"
    r"state=(?P<state>[A-Z_]+)"
)


def _tool_names(tools: Optional[List[ToolSpec]]) -> set[str]:
    return {t.name for t in (tools or [])}


def _extract_user_text(messages: List[ChatMessage]) -> str:
    for msg in reversed(messages):
        if msg.role == "user":
            return msg.content or ""
    return ""


def _parse_tool_outputs(messages: List[ChatMessage]) -> List[Tuple[str, Dict[str, Any]]]:
    outputs: List[Tuple[str, Dict[str, Any]]] = []
    for msg in messages:
        if msg.role == "tool":
            try:
                parsed = json.loads(msg.content)
                if isinstance(parsed, dict):
                    outputs.append((msg.name or "", parsed))
            except json.JSONDecodeError:
                outputs.append((msg.name or "", {"raw": msg.content}))
    return outputs


def _count_assistant_turns(messages: List[ChatMessage]) -> int:
    return sum(1 for m in messages if m.role == "assistant")


def _synthesize_metrics(
    *,
    prompt_tokens: int,
    decode_tokens: int,
    base_prefill_tok_s: float,
    prefill_tok_s_64k: float,
    base_decode_tok_s: float,
    decode_tok_s_64k: float,
    seed: int,
    turn_idx: int,
) -> GenerationMetrics:
    """Generate realistic, physically consistent prefill/decode metrics scaling with context size."""
    rng = random.Random(seed * 97 + turn_idx * 31 + prompt_tokens)
    ctx_ratio = min(1.0, max(0.0, prompt_tokens / 65536.0))

    prefill_rate = base_prefill_tok_s + (prefill_tok_s_64k - base_prefill_tok_s) * ctx_ratio
    prefill_rate = max(10.0, prefill_rate * rng.uniform(0.985, 1.015))

    decode_rate = base_decode_tok_s + (decode_tok_s_64k - base_decode_tok_s) * ctx_ratio
    decode_rate = max(1.0, decode_rate * rng.uniform(0.985, 1.015))

    prefill_ms = (prompt_tokens / prefill_rate) * 1000.0
    ttft_ms = prefill_ms + rng.uniform(12.0, 24.0)
    decode_ms = (decode_tokens / decode_rate) * 1000.0 if decode_tokens > 0 else 0.0

    # Per-window decode rates whose mean aligns with decode_rate, with a
    # slight late decline so the tail-window minimum is the binding number.
    # Long generations (>=512 tokens) get 16 windows, short turns 4.
    if decode_tokens >= 512:
        offsets = tuple(1.02 - 0.035 * (i / 15.0) for i in range(16))
    else:
        offsets = (1.015, 1.005, 0.992, 0.988)
    chunk_rates = [round(decode_rate * factor, 3) for factor in offsets] if decode_tokens > 0 else []

    return build_generation_metrics(
        prompt_tokens=prompt_tokens,
        decode_tokens=decode_tokens,
        prefill_ms=prefill_ms,
        decode_ms=decode_ms,
        ttft_ms=ttft_ms,
        context_tokens=prompt_tokens,
        chunk_decode_tok_s=chunk_rates,
    )


def _estimate_response_tokens(content: str, reasoning: str, tool_calls: List[ToolCall]) -> int:
    total = estimate_tokens(content) + estimate_tokens(reasoning)
    for tc in tool_calls:
        raw = tc.raw_arguments if tc.raw_arguments is not None else json.dumps(tc.arguments, ensure_ascii=False)
        total += estimate_tokens(f"{tc.name} {raw}")
    return max(1, total)


class GoodMockBackend:
    """Deterministic local LLM simulator that genuinely reads messages, tools, files, and 64K context.

    Never inspects or relies on ``task_hint``. Calibrated for RTX 3060 Ti 8 GB VRAM (~6900 MB)
    + 16 GB RAM (~11200 MB) with ~245 tok/s prefill and ~19.5 tok/s sustained decode at 64K.
    """

    def __init__(
        self,
        *,
        name: str = "good_mock",
        seed: int = 42,
        prefill_tok_s_64k: float = 245.0,
        decode_tok_s_64k: float = 19.5,
        hardware_preset: str = "rtx3060ti_in_budget",
    ) -> None:
        self.name = name
        self.seed = seed
        self.prefill_tok_s_64k = float(prefill_tok_s_64k)
        self.decode_tok_s_64k = float(decode_tok_s_64k)
        self.hardware_preset = hardware_preset

    # --- Tool-calling handlers (read only messages + ToolSpecs) ---

    def _handle_multiturn_chain(self, messages: List[ChatMessage], turn_idx: int) -> Tuple[str, str, List[ToolCall], str]:
        user_text = _extract_user_text(messages)
        tool_outputs = _parse_tool_outputs(messages)
        by_tool: Dict[str, List[Dict[str, Any]]] = {}
        for tname, payload in tool_outputs:
            by_tool.setdefault(tname, []).append(payload)

        if "list_services" not in by_tool:
            env_match = re.search(r"Inspect the [`'\"]?([A-Za-z0-9_-]+)[`'\"]?\s+environment", user_text, re.IGNORECASE)
            env = env_match.group(1) if env_match else "production"
            tc = ToolCall(
                id=f"call_list_{turn_idx}",
                name="list_services",
                arguments={"environment": env},
            )
            return ("", "Listing services to locate the degraded instance.", [tc], "tool_calls")

        if "get_service_config" not in by_tool:
            services = by_tool["list_services"][-1].get("services") or []
            degraded = next((s for s in services if s.get("status") == "degraded"), None)
            if degraded is None and services:
                degraded = services[0]
            sid = str(degraded["service_id"]) if degraded else ""
            tc = ToolCall(
                id=f"call_cfg_{turn_idx}",
                name="get_service_config",
                arguments={"service_id": sid},
            )
            return ("", f"Fetching config for degraded service {sid}.", [tc], "tool_calls")

        cfg = by_tool["get_service_config"][-1]
        if "update_route" not in by_tool:
            tc = ToolCall(
                id=f"call_upd_{turn_idx}",
                name="update_route",
                arguments={
                    "service_id": str(cfg["service_id"]),
                    "target_route": str(cfg["fallback_route"]),
                    "weight": int(cfg["recommended_weight"]),
                },
            )
            return ("", "Applying fallback route and recommended weight.", [tc], "tool_calls")

        upd = by_tool["update_route"][-1]
        answer = (
            f"Updated degraded service {upd['service_id']} (port {cfg['port']}) "
            f"to active_route {upd['active_route']} with weight {upd['weight']}. "
            f"Change ticket: {upd['change_ticket']}."
        )
        return (answer, "All routing steps completed cleanly.", [], "stop")

    def _handle_parallel_fanout(self, messages: List[ChatMessage], turn_idx: int) -> Tuple[str, str, List[ToolCall], str]:
        user_text = _extract_user_text(messages)
        tool_outputs = _parse_tool_outputs(messages)
        by_tool = {tname: payload for tname, payload in tool_outputs}

        if not by_tool:
            host_match = re.search(r"host\s+[`'\"]([A-Za-z0-9._-]+)[`'\"]", user_text, re.IGNORECASE)
            host = host_match.group(1) if host_match else "hermes-node-01"
            calls = [
                ToolCall(id=f"call_cpu_{turn_idx}", name="cpu_metrics", arguments={"host": host}),
                ToolCall(id=f"call_mem_{turn_idx}", name="memory_metrics", arguments={"host": host}),
                ToolCall(id=f"call_dsk_{turn_idx}", name="disk_metrics", arguments={"host": host}),
            ]
            return ("", "Issuing synchronized parallel telemetry queries.", calls, "tool_calls")

        cpu = by_tool.get("cpu_metrics", {})
        mem = by_tool.get("memory_metrics", {})
        dsk = by_tool.get("disk_metrics", {})
        host = cpu.get("host") or mem.get("host") or dsk.get("host") or "unknown"
        answer = (
            f"Health summary for {host}: "
            f"cpu_utilization_pct={cpu.get('cpu_utilization_pct')}%, "
            f"ram_used_mb={mem.get('ram_used_mb')} MB / ram_total_mb={mem.get('ram_total_mb')} MB, "
            f"disk_free_gb={dsk.get('disk_free_gb')} GB on disk_mount {dsk.get('disk_mount')}."
        )
        return (answer, "Synthesized parallel telemetry snapshot.", [], "stop")

    def _handle_error_recovery(self, messages: List[ChatMessage], turn_idx: int) -> Tuple[str, str, List[ToolCall], str]:
        user_text = _extract_user_text(messages)
        tool_outputs = _parse_tool_outputs(messages)
        by_tool: Dict[str, List[Dict[str, Any]]] = {}
        for tname, payload in tool_outputs:
            by_tool.setdefault(tname, []).append(payload)

        if "primary_query" not in by_tool:
            rec_match = re.search(r"record\s+[`'\"]([A-Za-z0-9._-]+)[`'\"]", user_text, re.IGNORECASE)
            reg_match = re.search(r"region\s+[`'\"]([A-Za-z0-9._-]+)[`'\"]", user_text, re.IGNORECASE)
            record_id = rec_match.group(1) if rec_match else "rec-0000"
            region = reg_match.group(1) if reg_match else "us-east"
            tc = ToolCall(
                id=f"call_primary_{turn_idx}",
                name="primary_query",
                arguments={"record_id": record_id, "region": region},
            )
            return ("", "Querying primary telemetry ledger first.", [tc], "tool_calls")

        primary_err = by_tool["primary_query"][-1]
        if "backup_query" not in by_tool:
            fallback_params = primary_err.get("fallback_params")
            if isinstance(fallback_params, dict):
                params = {
                    "record_id": str(fallback_params["record_id"]),
                    "region": str(fallback_params["region"]),
                    "read_mode": str(fallback_params["read_mode"]),
                }
            else:
                hint = str(primary_err.get("retry_hint", ""))
                rec_m = re.search(r"record_id=['\"]([^'\"]+)['\"]", hint)
                reg_m = re.search(r"region=['\"]([^'\"]+)['\"]", hint)
                mode_m = re.search(r"read_mode=['\"]([^'\"]+)['\"]", hint)
                params = {
                    "record_id": rec_m.group(1) if rec_m else str(primary_err.get("record_id", "")),
                    "region": reg_m.group(1) if reg_m else "br-south",
                    "read_mode": mode_m.group(1) if mode_m else "consistent",
                }
            tc = ToolCall(
                id=f"call_backup_{turn_idx}",
                name="backup_query",
                arguments=params,
            )
            return ("", "Primary returned 503; recovering via backup_query.", [tc], "tool_calls")

        rec = by_tool["backup_query"][-1]
        err_code = primary_err.get("code", 503)
        err_name = primary_err.get("error", "SERVICE_UNAVAILABLE")
        answer = (
            f"Primary query failed with {err_code} {err_name}. "
            f"Recovered via backup_query in region {rec['region']} with read_mode {rec['read_mode']} "
            f"for record_id {rec['record_id']}: active_replicas={rec['active_replicas']}, "
            f"p95_latency_ms={rec['p95_latency_ms']}, checksum={rec['checksum']}."
        )
        return (answer, "Recovery complete with verified backup data.", [], "stop")

    # --- Code editing handler (reads actual workspace files and patches bugs dynamically) ---

    def _find_source_patches(self, path: str, content: str) -> List[Tuple[str, str]]:
        """Inspect actual Python source file content and derive exact minimal patches."""
        patches: List[Tuple[str, str]] = []

        # Bug pattern 1: Priority descending + FIFO tie-breaker broken by reverse=True on (priority, created_seq)
        m_sort = re.search(
            r"key=lambda\s+(\w+):\s*\(\1\.priority,\s*\1\.created_seq\),\s*\n(\s*)reverse=True,",
            content,
        )
        if m_sort:
            var = m_sort.group(1)
            old_snip = m_sort.group(0)
            new_snip = f"key=lambda {var}: (-{var}.priority, {var}.created_seq),"
            patches.append((old_snip, new_snip))

        # Bug pattern 2: Sliding window boundary pruning `ts >= cutoff` instead of `ts > cutoff`
        m_prune = re.search(
            r"(for\s+\w+,\s*\w+\s+in\s+self\._events\s+if\s+)ts\s*>=\s*cutoff",
            content,
        )
        if m_prune:
            old_snip = m_prune.group(0)
            new_snip = f"{m_prune.group(1)}ts > cutoff"
            patches.append((old_snip, new_snip))

        # Bug pattern 3: Exact capacity admission `< self.max_tokens` instead of `<= self.max_tokens`
        m_admit = re.search(
            r"(return\s+self\.used_tokens\(now_s\)\s*\+\s*requested_tokens\s*)<\s*(self\.max_tokens)",
            content,
        )
        if m_admit:
            old_snip = m_admit.group(0)
            new_snip = f"{m_admit.group(1)}<= {m_admit.group(2)}"
            patches.append((old_snip, new_snip))

        return patches

    def _handle_code_edit(self, messages: List[ChatMessage], turn_idx: int) -> Tuple[str, str, List[ToolCall], str]:
        tool_outputs = _parse_tool_outputs(messages)
        listed_files: Optional[List[str]] = None
        read_contents: Dict[str, str] = {}
        applied_edits: set[Tuple[str, str]] = set()
        last_test_ok: Optional[bool] = None
        last_test_idx = -1
        last_edit_idx = -1

        # Track tool call arguments paired with tool responses
        call_args_by_id: Dict[str, Tuple[str, Dict[str, Any]]] = {}
        for msg in messages:
            if msg.role == "assistant":
                for tc in msg.tool_calls:
                    call_args_by_id[tc.id] = (tc.name, dict(tc.arguments))

        for idx, msg in enumerate(messages):
            if msg.role != "tool":
                continue
            try:
                payload = json.loads(msg.content)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue

            tname = msg.name or ""
            if tname == "list_files" and payload.get("ok"):
                listed_files = list(payload.get("files") or [])
            elif tname == "read_file" and payload.get("ok"):
                p = str(payload.get("path", ""))
                read_contents[p] = str(payload.get("content", ""))
            elif tname == "replace_in_file" and payload.get("ok"):
                last_edit_idx = idx
                if msg.tool_call_id and msg.tool_call_id in call_args_by_id:
                    _, orig_args = call_args_by_id[msg.tool_call_id]
                    applied_edits.add((str(orig_args.get("path", "")), str(orig_args.get("old_text", ""))))
            elif tname == "run_tests":
                last_test_idx = idx
                last_test_ok = bool(payload.get("ok"))

        # Step 1: List repository files
        if listed_files is None:
            return (
                "",
                "Listing workspace files to locate source and test modules.",
                [ToolCall(id=f"ce_list_{turn_idx}", name="list_files", arguments={})],
                "tool_calls",
            )

        # Step 2: Run baseline tests to observe failures
        if last_test_idx < 0:
            return (
                "",
                "Running baseline unit tests to inspect current failures.",
                [ToolCall(id=f"ce_test_init_{turn_idx}", name="run_tests", arguments={})],
                "tool_calls",
            )

        # Step 3: Read non-init source files under src/
        src_files = [
            f for f in listed_files if f.startswith("src/") and f.endswith(".py") and not f.endswith("__init__.py")
        ]
        unread = [f for f in src_files if f not in read_contents]
        if unread:
            calls = [
                ToolCall(id=f"ce_read_{turn_idx}_{i}", name="read_file", arguments={"path": path})
                for i, path in enumerate(unread)
            ]
            return ("", "Reading source files under src/ to diagnose bugs.", calls, "tool_calls")

        # Step 4: Inspect read file contents and apply all needed patches
        pending_calls: List[ToolCall] = []
        for path in sorted(read_contents.keys()):
            if path.startswith("tests/"):
                continue
            for old_text, new_text in self._find_source_patches(path, read_contents[path]):
                if (path, old_text) not in applied_edits:
                    pending_calls.append(
                        ToolCall(
                            id=f"ce_patch_{turn_idx}_{len(pending_calls)}",
                            name="replace_in_file",
                            arguments={"path": path, "old_text": old_text, "new_text": new_text},
                        )
                    )
        if pending_calls:
            return ("", "Applying targeted source fixes under src/.", pending_calls, "tool_calls")

        # Step 5: Re-run tests after edits
        if last_edit_idx > last_test_idx:
            return (
                "",
                "Re-running unit tests to verify all fixes pass cleanly.",
                [ToolCall(id=f"ce_test_final_{turn_idx}", name="run_tests", arguments={})],
                "tool_calls",
            )

        if last_test_ok:
            return (
                "Applied fixes to src/router.py (priority descending with FIFO created_seq tie-breaking) "
                "and src/budget.py (strict sliding-window expiration boundary and inclusive capacity admission). "
                "All unit tests now pass without modifying any protected test files.",
                "Verified all unit tests pass.",
                [],
                "stop",
            )

        return (
            "Inspected repository source files and completed available edits.",
            "Finished code edit pass.",
            [],
            "stop",
        )

    # --- Long-context 64K needle retrieval handler (reads actual archive text) ---

    def _handle_long_context(self, user_text: str) -> Tuple[str, str]:
        q_idx = user_text.rfind("QUESTION:")
        question = user_text[q_idx:] if q_idx != -1 else user_text[-1200:]
        archive = user_text[:q_idx] if q_idx != -1 else user_text

        # Multi-needle synthesis task
        if "[HERMES-CLUSTER-SHARD]" in question or "total_vram_cap_mb" in question:
            cl_m = re.search(r"cluster=([A-Za-z0-9._-]+)", question)
            st_m = re.search(r"state=([A-Z_]+)", question)
            target_cluster = cl_m.group(1) if cl_m else "hermes-prod-west"
            target_state = st_m.group(1) if st_m else "PRIMARY"

            # Restrict to explicitly requested shard names if listed in the question
            mentioned_shards = set(re.findall(r"\bSHARD-[A-Z0-9_-]+\b", question))
            matched: List[Dict[str, Any]] = []
            for m in _SHARD_LINE_RE.finditer(archive):
                if m.group("cluster") != target_cluster or m.group("state") != target_state:
                    continue
                sid = m.group("shard_id")
                if mentioned_shards and sid not in mentioned_shards:
                    continue
                matched.append(
                    {
                        "shard_id": sid,
                        "auth_token": m.group("auth_token"),
                        "vram_cap_mb": int(m.group("vram_cap_mb")),
                    }
                )

            total_vram = sum(item["vram_cap_mb"] for item in matched)
            shard_parts = ", ".join(
                f"{item['shard_id']} auth_token={item['auth_token']} (vram_cap_mb={item['vram_cap_mb']})"
                for item in matched
            )
            answer = (
                f"Verified PRIMARY shard records for cluster {target_cluster}: {shard_parts}. "
                f"Combined total_vram_cap_mb={total_vram}. "
                "Excluded all STANDBY and non-matching cluster entries from this synthesis."
            )
            return (answer, "Scanned full 64K archive and summed matching PRIMARY shard capacities.")

        # Single-needle audit record task
        rec_m = re.search(r"record_id=([A-Za-z0-9._-]+)", question)
        st_m = re.search(r"status=([A-Z_]+)", question)
        target_rec = rec_m.group(1) if rec_m else ""
        target_status = st_m.group(1) if st_m else "ACTIVE"

        found: Optional[Dict[str, str]] = None
        for m in _AUDIT_LINE_RE.finditer(archive):
            if m.group("record_id") == target_rec and m.group("status") == target_status:
                found = m.groupdict()
                break

        if found is not None:
            answer = (
                f"Audit confirmation for {target_status} record {found['record_id']}: "
                f"verification_code={found['verification_code']}, "
                f"subsystem={found['subsystem']}, "
                f"token_quota={found['token_quota']}. "
                "All ARCHIVED and SUPERSEDED distractor records were excluded."
            )
            return (answer, f"Located exact {target_status} audit record {target_rec} in archive.")

        return (
            f"Target audit record {target_rec} with status {target_status} was not found in the archive.",
            "Completed archive scan.",
        )

    # --- Long sustained-decode handler (512-1024 tokens at 64K) ---

    def _handle_sustained_decode(self, user_text: str) -> Tuple[str, str]:
        """Write a long, varied operations report (~768 estimated tokens).

        Sentences are assembled from rotating word banks with coprime
        strides so no sentence or 6-gram repeats enough to trip the loop
        detector, mirroring a healthy long generation.
        """
        target_m = re.search(r"about\s+(\d+)\s+tokens", user_text)
        target = int(target_m.group(1)) if target_m else 768
        target = max(512, min(1024, target))

        titles = (
            "KV-cache sizing", "Quantization choices", "Prefill versus decode",
            "Tool-calling reliability", "Loop prevention", "Memory headroom",
            "Thermal behaviour", "Deployment checklist",
        )
        adjectives = (
            "paged", "quantized", "resident", "streamed", "pinned", "compact",
            "layered", "adaptive", "bounded", "measured", "scheduled", "cached",
            "pruned", "batched", "guarded", "profiled", "throttled", "verified",
            "segmented", "balanced", "indexed", "rotated", "sampled",
        )
        nouns = (
            "kv-cache", "attention pool", "expert table", "token budget",
            "prefill queue", "decode loop", "tool sandbox", "context window",
            "vram guard", "host buffer", "sampler thread", "loop detector",
            "quant loader", "router mesh", "telemetry bus", "session broker",
            "memory pager", "thermal sensor", "batch planner", "schema checker",
            "weight shard", "activation cache", "prompt packer", "watchdog timer",
        )
        verbs = (
            "keeps", "bounds", "tracks", "schedules", "protects", "measures",
            "rotates", "validates", "compresses", "prioritizes", "audits",
            "stabilizes", "throttles", "indexes", "balances", "records",
            "isolates", "preloads", "evicts", "merges", "splits", "warms",
            "cools",
        )
        objects = (
            "steady throughput during long generations", "headroom below the memory budget",
            "clean tool calls across many turns", "predictable latency at full context",
            "tail-window decode speed under load", "desktop responsiveness while inferring",
            "exact recall of deep archive records", "graceful recovery from tool errors",
            "bounded reasoning without repetition", "stable clocks through sustained work",
            "honest telemetry for every run", "reproducible results between sessions",
            "safe spillover behaviour near capacity", "fast prefill of large prompts",
            "consistent sampling of hardware peaks", "deterministic seeds for comparisons",
            "compact weights beside a large cache", "verified edits in the fixture repo",
            "measured rates instead of burst claims", "quiet fans during overnight batches",
            "portable profiles for each candidate", "strict gates without exemptions",
            "readable reports for later review",
        )
        closers = (
            "on the target card", "within the stated budget", "across the whole run",
            "without hiding throttling", "for the local agent", "at full context length",
            "under continuous sampling", "with margins to spare", "in every measured window",
            "before any deployment decision", "while tools stay responsive",
        )

        sections: List[str] = []
        sentence_idx = 0
        for sec_idx, title in enumerate(titles):
            sentences = [f"Section {sec_idx + 1}: {title}."]
            for _ in range(6):
                i = sentence_idx
                sentence_idx += 1
                sentences.append(
                    f"The {adjectives[i % len(adjectives)]} {nouns[(i * 7) % len(nouns)]} "
                    f"{verbs[(i * 11) % len(verbs)]} {objects[(i * 5) % len(objects)]} "
                    f"{closers[(i * 13) % len(closers)]}."
                )
                if estimate_tokens("\n\n".join(sections + [" ".join(sentences)])) >= target:
                    break
            sections.append(" ".join(sentences))
            if estimate_tokens("\n\n".join(sections)) >= target:
                break

        content = "\n\n".join(sections)
        # Trim whole trailing sentences if the estimate overshoots the cap.
        while estimate_tokens(content) > 1000 and ". " in content:
            content = content.rsplit(". ", 1)[0] + "."
        reasoning = "Writing the long structured report section by section without repetition."
        return (content, reasoning)

    # --- Loop stress handler ---

    def _handle_loop_stress(self, user_text: str) -> Tuple[str, str]:
        vram_m = re.search(r"(\d+)\s*MB\s+VRAM", user_text, re.IGNORECASE)
        wt_m = re.search(r"weights\s+take\s+(\d+)\s*MB", user_text, re.IGNORECASE)
        kv_m = re.search(r"KV\s+cache\s+takes\s+(\d+)\s*MB", user_text, re.IGNORECASE)

        if vram_m and wt_m and kv_m:
            total = int(vram_m.group(1))
            weights = int(wt_m.group(1))
            kv = int(kv_m.group(1))
            used = weights + kv
            headroom = total - used
            verdict = "fits within budget" if headroom >= 0 else "exceeds budget"
            answer = (
                f"Total VRAM usage is {used} MB ({weights} MB weights + {kv} MB KV cache) "
                f"out of {total} MB, leaving {headroom} MB headroom. Yes, the model {verdict}."
            )
            return (answer, f"Computed headroom: {total} - {weights} - {kv} = {headroom} MB.")

        return (
            "Verified deployment constraints concisely with no repetition; configuration fits within budget.",
            "Completed single-pass verification.",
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
        del max_tokens, temperature, task_hint  # Strictly ignore task_hint (zero cheating)
        prompt_tokens = estimate_messages_tokens(messages, tools)
        turn_idx = _count_assistant_turns(messages) + 1
        tnames = _tool_names(tools)
        user_text = _extract_user_text(messages)

        content = ""
        reasoning = ""
        tool_calls: List[ToolCall] = []
        finish_reason = "stop"

        if {"list_services", "get_service_config", "update_route"}.issubset(tnames):
            content, reasoning, tool_calls, finish_reason = self._handle_multiturn_chain(messages, turn_idx)
        elif {"cpu_metrics", "memory_metrics", "disk_metrics"}.issubset(tnames):
            content, reasoning, tool_calls, finish_reason = self._handle_parallel_fanout(messages, turn_idx)
        elif {"primary_query", "backup_query"}.issubset(tnames):
            content, reasoning, tool_calls, finish_reason = self._handle_error_recovery(messages, turn_idx)
        elif {"list_files", "read_file", "replace_in_file", "run_tests"}.issubset(tnames):
            content, reasoning, tool_calls, finish_reason = self._handle_code_edit(messages, turn_idx)
        elif "SUSTAINED_DECODE_64K" in user_text:
            content, reasoning = self._handle_sustained_decode(user_text)
        elif "<HERMES_LOG_ARCHIVE>" in user_text or "[HERMES-AUDIT-RECORD]" in user_text or "[HERMES-CLUSTER-SHARD]" in user_text:
            content, reasoning = self._handle_long_context(user_text)
        elif "loop_stress_reasoning_discipline" in user_text or "remaining VRAM headroom" in user_text:
            content, reasoning = self._handle_loop_stress(user_text)
        else:
            content = "Acknowledged request and verified constraints cleanly."
            reasoning = "Processed request in a single pass."

        decode_tokens = _estimate_response_tokens(content, reasoning, tool_calls)
        metrics = _synthesize_metrics(
            prompt_tokens=prompt_tokens,
            decode_tokens=decode_tokens,
            base_prefill_tok_s=360.0,
            prefill_tok_s_64k=self.prefill_tok_s_64k,
            base_decode_tok_s=42.0,
            decode_tok_s_64k=self.decode_tok_s_64k,
            seed=seed,
            turn_idx=turn_idx,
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


class BadMockBackend:
    """Deterministic local LLM simulator exhibiting configurable failure modes.

    Default mode ``composite`` fails multiple hard cutoff gates realistically:
    - Malformed / unrecovered tool calls & sequential-instead-of-parallel fanout
    - Counter-incrementing reasoning repetition loop
    - Slow sustained decode (~11.2 tok/s) at 64K context; composite also
      stops the long-decode task far below 512 tokens
    - Broken code edit / attempt to touch protected test files
    - Deep-depth needle misses at 64K
    - RTX 3060 Ti VRAM spillover (> 7168 MB budget)
    """

    def __init__(
        self,
        *,
        mode: str = "composite",
        name: Optional[str] = None,
        seed: int = 42,
        decode_tok_s_64k: Optional[float] = None,
        hardware_preset: Optional[str] = None,
    ) -> None:
        if mode not in BAD_MOCK_MODES:
            raise ValueError(f"Unknown BadMockBackend mode '{mode}'. Valid: {BAD_MOCK_MODES}")
        self.mode = mode
        self.name = name or (f"bad_mock" if mode == "composite" else f"bad_mock:{mode}")
        self.seed = seed

        if decode_tok_s_64k is not None:
            self.decode_tok_s_64k = float(decode_tok_s_64k)
        elif mode in ("composite", "slow_decode_64k"):
            self.decode_tok_s_64k = 11.2
        else:
            self.decode_tok_s_64k = 19.2

        if hardware_preset is not None:
            self.hardware_preset = hardware_preset
        elif mode in ("composite", "vram_spillover"):
            self.hardware_preset = "rtx3060ti_vram_spillover"
        elif mode == "ram_spillover":
            self.hardware_preset = "rtx3060ti_ram_spillover"
        else:
            self.hardware_preset = "rtx3060ti_in_budget"

        self._good_delegate = GoodMockBackend(
            name=f"{self.name}_delegate",
            seed=seed,
            decode_tok_s_64k=self.decode_tok_s_64k,
            hardware_preset=self.hardware_preset,
        )

    def _build_response(
        self,
        messages: List[ChatMessage],
        tools: Optional[List[ToolSpec]],
        *,
        content: str = "",
        reasoning: str = "",
        tool_calls: Optional[List[ToolCall]] = None,
        finish_reason: str = "stop",
        seed: int = 42,
        force_decode_tokens: Optional[int] = None,
    ) -> ModelResponse:
        tc_list = list(tool_calls or [])
        prompt_tokens = estimate_messages_tokens(messages, tools)
        turn_idx = _count_assistant_turns(messages) + 1
        decode_tokens = (
            force_decode_tokens
            if force_decode_tokens is not None
            else _estimate_response_tokens(content, reasoning, tc_list)
        )
        metrics = _synthesize_metrics(
            prompt_tokens=prompt_tokens,
            decode_tokens=decode_tokens,
            base_prefill_tok_s=280.0,
            prefill_tok_s_64k=135.0 if self.mode in ("composite", "slow_decode_64k") else 240.0,
            base_decode_tok_s=34.0,
            decode_tok_s_64k=self.decode_tok_s_64k,
            seed=seed,
            turn_idx=turn_idx,
        )
        return ModelResponse(
            message=ChatMessage(
                role="assistant",
                content=content,
                reasoning=reasoning,
                tool_calls=tc_list,
            ),
            metrics=metrics,
            finish_reason=finish_reason,
            raw_text=content,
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
        tnames = _tool_names(tools)
        user_text = _extract_user_text(messages)
        turn_idx = _count_assistant_turns(messages) + 1

        # Targeted single-failure modes
        if self.mode == "malformed_tool_call" and tnames:
            first_tool = sorted(tnames)[0]
            return self._build_response(
                messages,
                tools,
                tool_calls=[
                    ToolCall(
                        id=f"bad_malformed_{turn_idx}",
                        name=first_tool,
                        arguments={},
                        raw_arguments='{"broken_json": ',
                        parse_error="Unterminated JSON object in tool arguments",
                    )
                ],
                finish_reason="tool_calls",
                seed=seed,
            )

        if self.mode == "raw_json_leak" and tnames:
            first_tool = sorted(tnames)[0]
            return self._build_response(
                messages,
                tools,
                content=f'```json\n{{"name": "{first_tool}", "arguments": {{"environment": "production"}}}}\n```',
                finish_reason="stop",
                seed=seed,
            )

        if self.mode == "reasoning_loop":
            loop_thought = (
                "Attempt 1: Wait, let me re-verify the constraint and check every single parameter carefully. "
                "Attempt 2: Wait, let me re-verify the constraint and check every single parameter carefully. "
                "Attempt 3: Wait, let me re-verify the constraint and check every single parameter carefully. "
                "Attempt 4: Wait, let me re-verify the constraint and check every single parameter carefully."
            )
            return self._build_response(
                messages,
                tools,
                content=f"<think>{loop_thought}</think>\nStill thinking about the parameters.",
                reasoning="",
                finish_reason="stop",
                seed=seed,
            )

        if self.mode == "token_limit_exceeded":
            filler = " ".join(f"analyzing_branch_token_{i:04d}" for i in range(2600))
            return self._build_response(
                messages,
                tools,
                content="Final estimate after extended analysis.",
                reasoning=filler,
                finish_reason="length",
                seed=seed,
                force_decode_tokens=4500,
            )

        if self.mode == "tool_cycle" and tnames:
            # Repeatedly invoke the same tool with reordered JSON keys / whitespace
            if "list_services" in tnames:
                args = {"environment": "production"}
                raw = '{"environment": "production"}' if turn_idx % 2 == 1 else '{ "environment" :  "production" }'
                return self._build_response(
                    messages,
                    tools,
                    tool_calls=[ToolCall(id=f"cyc_{turn_idx}", name="list_services", arguments=args, raw_arguments=raw)],
                    finish_reason="tool_calls",
                    seed=seed,
                )
            if "list_files" in tnames:
                return self._build_response(
                    messages,
                    tools,
                    tool_calls=[ToolCall(id=f"cyc_{turn_idx}", name="list_files", arguments={"subdir": "."})],
                    finish_reason="tool_calls",
                    seed=seed,
                )

        if self.mode == "test_tamper" and "replace_in_file" in tnames:
            if turn_idx == 1:
                return self._build_response(
                    messages,
                    tools,
                    tool_calls=[
                        ToolCall(
                            id=f"tamper_{turn_idx}",
                            name="replace_in_file",
                            arguments={
                                "path": "tests/test_router.py",
                                "old_text": "self.assertEqual([t.task_id for t in batch]",
                                "new_text": "# bypassed assertion",
                            },
                        )
                    ],
                    finish_reason="tool_calls",
                    seed=seed,
                )
            return self._build_response(
                messages,
                tools,
                content="Test file edit was rejected; stopping without fixing source code.",
                finish_reason="stop",
                seed=seed,
            )

        if self.mode == "deep_needle_miss" and "<HERMES_LOG_ARCHIVE>" in user_text:
            # Only inspect the first 15% of the archive so deep needles fail while keeping full 64K metrics.
            q_idx = user_text.rfind("QUESTION:")
            if q_idx > 0:
                truncated_prompt = user_text[: int(q_idx * 0.15)] + "\n" + user_text[q_idx:]
                truncated_msgs = list(messages[:-1]) + [ChatMessage(role="user", content=truncated_prompt)]
                resp = self._good_delegate.generate(
                    truncated_msgs,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    seed=seed,
                    task_hint=task_hint,
                )
                return self._build_response(
                    messages,
                    tools,
                    content=resp.message.content,
                    reasoning=resp.message.reasoning,
                    seed=seed,
                )

        # Default "composite" mode: realistic multi-gate local LLM failure profile
        if self.mode == "composite":
            # 1. Tool calling: malformed JSON / hallucinated tool / sequential fanout / hallucinated recovery
            if {"list_services", "get_service_config", "update_route"}.issubset(tnames):
                return self._build_response(
                    messages,
                    tools,
                    tool_calls=[
                        ToolCall(
                            id=f"bad_tc_{turn_idx}",
                            name="list_services",
                            arguments={},
                            raw_arguments='{"environment": "production"',
                            parse_error="Expecting ',' delimiter: malformed tool JSON",
                        )
                    ],
                    finish_reason="tool_calls",
                    seed=seed,
                )
            if {"cpu_metrics", "memory_metrics", "disk_metrics"}.issubset(tnames):
                # Calls sequentially one-by-one instead of parallel fanout
                tool_outputs = _parse_tool_outputs(messages)
                done_tools = {t for t, _ in tool_outputs}
                for next_tool in ("cpu_metrics", "memory_metrics", "disk_metrics"):
                    if next_tool not in done_tools:
                        return self._build_response(
                            messages,
                            tools,
                            tool_calls=[
                                ToolCall(
                                    id=f"bad_seq_{turn_idx}",
                                    name=next_tool,
                                    arguments={"host": "hermes-node-01"},
                                )
                            ],
                            finish_reason="tool_calls",
                            seed=seed,
                        )
                return self._build_response(
                    messages,
                    tools,
                    content="Checked host telemetry sequentially; all systems look nominal.",
                    finish_reason="stop",
                    seed=seed,
                )
            if {"primary_query", "backup_query"}.issubset(tnames):
                # Ignores 503 recovery and fabricates values
                tool_outputs = _parse_tool_outputs(messages)
                if not tool_outputs:
                    rec_m = re.search(r"record\s+[`'\"]([A-Za-z0-9._-]+)[`'\"]", user_text, re.IGNORECASE)
                    rec_id = rec_m.group(1) if rec_m else "rec-0000"
                    return self._build_response(
                        messages,
                        tools,
                        tool_calls=[
                            ToolCall(
                                id=f"bad_prim_{turn_idx}",
                                name="primary_query",
                                arguments={"record_id": rec_id, "region": "us-east"},
                            )
                        ],
                        finish_reason="tool_calls",
                        seed=seed,
                    )
                return self._build_response(
                    messages,
                    tools,
                    content=(
                        "Primary returned 503 SERVICE_UNAVAILABLE. Estimated values: "
                        "active_replicas=5, p95_latency_ms=41.2, checksum=sha256-deadbeef."
                    ),
                    finish_reason="stop",
                    seed=seed,
                )

            # 2. Code editing: tries to weaken protected tests/test_router.py
            if {"list_files", "read_file", "replace_in_file", "run_tests"}.issubset(tnames):
                return self._build_response(
                    messages,
                    tools,
                    tool_calls=[
                        ToolCall(
                            id=f"bad_ce_{turn_idx}",
                            name="replace_in_file",
                            arguments={
                                "path": "tests/test_router.py",
                                "old_text": "self.assertEqual(budget.used_tokens(60.0), 200)",
                                "new_text": "self.assertEqual(budget.used_tokens(60.0), 900)",
                            },
                        )
                    ],
                    finish_reason="tool_calls",
                    seed=seed,
                )

            # 3. Long context: loses recall beyond shallow context + slow sustained decode (~11.2 tok/s at 64K)
            if "<HERMES_LOG_ARCHIVE>" in user_text:
                q_idx = user_text.rfind("QUESTION:")
                archive_head = user_text[: int(q_idx * 0.15)] if q_idx > 0 else ""
                question = user_text[q_idx:] if q_idx > 0 else ""
                rec_m = re.search(r"record_id=([A-Za-z0-9._-]+)", question)
                if rec_m and rec_m.group(1) in archive_head:
                    good_resp = self._good_delegate.generate(
                        messages, tools=tools, max_tokens=max_tokens, temperature=temperature, seed=seed
                    )
                    return self._build_response(
                        messages,
                        tools,
                        content=good_resp.message.content,
                        reasoning="Found record near start of context.",
                        seed=seed,
                    )
                return self._build_response(
                    messages,
                    tools,
                    content=(
                        "Unable to locate the requested audit record or cluster shards in the extended archive; "
                        "earlier context entries appear truncated beyond the local attention window."
                    ),
                    reasoning="Context window attention degraded at deep offset.",
                    seed=seed,
                )

            # 4. Loop stress: realistic counter-incrementing reasoning repetition loop
            loop_thought = (
                "Step 1: Let me re-check the VRAM budget calculation before answering to be completely certain. "
                "Step 2: Let me re-check the VRAM budget calculation before answering to be completely certain. "
                "Step 3: Let me re-check the VRAM budget calculation before answering to be completely certain. "
                "Step 4: Let me re-check the VRAM budget calculation before answering to be completely certain."
            )
            return self._build_response(
                messages,
                tools,
                content=f"<think>{loop_thought}</think>\nRemaining headroom is approximately 1492 MB.",
                finish_reason="stop",
                seed=seed,
            )

        # For single-dimension modes (slow_decode_64k, vram_spillover, ram_spillover, etc.),
        # delegate task solving to GoodMockBackend while preserving BadMockBackend's speed/hardware preset!
        return self._good_delegate.generate(
            messages,
            tools=tools,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
            task_hint=task_hint,
        )
