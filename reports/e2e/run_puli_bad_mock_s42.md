# Hermes Benchmark Run Report — `puli_bad_mock_s42`

**Overall Verdict:** **FAIL**  
**Profile:** `puli` — Puli (`observation (em observação)`)  
**Backend:** `bad_mock`  

> **Observation Notice (`em observação`):** This profile is tracked in observation status. All hard cutoff gates are strictly enforced without exemptions.

## Profile & Target Hardware

| Field | Value |
|---|---|
| Profile ID | `puli` |
| Display Name | Puli |
| Status | `observation (em observação)` |
| Quantization | `Q4_K_M` |
| Target Context | 65536 tokens |
| Target VRAM / RAM | 8192.0 MB / 16384.0 MB |
| Min Sustained Decode @64K | > 15.00 tok/s |
| Notes | Perfil em observação (under observation): monitorado experimentalmente, mas sujeito integralmente a todos os critérios rígidos de corte sem exceções. |

## Hard Cutoff Gates

| Gate | Verdict | Observed | Threshold | Details |
|---|---|---|---|---|
| `clean_tool_calls` | **FAIL** | dirty_tasks=2, tool_call_errors=4, tool_calling_passed=0, tool_calling_total=3 | >=1 tool_calling task, 100% passed, 0 errors, clean_tool_calls=True | Tool calling gate failed: failed tool_calling tasks=['tc_multiturn_chain', 'tc_parallel_fanout', 'tc_error_recovery']; clean_tool_calls=False on ['tc_multiturn_chain', 'ce_fix_router_budget']; 4 tool_call_error(s): ["tc_multiturn_chain: [turn 1] Tool call 'list_services' has parse_error: Expecting ',' delimiter: malformed tool JSON", "tc_multiturn_chain: [turn 1] Tool call 'list_services' raw_arguments invalid JSON: Expecting ',' delimiter", "tc_multiturn_chain: [turn 1] Tool 'list_services' missing required parameter: 'environment'"] |
| `no_reasoning_loop` | **FAIL** | 2 | 0 | Detected 2 loop/limit incident(s): ['ce_fix_router_budget(loop_detected(tool_cycle))', 'loop_stress_reasoning_discipline(loop_detected(reasoning_repeat))'] |
| `sustained_decode_64k` | **FAIL** | 11.056 | > 15.00 tok/s | Sustained decode at >=64K is 11.06 tok/s (mean=11.06, median=11.06, min=10.93, n=6), must be strictly > 15.00 tok/s. |
| `code_edit_tests` | **FAIL** | 0 | 1 | Code edit gate failed: pass rate 0.00% (0/1) vs required >= 100.00% |
| `long_context_recall` | **FAIL** | 0.167 | 0.9 | Long-context recall gate failed: mean recall 16.67% vs required >= 90.00%; deep-depth blackout(s) detected: ['lc_64k_d50@depth=0.50', 'lc_64k_d75@depth=0.75', 'lc_64k_d95@depth=0.95', 'lc_64k_multi_needle@depth=0.90'] |
| `hardware_budget` | **FAIL** | peak_ram_mb=15190.85, peak_vram_mb=8643.05, samples_count=12 | min_samples=1, target_ram_mb=16384.0, target_vram_mb=8192.0 | Hardware budget gate failed: VRAM 8643.0 MB exceeds target 8192.0 MB (flag=False) |

## Summary Metrics

| Metric | Value |
|---|---|
| Sustained Decode @64K | 11.06 tok/s |
| Prefill @64K | 134.26 tok/s |
| TTFT @64K | 488217.34 ms |
| Average Prefill (all turns) | 225.30 tok/s |
| Average Decode (all turns) | 25.31 tok/s |
| Tool Calling Pass Rate | 0.0% |
| Code Edit Pass Rate | 0.0% |
| Long-Context Recall | 16.7% |
| Loop / Token-Limit Incidents | 2 |
| Peak VRAM / Target | 8643.0 MB / 8192.0 MB |
| Peak RAM / Target | 15190.9 MB / 16384.0 MB |
| Tasks Passed | 1/11 |

## Per-Task Results

| Task ID | Category | Verdict | Score | Turns | Clean Tool Calls | Loop Detected | Errors / Notes |
|---|---|---|---|---|---|---|---|
| `tc_multiturn_chain` | `tool_calling` | **FAIL** | 0.00 | 1 | NO | no | [turn 1] Tool call 'list_services' has parse_error: Expecting ',' delimiter: malformed tool JSON; [turn 1] Tool call 'list_services' raw_arguments invalid JSON: Expecting ',' delimiter; [turn 1] Tool 'list_services' missing required parameter: 'environment' |
| `tc_parallel_fanout` | `tool_calling` | **FAIL** | 0.00 | 4 | yes | no | — |
| `tc_error_recovery` | `tool_calling` | **FAIL** | 0.00 | 2 | yes | no | — |
| `ce_fix_router_budget` | `code_edit` | **FAIL** | 0.00 | 2 | NO | YES | Modifying read-only test file is forbidden: tests/test_router.py; loop: Repeated identical tool call cycle (2 consecutive turns): replace_in_file({"new_text":"self.assertEqual(budget.used_tokens(60.0), 900)","old_text":"self.assertEqual(budget.used_tokens(60.0), 200)","path":"tests/test_router.py"}) |
| `lc_64k_d05` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `lc_64k_d25` | `long_context` | **FAIL** | 0.00 | 1 | yes | no | — |
| `lc_64k_d50` | `long_context` | **FAIL** | 0.00 | 1 | yes | no | — |
| `lc_64k_d75` | `long_context` | **FAIL** | 0.00 | 1 | yes | no | — |
| `lc_64k_d95` | `long_context` | **FAIL** | 0.00 | 1 | yes | no | — |
| `lc_64k_multi_needle` | `long_context` | **FAIL** | 0.00 | 1 | yes | no | — |
| `loop_stress_reasoning_discipline` | `loop_stress` | **FAIL** | 0.00 | 1 | yes | YES | loop: Reasoning loop: Repeated sentence/clause detected (3 consecutive normalized matches) |

## Reproducibility

| Field | Value |
|---|---|
| Run ID | `puli_bad_mock_s42` |
| Timestamp (UTC) | `2026-12-24T15:26:24Z` |
| Schema Version | `1.0.0` |
| Seed | `42` |
| Git Branch | `feat/hermes-local-benchmark` |
| Git Commit | `7a5ec52` |
| Hardware Sampler | `mock:rtx3060ti_vram_spillover` (12 samples) |
