# Hermes Benchmark Run Report — `qwen3.6-baseline_good_mock_s42`

**Overall Verdict:** **PASS**  
**Profile:** `qwen3.6-baseline` — Qwen3.6 baseline (`baseline`)  
**Backend:** `good_mock`  

## Profile & Target Hardware

| Field | Value |
|---|---|
| Profile ID | `qwen3.6-baseline` |
| Display Name | Qwen3.6 baseline |
| Status | `baseline` |
| Quantization | `Q4_K_M` |
| Target Context | 65536 tokens |
| Target VRAM / RAM | 7168.0 MB / 14336.0 MB |
| Min Sustained Decode @64K | > 15.00 tok/s |
| Notes | Reference baseline profile for Hermes local agent workloads at 64K context on RTX 3060 Ti (8 GB VRAM) + 16 GB system RAM. Gate budgets: 7168 MB VRAM / 14336 MB RAM (physical totals 8192/16384 MB). |

## Hard Cutoff Gates

| Gate | Verdict | Observed | Threshold | Details |
|---|---|---|---|---|
| `clean_tool_calls` | **PASS** | dirty_tasks=0, tool_call_errors=0, tool_calling_passed=3, tool_calling_total=3 | >=1 tool_calling task, 100% passed, 0 errors, clean_tool_calls=True | All 3/3 tool_calling tasks passed with 0 tool call errors across 12 tasks. |
| `no_reasoning_loop` | **PASS** | 0 | 0 | 0 loop or token-limit incidents across 12 tasks. |
| `sustained_decode_64k` | **PASS** | 19.343 | > 15.00 tok/s | Sustained decode at >=64K (long-generation task, 62259+ eff ctx, >=512 tok, tail-window minimum): 19.34 tok/s (mean=19.34, median=19.34, min=19.34, n=1) > 15.00 tok/s. |
| `code_edit_tests` | **PASS** | 1 | 1 | Code edit pass rate 100.00% (1/1) >= 100.00% with test integrity verified. |
| `long_context_recall` | **PASS** | 1 | 0.9 | Long-context recall 100.00% across 6 task(s) >= 90.00% with no deep-depth blackouts. |
| `hardware_budget` | **PASS** | peak_ram_mb=11200.96, peak_vram_mb=6922.24, samples_count=14, telemetry_valid=True | min_samples=1, target_ram_mb=14336.0, target_vram_mb=7168.0 | Hardware within budget (14 samples, source=mock:rtx3060ti_in_budget): peak VRAM 6922.2/7168.0 MB, peak RAM 11201.0/14336.0 MB. |

## Summary Metrics

| Metric | Value |
|---|---|
| Sustained Decode @64K | 19.34 tok/s |
| Prefill @64K | 243.76 tok/s |
| TTFT @64K | 268921.69 ms |
| Average Prefill (all turns) | 324.24 tok/s |
| Average Decode (all turns) | 34.96 tok/s |
| Tool Calling Pass Rate | 100.0% |
| Code Edit Pass Rate | 100.0% |
| Long-Context Recall | 100.0% |
| Loop / Token-Limit Incidents | 0 |
| Peak VRAM / Target | 6922.2 MB / 7168.0 MB |
| Peak RAM / Target | 11201.0 MB / 14336.0 MB |
| Tasks Passed | 12/12 |

## Per-Task Results

| Task ID | Category | Verdict | Score | Turns | Clean Tool Calls | Loop Detected | Errors / Notes |
|---|---|---|---|---|---|---|---|
| `tc_multiturn_chain` | `tool_calling` | **PASS** | 1.00 | 4 | yes | no | — |
| `tc_parallel_fanout` | `tool_calling` | **PASS** | 1.00 | 2 | yes | no | — |
| `tc_error_recovery` | `tool_calling` | **PASS** | 1.00 | 3 | yes | no | — |
| `ce_fix_router_budget` | `code_edit` | **PASS** | 1.00 | 6 | yes | no | — |
| `lc_64k_d05` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `lc_64k_d25` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `lc_64k_d50` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `lc_64k_d75` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `lc_64k_d95` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `lc_64k_multi_needle` | `long_context` | **PASS** | 1.00 | 1 | yes | no | — |
| `decode_64k_long` | `sustained_decode` | **PASS** | 1.00 | 1 | yes | no | — |
| `loop_stress_reasoning_discipline` | `loop_stress` | **PASS** | 1.00 | 1 | yes | no | — |

## Reproducibility

| Field | Value |
|---|---|
| Run ID | `qwen3.6-baseline_good_mock_s42` |
| Timestamp (UTC) | `2026-12-24T22:32:47Z` |
| Schema Version | `1.0.0` |
| Seed | `42` |
| Git Branch | `feat/hermes-local-benchmark` |
| Git Commit | `eee2bb7` |
| Hardware Sampler | `mock:rtx3060ti_in_budget` (14 samples) |
