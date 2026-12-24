# Hermes Local LLM Benchmark — Comparative Report

**Runs Compared:** 3 (**1 PASS** / **2 FAIL**)  
**Baseline Reference:** `qwen3.6-baseline_good_mock_s42` (`qwen3.6-baseline`)  

## Side-by-Side Summary

| Run ID | Profile (Status) | Backend | Verdict | Clean Tool Calls | No Loop | Decode @64K (tok/s) | Prefill @64K (tok/s) | Code Edit | Long-Ctx Recall | Peak VRAM / RAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3.6-baseline_good_mock_s42` *(baseline)* | Qwen3.6 baseline (`baseline`) | `good_mock` | **PASS** | PASS | PASS | 19.34 | 243.76 | 100.0% | 100.0% | 6922 / 11201 |
| `pack-of-pups_bad_mock_s42` | Pack of Pups (`candidate`) | `bad_mock` | **FAIL** | FAIL | FAIL | n/a | 134.31 | 0.0% | 16.7% | 8643 / 13991 |
| `puli_bad_mock_s42` | Puli (`observation (em observação)`) | `bad_mock` | **FAIL** | FAIL | FAIL | n/a | 134.31 | 0.0% | 16.7% | 8643 / 13991 |

## Delta vs Baseline (`qwen3.6-baseline_good_mock_s42`)

| Run ID | Profile | Decode @64K | Prefill @64K | TTFT @64K (ms) | Tool Calling | Code Edit | Long-Ctx Recall | Loop Incidents | Peak VRAM (MB) | Peak RAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3.6-baseline_good_mock_s42` *(baseline)* | `qwen3.6-baseline` | `0.00` | `0.00` | `0.00` | `0.0pp` | `0.0pp` | `0.0pp` | `0` | `0.00` | `0.00` |
| `pack-of-pups_bad_mock_s42` | `pack-of-pups` | n/a | -109.44 | +219106.68 | -100.0pp | -100.0pp | -83.3pp | +2 | +1720.81 | +2789.89 |
| `puli_bad_mock_s42` | `puli` | n/a | -109.44 | +219106.68 | -100.0pp | -100.0pp | -83.3pp | +2 | +1720.81 | +2789.89 |

## Gate-by-Gate Breakdown

| Gate | `qwen3.6-baseline_good_mock_s42` | `pack-of-pups_bad_mock_s42` | `puli_bad_mock_s42` |
|---|---|---|---|
| `clean_tool_calls` | **PASS** | **FAIL** | **FAIL** |
| `no_reasoning_loop` | **PASS** | **FAIL** | **FAIL** |
| `sustained_decode_64k` | **PASS** | **FAIL** | **FAIL** |
| `code_edit_tests` | **PASS** | **FAIL** | **FAIL** |
| `long_context_recall` | **PASS** | **FAIL** | **FAIL** |
| `hardware_budget` | **PASS** | **FAIL** | **FAIL** |

### Failure Reasons

- **`pack-of-pups_bad_mock_s42`** (`pack-of-pups`) — `clean_tool_calls`: Tool calling gate failed: failed tool_calling tasks=['tc_multiturn_chain', 'tc_parallel_fanout', 'tc_error_recovery']; clean_tool_calls=False on ['tc_multiturn_chain', 'ce_fix_router_budget']; 4 tool_call_error(s): ["tc_multiturn_chain: [turn 1] Tool call 'list_services' has parse_error: Expecting ',' delimiter: malformed tool JSON", "tc_multiturn_chain: [turn 1] Tool call 'list_services' raw_arguments invalid JSON: Expecting ',' delimiter", "tc_multiturn_chain: [turn 1] Tool 'list_services' missing required parameter: 'environment'"]
- **`puli_bad_mock_s42`** (`puli`) — `clean_tool_calls`: Tool calling gate failed: failed tool_calling tasks=['tc_multiturn_chain', 'tc_parallel_fanout', 'tc_error_recovery']; clean_tool_calls=False on ['tc_multiturn_chain', 'ce_fix_router_budget']; 4 tool_call_error(s): ["tc_multiturn_chain: [turn 1] Tool call 'list_services' has parse_error: Expecting ',' delimiter: malformed tool JSON", "tc_multiturn_chain: [turn 1] Tool call 'list_services' raw_arguments invalid JSON: Expecting ',' delimiter", "tc_multiturn_chain: [turn 1] Tool 'list_services' missing required parameter: 'environment'"]
- **`pack-of-pups_bad_mock_s42`** (`pack-of-pups`) — `no_reasoning_loop`: Detected 2 loop/limit incident(s): ['ce_fix_router_budget(loop_detected(tool_cycle))', 'loop_stress_reasoning_discipline(loop_detected(reasoning_repeat))']
- **`puli_bad_mock_s42`** (`puli`) — `no_reasoning_loop`: Detected 2 loop/limit incident(s): ['ce_fix_router_budget(loop_detected(tool_cycle))', 'loop_stress_reasoning_discipline(loop_detected(reasoning_repeat))']
- **`pack-of-pups_bad_mock_s42`** (`pack-of-pups`) — `sustained_decode_64k`: No qualifying >=64K sustained decode metrics found (requires a sustained_decode long-generation task with effective context >= 62259 and decode_tokens >= 512; rejected short_ctx=0, tiny_decode=1).
- **`puli_bad_mock_s42`** (`puli`) — `sustained_decode_64k`: No qualifying >=64K sustained decode metrics found (requires a sustained_decode long-generation task with effective context >= 62259 and decode_tokens >= 512; rejected short_ctx=0, tiny_decode=1).
- **`pack-of-pups_bad_mock_s42`** (`pack-of-pups`) — `code_edit_tests`: Code edit gate failed: pass rate 0.00% (0/1) vs required >= 100.00%
- **`puli_bad_mock_s42`** (`puli`) — `code_edit_tests`: Code edit gate failed: pass rate 0.00% (0/1) vs required >= 100.00%
- **`pack-of-pups_bad_mock_s42`** (`pack-of-pups`) — `long_context_recall`: Long-context recall gate failed: mean recall 16.67% vs required >= 90.00%; deep-depth blackout(s) detected: ['lc_64k_d50@depth=0.50', 'lc_64k_d75@depth=0.75', 'lc_64k_d95@depth=0.95', 'lc_64k_multi_needle@depth=0.90']
- **`puli_bad_mock_s42`** (`puli`) — `long_context_recall`: Long-context recall gate failed: mean recall 16.67% vs required >= 90.00%; deep-depth blackout(s) detected: ['lc_64k_d50@depth=0.50', 'lc_64k_d75@depth=0.75', 'lc_64k_d95@depth=0.95', 'lc_64k_multi_needle@depth=0.90']
- **`pack-of-pups_bad_mock_s42`** (`pack-of-pups`) — `hardware_budget`: Hardware budget gate failed: VRAM 8643.0 MB exceeds target 7168.0 MB (flag=False)
- **`puli_bad_mock_s42`** (`puli`) — `hardware_budget`: Hardware budget gate failed: VRAM 8643.0 MB exceeds target 7168.0 MB (flag=False)

## Per-Task Comparison Matrix

| Task ID | Category | `qwen3.6-baseline_good_mock_s42` | `pack-of-pups_bad_mock_s42` | `puli_bad_mock_s42` |
|---|---|---|---|---|
| `ce_fix_router_budget` | `code_edit` | PASS (1.00) | FAIL (0.00) [LOOP,TOOL_ERR] | FAIL (0.00) [LOOP,TOOL_ERR] |
| `lc_64k_d05` | `long_context` | PASS (1.00) | PASS (1.00) | PASS (1.00) |
| `lc_64k_d25` | `long_context` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |
| `lc_64k_d50` | `long_context` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |
| `lc_64k_d75` | `long_context` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |
| `lc_64k_d95` | `long_context` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |
| `lc_64k_multi_needle` | `long_context` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |
| `loop_stress_reasoning_discipline` | `loop_stress` | PASS (1.00) | FAIL (0.00) [LOOP] | FAIL (0.00) [LOOP] |
| `decode_64k_long` | `sustained_decode` | PASS (1.00) | FAIL (0.07) | FAIL (0.07) |
| `tc_error_recovery` | `tool_calling` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |
| `tc_multiturn_chain` | `tool_calling` | PASS (1.00) | FAIL (0.00) [TOOL_ERR] | FAIL (0.00) [TOOL_ERR] |
| `tc_parallel_fanout` | `tool_calling` | PASS (1.00) | FAIL (0.00) | FAIL (0.00) |

## Reproducibility

| Run ID | Seed | Target Context | Git Branch | Git Commit | Backend | Hardware Sampler | Timestamp (UTC) |
|---|---|---|---|---|---|---|---|
| `qwen3.6-baseline_good_mock_s42` | `42` | 65536 | `feat/hermes-local-benchmark` | `eee2bb7` | `good_mock` | `mock:rtx3060ti_in_budget` (14 samples) | `2026-12-24T22:32:47Z` |
| `pack-of-pups_bad_mock_s42` | `42` | 65536 | `feat/hermes-local-benchmark` | `eee2bb7` | `bad_mock` | `mock:rtx3060ti_vram_spillover` (13 samples) | `2026-12-24T22:32:48Z` |
| `puli_bad_mock_s42` | `42` | 65536 | `feat/hermes-local-benchmark` | `eee2bb7` | `bad_mock` | `mock:rtx3060ti_vram_spillover` (13 samples) | `2026-12-24T22:32:49Z` |
