# Hermes Local LLM Benchmark Suite (`hermes_bench`)

A reproducible, pure Python 3.12 standard-library benchmark suite for evaluating local LLMs as the brain of the **Hermes** agent at **64K context (`65536` tokens)** on **RTX 3060 Ti (`8192 MB` VRAM) + `16384 MB` system RAM**.

- **Zero external dependencies:** Pure Python 3.12 stdlib only (no `pip install`, no closed runtimes).
- **Zero model downloads required for verification:** Built-in deterministic `good_mock` and `bad_mock` backends exercise every benchmark suite and cutoff gate offline.
- **OpenAI-compatible local server support:** Pure stdlib `urllib.request` SSE streaming backend (`openai_compat`) works with `llama.cpp` server, `vLLM`, `ollama`, and any OpenAI-compatible local endpoint.

---

## Requirements & Setup

- Python **3.12+** (standard library only).
- Run directly from the repository root with `python3 -m hermes_bench ...`:

```bash
python3 --version
python3 -m hermes_bench list-profiles
```

---

## Benchmark Suites

1. **Tool Calling (`tool_calling`)**: Multi-turn sequential tool chains, parallel tool fanout in a single turn, structured error injection & recovery, and strict schema / clean tool-call validation (rejecting malformed JSON, leaked tool-call markup, unknown tools, and invalid parameter types).
2. **Code Editing (`code_edit`)**: Isolated temporary copy of `fixtures/sample_repo` with baseline failing tests verified beforehand, read-only SHA-256 lock on `tests/*.py`, path-traversal jail, and full `unittest` verification after edits.
3. **Long Context at 64K (`long_context`)**: Needle-in-a-haystack across depths `[0.05, 0.25, 0.50, 0.75, 0.95]` plus multi-needle cross-reference synthesis at `65536` tokens, measuring separate prefill throughput, TTFT, sustained decode throughput, and recall accuracy.
4. **Loop & Repetition Stress (`loop_stress` + per-turn monitoring)**: Detects reasoning loops, content repetition, alternating tool-call cycles, and reasoning/output token-limit breaches across every turn of every task.
5. **Hardware Budget Telemetry (`hardware`)**: Samples VRAM and system RAM across context growth via a real system sampler (`nvidia-smi` + `/proc/meminfo`) or deterministic mock presets calibrated for RTX 3060 Ti 8 GB + 16 GB RAM.

---

## Built-in Model Profiles

All built-in profiles in [`hermes_bench/profiles/defaults.json`](hermes_bench/profiles/defaults.json) are calibrated for:
- **Target context:** `65536` tokens (64K)
- **Hardware budget:** `8192 MB` VRAM (RTX 3060 Ti 8 GB) & `16384 MB` system RAM
- **Sustained decode threshold at 64K:** strictly `> 15.0 tok/s`

| Profile ID | Display Name | Status | Quantization | Notes |
|---|---|---|---|---|
| `qwen3.6-baseline` | Qwen3.6 baseline | `baseline` | `Q4_K_M` | Reference baseline for comparisons and deltas |
| `pack-of-pups` | Pack of Pups | `candidate` | `Q4_K_M` | Candidate local agent model |
| `neutrino-2` | Neutrino-2 | `candidate` | `Q4_K_M` | Candidate local agent model |
| `atomicchat-iq3` | AtomicChat IQ3 | `candidate` | `IQ3_M` | 3-bit importance-quantized VRAM-efficient candidate |
| `puli` | Puli | `observation` (`em observação`) | `Q4_K_M` | Tracked in observation status; **never exempted** from any cutoff gate |

### Custom Profile Overrides & Extensions

Pass `--config path/to/profiles.json` to override fields on any built-in profile or register new profiles:

```json
{
  "profiles": [
    {
      "id": "puli",
      "quantization": "IQ4_XS",
      "notes": "Puli IQ4_XS em observação — mesmo corte rígido."
    },
    {
      "id": "my-custom-7b",
      "display_name": "My Custom 7B",
      "status": "candidate",
      "quantization": "Q4_K_M",
      "notes": "Custom local evaluation profile",
      "min_sustained_decode_tok_s_at_64k": 18.0
    }
  ]
}
```

---

## Hard Cutoff Criteria

Every run is evaluated by [`evaluate_run`](hermes_bench/reporting/evaluator.py). **ALL 6 gates must pass** for `overall_passed = True` (including `observation` profiles like `puli`):

| Gate | Requirement | Anti-Spoofing Protections |
|---|---|---|
| `clean_tool_calls` | `>= 1` `tool_calling` task executed, 100% passed, `clean_tool_calls == True`, and `0` `tool_call_errors` across all tasks | Checks errors and `clean_tool_calls` across **every** category, not just `tool_calling` |
| `no_reasoning_loop` | `0` tasks with `loop_detected == True`, `limit_exceeded == True`, or failed `loop_stress` | Checks all tasks plus token-limit breaches |
| `sustained_decode_64k` | Sustained decode strictly `> 15.0 tok/s` (`15.0` fails) | Uses only calls with `context_tokens >= int(target_context * 0.95)` (`>= 62259`) and `decode_tokens >= 16`; uses tail-window sustained chunk rate capped by `decode_tokens / (decode_ms / 1000)`; fails if no qualifying 64K metrics exist |
| `code_edit_tests` | `>= 1` `code_edit` task executed, pass rate `>= 1.0` | Requires `test_integrity_ok` not `False`, no `test_integrity_errors`, and verified failing baseline |
| `long_context_recall` | `>= 1` `long_context` task executed, mean recall `>= 0.90` | Rejects deep-depth total blackouts (`score == 0.0` at depth `>= 0.50` or multi-needle) even if overall mean `>= 0.90` |
| `hardware_budget` | `samples_count > 0`, peak VRAM `<= 8192 MB`, peak RAM `<= 16384 MB` | Validates raw samples and peak values directly against profile budgets, not just summary booleans |

---

## CLI Usage

### 1. List Profiles

```bash
python3 -m hermes_bench list-profiles
python3 -m hermes_bench list-profiles --config custom_profiles.json --json
```

### 2. Run a Benchmark

Exit code is **`0`** when `overall_passed` is `True` and **`1`** when any hard cutoff gate fails (exit code `2` on invalid arguments/config).

```bash
# Passing deterministic mock run (Qwen3.6 baseline) -> exit code 0
python3 -m hermes_bench run \
  --backend good_mock \
  --profile qwen3.6-baseline \
  --output-dir ./reports \
  --seed 42

# Failing deterministic mock run (Puli in observation) -> exit code 1
python3 -m hermes_bench run \
  --backend bad_mock \
  --profile puli \
  --output-dir ./reports \
  --seed 42

# Real local OpenAI-compatible server (e.g. llama-server / vLLM / Ollama)
python3 -m hermes_bench run \
  --backend openai_compat \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3.6-q4km \
  --profile qwen3.6-baseline \
  --hardware-mode system \
  --output-dir ./reports
```

Each run writes both `run_<run_id>.json` and `run_<run_id>.md` to `--output-dir`.

### 3. Compare Multiple Runs

```bash
python3 -m hermes_bench compare \
  ./reports/run_qwen3.6-baseline_good_mock_s42.json \
  ./reports/run_puli_bad_mock_s42.json \
  --output-dir ./reports/comparison
```

Generates deterministic `comparison.json` and `comparison.md` containing:
- Side-by-side summary table across all runs
- Signed delta table relative to the baseline run
- Gate-by-gate pass/fail matrix with exact failure reasons
- Per-task comparison matrix (including `[LOOP]` and `[TOOL_ERR]` flags)
- Reproducibility metadata (seed, target context, git branch/commit, hardware sampler source)

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
