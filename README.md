# Hermes Bench (`hermes_bench`)

Suíte reproduzível de benchmark em **Python 3.12 (100% biblioteca padrão)** para avaliar LLMs locais como cérebro do agente **Hermes**, calibrada para **contexto alvo de 64K (`65536` tokens)** em hardware **NVIDIA RTX 3060 Ti (8 GB VRAM / `8192 MB`) + 16 GB RAM (`16384 MB`)**, com **tetos de gate de `7168 MB` de VRAM e `14336 MB` de RAM** (folga para desktop/SO; os totais físicos são só referência).

- **Zero dependências externas:** pure Python 3.12 stdlib (sem `pip install`, sem SDKs fechados).
- **Zero download de modelos e zero runtime fechado:** inclui backends determinísticos `good_mock` e `bad_mock` para validação ponta a ponta offline, além de cliente HTTP OpenAI-compatível (`openai_compat`) em `urllib.request` puro com streaming SSE.
- **Anti-trapaça auditado adversariamente:** 128 testes unitários e adversariais (`tests/test_adversarial_verifier.py`) cobrindo spoofing de contexto 64K, monkeypatching de `unittest`, vazamento de `<tool_call>` em texto, loops com contadores incrementais e telemetria forjada.
- **Relatórios comparáveis entre rodadas:** exportação determinística em **JSON** e **Markdown** por rodada e matriz comparativa (`compare`) com deltas em relação à baseline.

---

## Visão Geral da Arquitetura

```mermaid
flowchart TD
    CLI["CLI (python3 -m hermes_bench)"] --> Runner["Runner (hermes_bench/runner.py)"]
    Profiles["Perfis JSON (profiles/registry.py)"] --> Runner
    Backend["Backend (good_mock | bad_mock | openai_compat)"] --> Runner
    HW["HardwareSampler (MockHardwareSampler | SystemHardwareSampler)"] --> Runner

    Runner --> TC["(1) Tool Calling Multi-Turno\nChain + Paralelo + Erro/Recuperação"]
    Runner --> CE["(2) Code Edit em Fixture\nTempDir + SHA-256 + Anti-Monkeypatch"]
    Runner --> LC["(4) Contexto Longo 64K\nAgulhas 5%-95% + Multi-Agulha"]
    Runner --> LS["(3) Loop & Repetition Detector\nRaciocínio + Ciclos + Limite de Tokens"]

    TC & CE & LC & LS --> Eval["Evaluator (reporting/evaluator.py)\n6 Gates Rígidos de Corte"]
    HW --> Eval
    Eval --> Comp["Comparator (reporting/comparator.py)\nrun_*.json/md + comparison.json/md"]
```

Para detalhes internos de schemas, separação de prefill/decode, heurísticas de detecção de loop e proteções de sandbox, consulte:
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Arquitetura técnica e contratos de módulo
- [docs/PROFILES_AND_GATES.md](docs/PROFILES_AND_GATES.md) — Guia de perfis, critérios de corte e relatórios comparativos
- [PLAN.md](PLAN.md) — Plano arquitetural e contratos congelados de interface

---

## Requisitos e Instalação

- **Python 3.12+** (somente stdlib; nenhuma dependência adicional).

Clone o repositório e execute diretamente pela raiz:

```bash
python3 --version
python3 -m hermes_bench list-profiles
```

Opcionalmente, instale em modo editável (ainda sem dependências externas) para expor o comando `hermes-bench`:

```bash
pip install --no-build-isolation --no-deps -e .
hermes-bench list-profiles
```

---

## Suítes de Avaliação

| Entregável | Módulo | O que avalia |
|---|---|---|
| **(1) Tool Calling Multi-Turno** | [`hermes_bench/tasks/tool_calling.py`](hermes_bench/tasks/tool_calling.py) | Encadeamento multi-turno (`tc_multiturn_chain`), chamadas paralelas obrigatórias em um único turno (`tc_parallel_fanout`), injeção de erro `503 SERVICE_UNAVAILABLE` com recuperação via fallback (`tc_error_recovery`) e validação estrita de *tool calls limpas* (JSON, schema, tipos, `tool_call_id` único entre turnos, bloqueio de vazamento de JSON/`<tool_call>`/ReAct no texto e números fabricados). |
| **(2) Edição de Código em Fixture** | [`hermes_bench/tasks/code_edit.py`](hermes_bench/tasks/code_edit.py) + [`fixtures/sample_repo/`](fixtures/sample_repo/) | Copia a fixture para um `TemporaryDirectory` isolado, confirma que a baseline falha (4/6 testes), aplica trava SHA-256 somente-leitura em `tests/*.py`, bloqueia path traversal/symlinks e executa `unittest` sob sentinela anti-monkeypatch exigindo 100% de aprovação após o patch. |
| **(3) Detecção de Loop e Limite de Tokens** | [`hermes_bench/loop_detector.py`](hermes_bench/loop_detector.py) | Executado em **todos os turnos de todas as tarefas** + tarefa dedicada `loop_stress_reasoning_discipline`. Detecta repetição em `<think>`/raciocínio, contadores incrementais (`Attempt 1/2/3`, `v1/v2/v3`), stutters de n-gramas, ciclos de ferramentas (`A→A`, `A→B→A→B` normalizando ordem de chaves JSON) e estouro de `max_reasoning_tokens` / `max_output_tokens`. |
| **(4) Contexto Longo a 64K** | [`hermes_bench/tasks/long_context.py`](hermes_bench/tasks/long_context.py) | Gerador determinístico de haystack a `65536` tokens com agulhas simples nas profundidades `5%`, `25%`, `50%`, `75%` e `95%` (com distratores `ARCHIVED`/`SUPERSEDED`) + tarefa `lc_64k_multi_needle` exigindo síntese de 3 shards `PRIMARY` em `10%`, `50%` e `90%`. |
| **(5) Prefill/Decode Separados e VRAM/RAM** | [`hermes_bench/backends/base.py`](hermes_bench/backends/base.py), [`mock.py`](hermes_bench/backends/mock.py), [`hardware.py`](hermes_bench/hardware.py) | Mede separadamente `prefill_tok_s`, `ttft_ms`, `decode_tok_s` e `chunk_decode_tok_s` (taxa sustentada por janela). Interface `HardwareSampler` com `MockHardwareSampler` (presets dentro/fora dos tetos `7168`/`14336 MB`) e `SystemHardwareSampler` (`/proc/meminfo` + `nvidia-smi`), amostrados **em thread a cada ~350 ms durante toda a execução** (`PeriodicHardwareSampler`), não só depois das tarefas. Inclui a tarefa `decode_64k_long` de **decode longo a 64K (geração de 512–1024 tokens)**, única fonte do gate de decode sustentado. |
| **(6) Perfis Configuráveis e Critério de Corte** | [`hermes_bench/profiles/`](hermes_bench/profiles/) + [`reporting/evaluator.py`](hermes_bench/reporting/evaluator.py) | 6 perfis pré-configurados em JSON + suporte a overrides externos via `--config`, avaliados contra 6 gates rígidos sem exceções. |
| **(7) Relatórios Comparáveis (MD e JSON)** | [`hermes_bench/reporting/comparator.py`](hermes_bench/reporting/comparator.py) | Gera `run_<id>.json`/`.md` por rodada e `comparison.json`/`.md` comparando múltiplas rodadas com deltas em relação à baseline, motivos de falha por gate, matriz por tarefa e metadados de reprodutibilidade. |

---

## Perfis de Modelo Incluídos

Definidos em [`hermes_bench/profiles/defaults.json`](hermes_bench/profiles/defaults.json) para **64K tokens (`65536`)**, tetos de **7168 MB VRAM / 14336 MB RAM** (físico: 8192/16384 MB) e decode sustentado estritamente **> 15.0 tok/s**:

| ID do Perfil | Nome | Status | Quantização | Observações |
|---|---|---|---|---|
| `qwen3.6-baseline` | Qwen3.6 baseline | `baseline` | `Q4_K_M` | Referência principal para deltas e comparações |
| `pack-of-pups` | Pack of Pups | `candidate` | `ternary` | Modelo ternário (não Q4_K_M), candidato a cérebro local do Hermes |
| `neutrino-2` | Neutrino-2 | `candidate` | `Q4_K_M` | Candidato a cérebro local do Hermes |
| `atomicchat-iq3` | AtomicChat IQ3 | `candidate` | `IQ3_M` | Candidato IQ3 focado em folga de VRAM na 3060 Ti |
| `glimmer-1.5-iq3` | Glimmer 1.5 IQ3 | `candidate` | `IQ3` | Glimmer 1.5 em IQ3, candidato a cérebro local do Hermes |
| `puli` | Puli | `observation` (*em observação*) | `ternary` | Modelo ternário (não Q4_K_M) em observação; **nunca isento** dos critérios de corte |

---

## Critérios de Corte (Hard Gates)

Uma rodada só recebe veredito **`PASS`** (exit code `0`) quando **todos os 6 gates** passam — inclusive perfis em `observation` como `puli`:

1. **`clean_tool_calls`**: ≥ 1 tarefa de `tool_calling`, 100% aprovadas, `clean_tool_calls == True` e `0` `tool_call_errors` em **todas** as tarefas.
2. **`no_reasoning_loop`**: `0` loops detectados, `0` estouros de limite de tokens e `loop_stress` aprovado.
3. **`sustained_decode_64k`**: decode sustentado **estritamente `> 15.0 tok/s`** (`15.0` reprova) calculado **apenas** sobre a tarefa de decode longo `decode_64k_long` (categoria `sustained_decode`) em ≥ 95% de 64K (`>= 62259` tokens efetivos, limitados pelo prompt estimado) com **`>= 512` tokens decodificados**, usando o **mínimo das janelas da cauda** (segunda metade da geração). Respostas curtas de agulha nunca qualificam.
4. **`code_edit_tests`**: 100% de aprovação na suíte `code_edit` com integridade SHA-256 dos testes intacta e sentinela `unittest` verificada.
5. **`long_context_recall`**: recall médio ≥ `90%` em 64K **e** sem blackout total (`0.0`) em profundidades médias/profundas (`>= 0.50` ou multi-agulha).
6. **`hardware_budget`**: amostras válidas (`len(samples) == samples_count > 0`, coletadas em thread durante a execução), telemetria presente (fonte `no_gpu` ou qualquer amostra com VRAM/RAM `== 0` = **rodada inválida**, gate reprovado; backend real exige telemetria do sistema, mock continua com telemetria mock), pico de VRAM `<= 7168 MB` e pico de RAM `<= 14336 MB` (tetos, não os totais físicos).

---

## Uso da CLI

### 1. Listar Perfis

```bash
python3 -m hermes_bench list-profiles
python3 -m hermes_bench list-profiles --config custom_profiles.json --json
```

### 2. Executar Benchmark contra os Mocks (Offline)

A CLI retorna **exit code `0`** em `PASS`, **`1`** em `FAIL` e **`2`** em erro de configuração/argumentos:

```bash
# Mock bom (Qwen3.6 baseline) -> PASS (exit 0)
python3 -m hermes_bench run \
  --backend good_mock \
  --profile qwen3.6-baseline \
  --output-dir reports/e2e \
  --seed 42

# Mock ruim (Pack of Pups) -> FAIL (exit 1)
python3 -m hermes_bench run \
  --backend bad_mock \
  --profile pack-of-pups \
  --output-dir reports/e2e \
  --seed 42

# Mock ruim (Puli em observação) -> FAIL (exit 1)
python3 -m hermes_bench run \
  --backend bad_mock \
  --profile puli \
  --output-dir reports/e2e \
  --seed 42
```

> Também é possível testar falhas isoladas no `bad_mock` via `--bad-mode` (`composite`, `malformed_tool`, `hallucinated_tool`, `sequential_parallel`, `unrecovered_error`, `reasoning_loop`, `tool_cycle`, `slow_decode`, `broken_code_edit`, `deep_needle_miss`, `vram_spillover`).

### 3. Avaliar Servidor Local OpenAI-Compatível (`llama-server`, `vLLM`, `Ollama`)

Sem instalar nenhum runtime fechado — basta apontar para qualquer endpoint local compatível com `/v1/chat/completions`:

```bash
python3 -m hermes_bench run \
  --backend openai_compat \
  --base-url http://127.0.0.1:8080/v1 \
  --model qwen3.6-q4km \
  --profile qwen3.6-baseline \
  --hardware-mode system \
  --output-dir reports/local \
  --seed 42
```

Flags adicionais de `run`: `--context-tokens` (default `65536`), `--config`, `--run-id`, `--fixture-dir`, `--hardware-mode` (`auto`, `mock_in_budget`, `mock_vram_spillover`, `mock_ram_spillover`, `system`), `--api-key`, `--no-stream`, `--timeout SEGUNDOS` (timeout por requisição do backend `openai_compat`, default `600` — prefill de 64K + decode longo numa placa de 8 GB leva minutos).

### 4. Gerar Relatório Comparativo entre Rodadas

```bash
python3 -m hermes_bench compare \
  reports/e2e/run_qwen3.6-baseline_good_mock_s42.json \
  reports/e2e/run_pack-of-pups_bad_mock_s42.json \
  reports/e2e/run_puli_bad_mock_s42.json \
  --output-dir reports/e2e
```

Gera [`reports/e2e/comparison.md`](reports/e2e/comparison.md) e [`reports/e2e/comparison.json`](reports/e2e/comparison.json).

---

## Exemplo Real de Saída Comparativa (E2E Verificado)

Resultado reproduzível gerado em [`reports/e2e/comparison.md`](reports/e2e/comparison.md) (`seed=42`, contexto `65536`):

| Run ID | Perfil (Status) | Backend | Veredito | Tool Calls | No Loop | Decode @64K (tok/s) | Prefill @64K (tok/s) | Code Edit | Recall 64K | Pico VRAM / RAM (MB) |
|---|---|---|---|---|---|---|---|---|---|---|
| `qwen3.6-baseline_good_mock_s42` *(baseline)* | Qwen3.6 baseline (`baseline`) | `good_mock` | **PASS** | PASS | PASS | `19.34` | `243.76` | `100.0%` | `100.0%` | `6922 / 11201` |
| `pack-of-pups_bad_mock_s42` | Pack of Pups (`candidate`) | `bad_mock` | **FAIL** | FAIL | FAIL | `n/a` (decode longo < 512 tok) | `134.31` | `0.0%` | `16.7%` | `8643 / 13991` |
| `puli_bad_mock_s42` | Puli (`observation (em observação)`) | `bad_mock` | **FAIL** | FAIL | FAIL | `n/a` (decode longo < 512 tok) | `134.31` | `0.0%` | `16.7%` | `8643 / 13991` |

---

## Testes e Auditoria Adversarial

Execute toda a suíte (128 testes unitários, integração e ataques adversariais):

```bash
python3 -m unittest discover -s tests -v
```

| Arquivo de Teste | Cobertura |
|---|---|
| [`tests/test_tool_calling.py`](tests/test_tool_calling.py) | Encadeamento multi-turno, fanout paralelo, recuperação de erro 503, validação estrita de schema/vazamento/números fabricados |
| [`tests/test_code_and_longctx.py`](tests/test_code_and_longctx.py) | Fixture repo isolada, proteção SHA-256, bloqueio de monkeypatch `unittest`, haystack 64K exato e agulhas multi-profundidade |
| [`tests/test_runner_metrics.py`](tests/test_runner_metrics.py) | `LoopDetector`, `MockHardwareSampler`/`SystemHardwareSampler`, `OpenAICompatibleBackend`, `GoodMockBackend`/`BadMockBackend`, runner e CLI |
| [`tests/test_report_profiles.py`](tests/test_report_profiles.py) | Registro dos 6 perfis, overrides JSON, todos os 6 gates e geração determinística de relatórios MD/JSON |
| [`tests/test_telemetry_timeout_budgets.py`](tests/test_telemetry_timeout_budgets.py) | Tetos 7168/14336 MB, amostragem em thread durante a execução, telemetria ausente (`no_gpu`/zero) invalidando a rodada, `--timeout` configurável e tarefa de decode longo a 64K |
| [`tests/test_adversarial_verifier.py`](tests/test_adversarial_verifier.py) | Auditoria adversarial tentando aprovar mocks trapaceiros (monkeypatch de `TextTestResult`, spoofing de contexto 64K em prompts curtos, loops `v1/v2/v3`, `puli` em observação, independência de `task_hint` no `GoodMockBackend` e reprodutibilidade byte-a-byte) |

---

## Estrutura do Repositório

```text
hermes-bench/
├── .github/workflows/ci.yml        # CI em Python 3.12 (stdlib audit + 128 testes + E2E)
├── docs/
│   ├── ARCHITECTURE.md             # Detalhes internos, contratos e anti-spoofing
│   └── PROFILES_AND_GATES.md       # Configuração de perfis, gates e relatórios
├── fixtures/sample_repo/           # Repositório fixture isolado (TaskRouter + SlidingWindowBudget)
├── hermes_bench/
│   ├── backends/                   # OpenAICompatibleBackend (SSE) + GoodMock/BadMock
│   ├── profiles/                   # defaults.json + registry.py
│   ├── reporting/                  # evaluator.py + comparator.py
│   ├── tasks/                      # tool_calling.py, code_edit.py, long_context.py
│   ├── cli.py                      # Entrypoint CLI (list-profiles, run, compare)
│   ├── hardware.py                 # Interface HardwareSampler + Mock + System
│   ├── loop_detector.py            # Detector de loop/repetição e limite de tokens
│   ├── runner.py                   # Orquestrador ponta a ponta
│   └── schemas.py                  # Dataclasses e protocolos compartilhados
├── reports/e2e/                    # Relatórios E2E de referência (JSON + Markdown)
├── tests/                          # 128 testes unitários, E2E e adversariais
├── PLAN.md                         # Plano arquitetural e contratos congelados
├── pyproject.toml                  # Metadados do pacote (dependencies = [])
└── LICENSE                         # Licença MIT
```

---

## Licença

Distribuído sob a licença [MIT](LICENSE).
