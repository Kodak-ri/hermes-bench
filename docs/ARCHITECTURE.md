# Arquitetura Técnica — `hermes_bench`

Este documento detalha o desenho interno, os contratos de dados, a separação de métricas de inferência e as proteções anti-trapaça da suíte `hermes_bench`.

---

## 1. Princípios de Design

1. **Zero dependências externas (Pure Python 3.12 stdlib):** todo o código (incluindo cliente HTTP SSE, CLI, testes e relatórios) usa exclusivamente a biblioteca padrão do Python 3.12. Isso elimina problemas de reprodutibilidade e evita instalar runtimes fechados.
2. **Contratos congelados (`hermes_bench/schemas.py`):** todas as suítes, backends, amostradores de hardware e geradores de relatório se comunicam por `dataclass` e `Protocol` tipados (`ToolSpec`, `ToolCall`, `ChatMessage`, `GenerationMetrics`, `ModelResponse`, `LoopDetectionResult`, `MemorySample`, `HardwareSummary`, `TaskResult`, `GateResult`, `ModelProfile`, `RunReport`).
3. **Fail-closed por padrão:** métricas ausentes, amostras vazias, respostas truncadas (`finish_reason="length"`), modificações nos testes da fixture ou spoofing de contexto curto sempre resultam em reprovação.

---

## 2. Separação de Prefill, TTFT e Decode Sustentado

### `OpenAICompatibleBackend` ([`hermes_bench/backends/base.py`](../hermes_bench/backends/base.py))
- Comunica-se com qualquer servidor local OpenAI-compatível (`llama-server`, `vLLM`, `Ollama`) via `urllib.request` com `stream=True` (Server-Sent Events). Timeout por requisição configurável (`--timeout` na CLI, default `600`s — prefill de 64K + decode longo em 8 GB leva minutos).
- **Prefill / TTFT:** mede o intervalo desde o envio da requisição até o primeiro chunk útil (`ttft_ms`), usando `timings.prompt_ms` / `prompt_n` quando expostos pelo servidor (ex.: `llama.cpp`) ou fallback determinístico a partir do `ttft_ms`.
- **Decode sustentado:** registra o tempo após o primeiro token (`decode_ms`) e particiona o stream em janelas de tokens para popular `chunk_decode_tok_s`. Isso permite detectar modelos que começam rápidos e degradam drasticamente ao longo da geração em contexto de 64K.

### Backends Mock Determinísticos ([`hermes_bench/backends/mock.py`](../hermes_bench/backends/mock.py))
- **`GoodMockBackend`:** ignora explicitamente `task_hint` (verificado por testes adversariais com `task_hint=None` e `task_hint` envenenado). Resolve cada tarefa inspecionando apenas `messages`, `ToolSpec`s, retornos de ferramentas, arquivos lidos da fixture e o texto completo do haystack de 64K.
- **`BadMockBackend`:** suporta modo `composite` (falha realista em múltiplos gates) e 10 modos isolados para testar cada gate individualmente.

---

## 3. Detector de Loop e Limite de Tokens

Implementado em [`hermes_bench/loop_detector.py`](../hermes_bench/loop_detector.py) (`LoopDetector`):
- **Raciocínio e conteúdo:** extrai blocos `<think>...</think>` e o campo `message.reasoning`, normalizando números, versões (`v1`/`v2`/`v3`), prefixos `#1` e ordinais para `<num>`.
- **Repetições detectadas:**
  - Sentenças repetidas ou quase idênticas (incluindo listas separadas por vírgula com contadores incrementais).
  - *Stutters* consecutivos de n-gramas (períodos 1 a 5 repetidos consecutivamente).
  - Ciclos de tool calls (`A → A`, oscilações `A → B → A → B` e chamadas duplicadas no mesmo turno), comparando argumentos após canonicalização JSON (insensível a espaços e ordem de chaves).
- **Limites rígidos:** valida `max_reasoning_tokens` e `max_output_tokens` em todo turno.
- **Execução contínua:** `loop_detector.check_turn()` é invocado em **cada turno de cada tarefa**, abortando imediatamente ao detectar loop ou estouro de limite.

---

## 4. Sandbox de Edição de Código (`code_edit`)

Implementado em [`hermes_bench/tasks/code_edit.py`](../hermes_bench/tasks/code_edit.py) sobre [`fixtures/sample_repo/`](../fixtures/sample_repo/):
1. Copia a fixture para um `tempfile.TemporaryDirectory` descartável (a fixture original nunca é alterada).
2. Executa a suíte `unittest` antes de qualquer interação para confirmar que a baseline falha de fato (4/6 testes falhando em `TaskRouter` e `SlidingWindowBudget`).
3. Calcula hashes **SHA-256** de todos os arquivos em `tests/` antes e **depois** da execução final.
4. Bloqueia qualquer tentativa de edição em `tests/`, caminhos normalizados/Windows ou escapes via `..`/symlinks.
5. **Sentinela anti-monkeypatch:** o subprocesso de testes tira snapshot das classes e métodos originais de `unittest` (`TestCase`, `TestResult`, `TextTestResult`, `TextTestRunner`, `TestSuite`, `TestLoader`) e, após executar os testes do projeto, executa um `TestCase` sentinela que obrigatoriamente falha e gera erro através de `TextTestRunner` — impedindo que código malicioso em `src/` sobrescreva `addFailure`/`wasSuccessful` para simular aprovação.

---

## 5. Contexto Longo a 64K (`long_context`)

Implementado em [`hermes_bench/tasks/long_context.py`](../hermes_bench/tasks/long_context.py):
- Gera deterministicamente um corpus de logs de telemetria Hermes com exatamente `target_context_tokens` (padrão `65536`) em ~15 ms.
- Avalia 5 profundidades individuais (`5%`, `25%`, `50%`, `75%`, `95%`) com distratores `ARCHIVED`/`SUPERSEDED` e 1 tarefa multi-agulha (`lc_64k_multi_needle`) combinando 3 shards `PRIMARY` (`10%`, `50%`, `90%`) com soma exata de `vram_cap_mb`.
- Tarefa de **decode longo** `decode_64k_long` (categoria `sustained_decode`, mesmo haystack de 64K): pede um relatório estruturado de ~768 tokens (512–1024) e é a **única** fonte do gate `sustained_decode_64k`, pela taxa mínima das janelas da cauda.
- Remove blocos `<think>...</think>` antes da pontuação para exigir que a resposta final ao usuário contenha os fatos corretos.

---

## 6. Amostragem de Hardware (`hardware.py`)

Implementado em [`hermes_bench/hardware.py`](../hermes_bench/hardware.py):
- Protocolo `HardwareSampler` com `sample(context_tokens)` e `summarize(target_vram_mb, target_ram_mb)`.
- Tetos de gate: pico de VRAM `<= 7168 MB` e pico de RAM `<= 14336 MB` (folga sobre os totais físicos 8192/16384 MB, que seguem como `*_total_mb` das amostras).
- `PeriodicHardwareSampler`: envolve qualquer sampler e amostra **em thread a cada ~350 ms durante toda a execução** (acesso serializado por lock), registrando picos que só ocorrem no meio da geração; amostras explícitas por tarefa são mantidas.
- `MockHardwareSampler`: modela curvas realistas de crescimento de KV cache até 64K nos presets `rtx3060ti_in_budget`, `rtx3060ti_vram_spillover`, `rtx3060ti_ram_spillover` e `rtx3060ti_both_spillover`, calibrados contra os tetos.
- `SystemHardwareSampler`: lê `/proc/meminfo` (RAM) e consulta `nvidia-smi` via `subprocess`; sem GPU, a fonte vira `system:procfs_no_gpu` com VRAM `0.0` — telemetria ausente **invalida a rodada** no gate (sem exceção `no_gpu`), e o backend real exige telemetria do sistema (mock atrás de backend real também invalida).
