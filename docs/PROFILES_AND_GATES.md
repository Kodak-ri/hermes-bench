# Guia de Perfis, Critérios de Corte e Relatórios

Este guia explica como personalizar perfis de modelos, entender cada gate de aprovação e comparar múltiplas rodadas de benchmark de forma reproduzível.

---

## 1. Perfis Padrão e Customização

Os perfis padrão ficam em [`hermes_bench/profiles/defaults.json`](../hermes_bench/profiles/defaults.json):

- `qwen3.6-baseline` (`baseline`) — referência principal usada como base dos deltas em `compare`.
- `pack-of-pups` (`candidate`, quantização `ternary` — não Q4_K_M) — candidato a modelo local para o agente Hermes.
- `neutrino-2` (`candidate`) — candidato a modelo local para o agente Hermes.
- `atomicchat-iq3` (`candidate`) — candidato em quantização `IQ3_M` para maximizar margem na RTX 3060 Ti 8 GB.
- `glimmer-1.5-iq3` (`candidate`, quantização `IQ3`) — Glimmer 1.5 em IQ3.
- `puli` (`observation`, quantização `ternary` — não Q4_K_M) — marcado explicitamente como **em observação** nos relatórios, mantendo **exatamente os mesmos critérios de corte** (nunca aprovado por exceção).

### Sobrescrevendo ou Adicionando Perfis via `--config`

Crie um arquivo JSON (por exemplo `meus_perfis.json`) e passe `--config meus_perfis.json` em `list-profiles` ou `run`:

```json
{
  "profiles": [
    {
      "id": "puli",
      "quantization": "IQ4_XS",
      "notes": "Puli IQ4_XS em observação — teste de folga de VRAM a 64K."
    },
    {
      "id": "qwen3.6-iq3xs",
      "display_name": "Qwen3.6 IQ3_XS",
      "status": "candidate",
      "quantization": "IQ3_XS",
      "notes": "Variante mais leve para 64K na RTX 3060 Ti 8 GB",
      "target_context_tokens": 65536,
      "target_vram_mb": 7168.0,
      "target_ram_mb": 14336.0,
      "min_sustained_decode_tok_s_at_64k": 15.0,
      "min_code_edit_pass_rate": 1.0,
      "min_long_context_recall": 0.90,
      "max_reasoning_tokens": 2048,
      "max_output_tokens": 4096
    }
  ]
}
```

---

## 2. Detalhamento dos 6 Gates de Corte (`evaluator.py`)

| Gate | Regra de Aprovação | Proteções Anti-Spoofing |
|---|---|---|
| `clean_tool_calls` | `tool_calling_total >= 1`, 100% das tarefas `tool_calling` aprovadas, `dirty_tasks == 0` e `tool_call_errors == 0` | Inspeciona `clean_tool_calls` e `tool_call_errors` em **todas** as categorias (incluindo `code_edit`), não apenas `tool_calling`. |
| `no_reasoning_loop` | `loop_incidents == 0` em todas as tarefas e `loop_stress` aprovado | Falha tanto em `loop_detected == True` quanto em `limit_exceeded == True`. |
| `sustained_decode_64k` | Taxa sustentada **estritamente `>`** `min_sustained_decode_tok_s_at_64k` (`> 15.0 tok/s`) | 1) Avalia **exclusivamente** a tarefa de decode longo `decode_64k_long` (categoria `sustained_decode`, geração de 512–1024 tokens); respostas curtas de agulha e turnos curtos nunca qualificam, e sem essa tarefa o gate reprova.<br>2) Calcula contexto efetivo como `min(context_tokens, prompt_tokens, prefill_tokens, int(estimated_prompt_tokens * 1.15))` e exige `>= 95%` de 64K (`>= 62259`).<br>3) Exige `>= 512` tokens decodificados.<br>4) Taxa = **mínimo das janelas da cauda** (segunda metade) de `chunk_decode_tok_s`, limitado pela média das janelas e por `decode_tokens / (decode_ms / 1000)`. |
| `code_edit_tests` | `code_edit_pass_rate >= 1.0` com ≥ 1 tarefa executada | Exige `test_integrity_ok != False`, ausência de `test_integrity_errors` e baseline com falha verificada. |
| `long_context_recall` | Média de score `>= 0.90` em tarefas `long_context` | Reprova qualquer blackout total (`score == 0.0`) em profundidades `>= 0.50` ou na tarefa multi-agulha, mesmo que a média passe de 90%. |
| `hardware_budget` | `len(samples) == samples_count > 0`, pico VRAM `<= 7168 MB` e pico RAM `<= 14336 MB` (tetos; físico 8192/16384 MB) | Amostras coletadas em thread a cada ~350 ms **durante** a execução. Recalcula picos sobre `samples`, ignora flags forjadas e trata telemetria ausente como **rodada inválida**: fonte `no_gpu`, qualquer amostra com VRAM/RAM `== 0.0 MB`, ou telemetria mock atrás do backend real reprovam o gate (mock com telemetria mock segue válido). |

---

## 3. Estrutura dos Relatórios JSON e Markdown

### Relatório Individual (`run_<run_id>.json` e `run_<run_id>.md`)
Contém:
- Metadados de reprodutibilidade: `schema_version`, `run_id`, `timestamp_utc`, `git_branch`, `git_commit`, `seed`, `backend_name` e `profile`.
- `overall_passed` (`true`/`false`) e lista detalhada `gates` (`name`, `passed`, `observed`, `threshold`, `message`).
- `summary_metrics`: `prefill_tok_s_64k`, `sustained_decode_tok_s_64k`, `avg_prefill_tok_s`, `avg_decode_tok_s`, `ttft_ms_64k`, `tool_calling_pass_rate`, `code_edit_pass_rate`, `long_context_recall`, `loop_incidents`, `peak_vram_mb`, `peak_ram_mb`.
- `hardware_summary` completo com todas as amostras coletadas.
- `tasks` com métricas por turno e detalhes de cada tarefa.

### Relatório Comparativo (`comparison.json` e `comparison.md`)
Gerado por `python3 -m hermes_bench compare <run1.json> <run2.json> ... --output-dir <dir>`:
- Seleciona automaticamente a rodada com `profile.status == "baseline"` como referência (ou a primeira rodada na ausência de perfil baseline).
- Produz 5 seções determinísticas:
  1. **Side-by-Side Summary** (veredito, gates principais, decode/prefill @64K, code edit, recall, VRAM/RAM).
  2. **Delta vs Baseline** (diferenças assinadas de throughput, TTFT, taxas em `pp`, incidentes de loop e memória).
  3. **Gate-by-Gate Breakdown + Failure Reasons** (matriz completa e justificativa exata de cada reprovação).
  4. **Per-Task Comparison Matrix** (com marcadores `[LOOP]` e `[TOOL_ERR]`).
  5. **Reproducibility** (seed, contexto alvo, branch, commit git, backend e amostrador de hardware).
