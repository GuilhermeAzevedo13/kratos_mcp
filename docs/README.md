# KaizenML e modelos locais

## 1. Visão geral e filosofia: zero Ollama, zero PyTorch no runtime MCP

O runtime MCP usa encoders Hugging Face exportados para ONNX e quantizados em `QInt8`. Artefatos típicos ocupam cerca de 35–90 MB e respondem em ~5–20 ms em um `Intel Core i5-1335U` com AVX2/VNNI, 15 GiB de RAM e sem GPU NVIDIA. Para cerca de 80% das tarefas internas, esses modelos especializados são mais rápidos e econômicos que LLMs pesados; quando um modelo não está disponível ou não atinge confiança suficiente, o sistema recorre a regras e heurísticas determinísticas.

O objetivo é manter Ollama e PyTorch fora do runtime MCP. PyTorch pode ser usado no ambiente offline de treinamento; a inferência operacional fica em ONNX Runtime.

A abordagem combina ideias de *NLP with Transformers*: Cap. 2 (Transformers), Cap. 4 (treinamento), Cap. 7 (otimização), Cap. 8 (`PerformanceBenchmark`, distillation, Optuna e ONNX `QInt8`) e Cap. 9 (Few-Shot/SetFit e Issues Tagger). De *Practical MLOps*, aproveita Cap. 1 (fundamentos), Cap. 4 (ciclo de dados), Cap. 5 (KaizenML), Cap. 6 (observabilidade e drift) e Cap. 10 (interoperabilidade ONNX).

| Slot / head | Papel |
| --- | --- |
| `router` | Classifica a intenção e encaminha a solicitação. |
| `retriever` | Gera embeddings para recuperação semântica, combinada com busca lexical e grafo. |
| `ner_guard` | Identifica entidades sensíveis e apoia as proteções de saída. |
| `log_salience` | Classifica a relevância de eventos e logs para observabilidade e mineração. |
| `issue_priority` (head opcional) | Estima prioridade de issues. |
| `issue_kind` (head opcional) | Classifica o tipo de issue. |
| `injection_guard` (head opcional) | Detecta sinais de prompt injection. |

## 2. AdamW vs. busca Bayesiana

São dois loops complementares. O **loop interno** usa `AdamW` e backpropagation para atualizar milhões de pesos do modelo. O **loop externo** usa Optuna com TPE e `MedianPruner` para escolher configurações de treino e calibração sem explorar combinações uniformemente.

O loop externo pode otimizar `learning_rate`, `warmup_ratio`, `batch_size`, `alpha` e `temperature`. Também pode calibrar diretamente `models/fusion_weights.json`, incluindo `bm25_k1`, `bm25_b`, `title_boost`, `w_bm25`, `w_dense`, `graph_boost` e `obsidian_boost`. O pruner interrompe trials que ficam atrás do desempenho mediano, poupando tempo de CPU.

## 3. Configuração de ambientes e `.env`

Há dois ambientes de trabalho:

1. **Raiz do repositório:** `uv sync --extra local-ml` instala dependências locais de ML junto ao ambiente principal.
2. **Isolado em `mlops`:** crie o ambiente e instale a wheel CPU do PyTorch antes de sincronizar:

   ```bash
   uv --directory mlops venv
   uv --directory mlops pip install torch --index-url https://download.pytorch.org/whl/cpu
   uv --directory mlops sync
   ```

A wheel CPU evita instalar componentes CUDA desnecessários. Configure as variáveis abaixo no `.env` apropriado ou no ambiente do processo:

| Variável | Valor / uso |
| --- | --- |
| `KRATOS_LOCAL_ML` | `1` para habilitar modelos locais. |
| `KRATOS_MODELS_DIR` | Caminho para os artefatos de modelo locais. |
| `KRATOS_LOCAL_CONFIDENCE_THRESHOLD` | `0.78`; abaixo desse limiar, aciona o fallback. |
| `KRATOS_DISTILL_CAPTURE` | `1` para capturar exemplos candidatos à destilação. |
| `KRATOS_ONNX_THREADS` | `4`, recomendado para `i5-1335U`. |
| `HF_TOKEN` | Opcional; necessário apenas para `--push-to-hub`. |

## 4. Roteiro pós-download: ordem de ROI na CPU

Execute na ordem abaixo. Os comandos assumem a raiz do repositório; para treinamento, use o Python do ambiente `mlops` quando indicado.

### Passo 1 — Minerar dados reais

```bash
uv run python mlops/mine_datasets.py --stats-only
uv run python mlops/mine_datasets.py
```

A mineração com DLP deve apresentar, entre outros, estes volumes: `retriever_pairs: 2471`, `issues: 977`, `log_salience: 893`, `router: 692` (ou 687 mensagens Codex) e `ner_guard: 339`.

### Passo 2 — Calibrar pesos de fusão

```bash
mlops/.venv/bin/python mlops/calibrate_weights.py --trials 150
```

A calibração leva menos de 15 segundos de CPU. `graph_boost: 3.0` e `obsidian_boost: 3.0` são preservados por padrão.

### Passo 3 — Primeiro fine-tuning rápido na CPU

```bash
mlops/.venv/bin/python mlops/train_log_salience.py --optuna-trials 6 --epochs 3
mlops/.venv/bin/python mlops/train_router.py \
  --dataset mlops/datasets/issues.jsonl \
  --label-field kind \
  --output-dir mlops/checkpoints/issue_kind \
  --optuna-trials 6 --epochs 3
```

Para melhorar `router.jsonl`, acumule exemplos `"FREE_AI"` em `state/distill_buffer.jsonl` e inclua-os na próxima mineração/curadoria.

### Passo 4 — Treinar recuperação e proteção NER

```bash
mlops/.venv/bin/python mlops/train_retriever.py --optuna-trials 3 --epochs 2
mlops/.venv/bin/python mlops/train_ner_guard.py
```

O treinamento de `ner_guard` também pode ser feito em uma GPU T4 gratuita no Google Colab, se disponível.

### Passo 5 — Exportar e medir ONNX

```bash
mlops/.venv/bin/python mlops/export_and_benchmark.py \
  --checkpoint <checkpoint> --slot <slot> --task <task> \
  --min-metric <valor> --max-p95-ms 35.0
```

O exportador gera ONNX, aplica quantização dinâmica `QInt8` e executa `OnnxPerformanceBenchmark`. Use `--min-metric` como gate de qualidade e `--max-p95-ms 35.0` como limite de latência p95 antes de promover o artefato.

### Passo 6 — Reiniciar e observar

Reinicie o servidor MCP `kratos_hub` para carregar os artefatos promovidos e acompanhe o estado operacional com `ops_diagnose`.

## 5. Tempo real congelado e ciclo KaizenML offline

```mermaid
flowchart LR
    A[Runtime MCP read-only] --> B{Confidence Gate >= 0.78}
    B -->|telemetria e exemplos| C[logs/ops.jsonl + state/distill_buffer.jsonl]
    C --> D[Ciclo offline: Re-mine]
    D --> E[Optuna recalibra pesos e hiperparâmetros]
    E --> F[Quality Gate]
    F -->|aprovado| G[Promove novo artefato]
    G --> A
    B -->|confiança baixa| H[Fallback determinístico]
```

O runtime mantém os pesos congelados e é read-only: registra observações e exemplos, mas não aprende durante cada requisição. Atualizar pesos por chamada acrescentaria latência ao caminho crítico (~10 ms) e poderia causar *catastrophic forgetting*, degradando capacidades aprendidas anteriormente. O ciclo offline reavalia os dados, executa otimização e só promove modelos que passam pelo Quality Gate.

## 6. Automação com cron job ou systemd user timer

Para uma rotina semanal leve, edite `crontab -e` e ajuste o caminho absoluto do repositório. O job abaixo roda domingo às 03:00, estima ~15 segundos de CPU e não usa GPU. Ele remine os dados, recalibra os pesos e registra a contagem de sinais `low_confidence_drifts` em `logs/ops.jsonl` junto ao log da execução:

```cron
0 3 * * 0 cd /caminho/absoluto/para/mcp && { mlops/.venv/bin/python mlops/mine_datasets.py && mlops/.venv/bin/python mlops/calibrate_weights.py --trials 150 && printf 'low_confidence_drifts=' && (rg -c 'low_confidence_drifts' logs/ops.jsonl || true); } >> logs/kaizen_cron.log 2>&1
```

Alternativamente, crie os arquivos a seguir em `~/.config/systemd/user/` e substitua o caminho de exemplo pelo caminho absoluto do repositório.

`kaizen.service`:

```ini
[Unit]
Description=KaizenML weekly data mining and weight calibration

[Service]
Type=oneshot
WorkingDirectory=/caminho/absoluto/para/mcp
ExecStart=/bin/sh -lc 'mlops/.venv/bin/python mlops/mine_datasets.py && mlops/.venv/bin/python mlops/calibrate_weights.py --trials 150 && printf "low_confidence_drifts=" && (rg -c "low_confidence_drifts" logs/ops.jsonl || true)'
StandardOutput=append:/caminho/absoluto/para/mcp/logs/kaizen_cron.log
StandardError=append:/caminho/absoluto/para/mcp/logs/kaizen_cron.log
```

`kaizen.timer`:

```ini
[Unit]
Description=Run KaizenML every Sunday at 03:00

[Timer]
OnCalendar=Sun *-*-* 03:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

Ative o timer com `systemctl --user daemon-reload && systemctl --user enable --now kaizen.timer`. O retreino pesado e a exportação dos modelos `.onnx` ficam manuais ou acionados por drift: consomem mais recursos e devem passar por avaliação e Quality Gate antes da promoção.

## 7. Links relacionados

- [README principal](../README.md)
- [Guia de MLOps](../mlops/README.md)
- [Guia de modelos](../models/README.md)
