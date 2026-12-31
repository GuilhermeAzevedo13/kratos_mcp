# Treinamento local de modelos ONNX

## Ambientes separados

O runtime `kratos-mcp` continua leve: não instala nem carrega Ollama ou PyTorch. Para instalar as dependências opcionais de inferência local, use `uv sync --extra local-ml` na raiz; isso não instala PyTorch. O treinamento fica isolado no ambiente `mlops`, usando CPU no Intel i5-1335U:

```sh
uv --directory mlops venv
uv pip install --python mlops/.venv/bin/python torch --index-url https://download.pytorch.org/whl/cpu
uv --directory mlops sync
```

## 1. Minerar datasets locais com segurança

A mineração usa DLP (`redact_text`) para remover ou mascarar dados sensíveis antes de gravar exemplos. Confira primeiro as contagens e depois gere os datasets:

```sh
uv run python mlops/mine_datasets.py --stats-only
uv run python mlops/mine_datasets.py
```

## 2. Calibrar pesos de fusão

Optuna com amostragem TPE faz 150 tentativas de otimização Bayesiana para parâmetros de busca e pesos de fusão; no i5-1335U, esta etapa deve levar menos de 15 segundos em CPU:

```sh
mlops/.venv/bin/python mlops/calibrate_weights.py --trials 150
```

O estudo grava `models/fusion_weights.json`. TPE escolhe hiperparâmetros como `bm25_k1`, `bm25_b`, `title_boost` e os pesos lexicais/densos. Ele não atualiza os milhões de pesos internos do Transformer: esses parâmetros são ajustados pelo AdamW durante o fine-tuning.

## 3. Ajustar os quatro slots Hugging Face

Os scripts selecionam hiperparâmetros com Optuna TPE e `MedianPruner`; os pesos do modelo são treinados com AdamW. Os caminhos padrão usam os datasets gerados no passo 1:

```sh
mlops/.venv/bin/python mlops/train_router.py
mlops/.venv/bin/python mlops/train_retriever.py
mlops/.venv/bin/python mlops/train_ner_guard.py
mlops/.venv/bin/python mlops/train_log_salience.py
```

Retrieval e NER podem demorar mais em CPU; Google Colab com GPU T4 é uma opção para acelerar essas duas execuções.

## 4. Exportar, quantizar e medir

Exporte o checkpoint para ONNX, aplique quantização dinâmica INT8 e rode a avaliação de qualidade, latência e tamanho com `OnnxPerformanceBenchmark`:

```sh
mlops/.venv/bin/python mlops/export_and_benchmark.py \
  --checkpoint mlops/checkpoints/<slot> \
  --slot <slot> \
  --task <sequence-classification|feature-extraction|token-classification>
```

Use a tarefa compatível com o slot e o checkpoint. Veja os arquivos e metadados esperados em [`../models/README.md`](../models/README.md).

## 5. Monitorar drift

Use `ops_diagnose` para acompanhar as métricas `local_onnx_calls` e `low_confidence_drifts`. Revise também `state/distill_buffer.jsonl`: exemplos de baixa confiança ficam registrados ali para inspeção e eventual inclusão em futuros ciclos de treinamento.
