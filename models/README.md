# Contrato de modelos locais

Os modelos locais são opcionais e inferidos via ONNX Runtime em CPU. Os quatro slots primários são:

| Slot | Função |
| --- | --- |
| `router` | Classifica a intenção e ajuda a escolher o fluxo. |
| `retriever` | Gera embeddings para recuperação semântica. |
| `ner_guard` | Detecta entidades e contextos sensíveis para proteção. |
| `log_salience` | Classifica linhas de log por relevância. |

Slots opcionais podem fornecer cabeças adicionais: `issue_priority` (prioridade), `issue_kind` (tipo de issue) e `injection_guard` (sinais de prompt injection).

Cada slot exportado deve incluir:

- `model.quant.onnx`: modelo ONNX com quantização dinâmica INT8.
- `tokenizer.json`: tokenizer correspondente ao modelo exportado.
- `manifest.json`: metadados do slot, tarefa, rótulos e artefato.

`models/fusion_weights.json` configura a fusão da busca. O objeto JSON pode conter `bm25_k1`, `bm25_b` e `title_boost` para BM25; `w_bm25` e `w_dense` para combinar busca lexical e densa; `graph_boost` e `obsidian_boost` para sinais adicionais; `router_confidence_threshold` para o limiar de confiança; e `mrr_at_5` como métrica registrada na calibração. Os valores numéricos são ajustados pelo calibrador; campos ausentes podem usar os padrões do runtime.
