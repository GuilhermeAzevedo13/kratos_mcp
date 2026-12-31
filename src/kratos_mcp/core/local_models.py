"""Optional, lazy ONNX models and their local manifest contract."""

from __future__ import annotations

import json
import math
from pathlib import Path

from kratos_mcp.config import (
    DISTILL_CAPTURE, LOCAL_CONFIDENCE_THRESHOLD, LOCAL_ML_ENABLED,
    MODELS_DIR, ONNX_THREADS, STATE_DIR,
)
from kratos_mcp.core.privacy import redact_text

DEFAULT_FUSION_WEIGHTS = {
    "w_bm25": 0.55, "w_dense": 0.45, "graph_boost": 3.0,
    "obsidian_boost": 3.0, "bm25_k1": 1.5, "bm25_b": 0.75,
    "title_boost": 2.0, "router_confidence_threshold": LOCAL_CONFIDENCE_THRESHOLD,
}


def _normalize_labels(labels: object) -> list[str] | None:
    if isinstance(labels, dict):
        if not all(isinstance(value, str) for value in labels.values()):
            return None
        key = (lambda item: int(item[0])) if all(str(k).isdigit() for k in labels) else (lambda item: str(item[0]))
        return [value for _, value in sorted(labels.items(), key=key)]
    if isinstance(labels, (list, tuple)) and all(isinstance(value, str) for value in labels):
        return list(labels)
    return None


def load_fusion_weights(models_dir: Path | None = None) -> dict[str, float]:
    """Read known finite numeric overrides; ignore missing or malformed files."""
    weights = DEFAULT_FUSION_WEIGHTS.copy()
    try:
        data = json.loads(((models_dir or MODELS_DIR) / "fusion_weights.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return weights
    if isinstance(data, dict):
        for key, value in data.items():
            if key in weights and isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
                weights[key] = float(value)
    return weights


class LocalModelRegistry:
    """Cache validated manifests, tokenizers and sessions by model slot."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir = models_dir or MODELS_DIR
        self._models: dict[str, tuple[dict, object, object] | None] = {}

    def reset(self) -> None:
        self._models.clear()

    def _load(self, slot: str) -> tuple[dict, object, object] | None:
        if not LOCAL_ML_ENABLED or not slot or Path(slot).name != slot or slot in {".", ".."}:
            return None
        if slot in self._models:
            return self._models[slot]
        directory = self.models_dir / slot
        manifest_path = directory / "manifest.json"
        tokenizer_path = directory / "tokenizer.json"
        model_path = directory / "model.quant.onnx"
        if not model_path.is_file():
            model_path = directory / "model.onnx"
        if not all(path.is_file() for path in (manifest_path, tokenizer_path, model_path)):
            self._models[slot] = None
            return None
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            from tokenizers import Tokenizer  # type: ignore[import-not-found]

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if not isinstance(manifest, dict):
                raise ValueError("Invalid manifest")
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            options.intra_op_num_threads = ONNX_THREADS
            session = ort.InferenceSession(str(model_path), sess_options=options)
            tokenizer = Tokenizer.from_file(str(tokenizer_path))
            self._models[slot] = (manifest, session, tokenizer)
        except (ImportError, OSError, ValueError):
            self._models[slot] = None
        return self._models[slot]

    def is_available(self, slot: str) -> bool:
        return self._load(slot) is not None

    def get_manifest(self, slot: str) -> dict | None:
        model = self._load(slot)
        return model[0] if model else None

    def get_threshold(self, slot: str) -> float:
        manifest = self.get_manifest(slot) or {}
        value = manifest.get("confidence_threshold", LOCAL_CONFIDENCE_THRESHOLD)
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else LOCAL_CONFIDENCE_THRESHOLD

    @staticmethod
    def _feed(session: object, encoding: object) -> dict:
        arrays = {
            "input_ids": [encoding.ids],
            "attention_mask": [encoding.attention_mask],
            "token_type_ids": [getattr(encoding, "type_ids", [0] * len(encoding.ids))],
        }
        return {item.name: arrays[item.name] for item in session.get_inputs() if item.name in arrays}

    @staticmethod
    def _as_list(value: object) -> list:
        return value.tolist() if hasattr(value, "tolist") else value

    def predict_sequence(self, slot: str, text: str, head: str | None = None) -> tuple[str, float] | None:
        model = self._load(slot)
        if not model:
            return None
        manifest, session, tokenizer = model
        labels = manifest.get("labels")
        if head is not None:
            heads = manifest.get("heads", manifest.get("head", {}))
            labels = heads.get(head) if isinstance(heads, dict) else None
            if isinstance(labels, dict):
                labels = labels.get("labels")
        labels = _normalize_labels(labels)
        if not labels:
            return None
        encoding = tokenizer.encode(text)
        output = self._as_list(session.run(None, self._feed(session, encoding))[0])
        logits = output[0] if isinstance(output[0], (list, tuple)) else output
        if len(logits) != len(labels):
            return None
        peak = max(logits)
        exp = [math.exp(float(value) - peak) for value in logits]
        index = max(range(len(exp)), key=exp.__getitem__)
        return str(labels[index]), exp[index] / sum(exp)

    def encode_texts(self, slot: str, texts: list[str]) -> list[list[float]] | None:
        model = self._load(slot)
        if not model:
            return None
        _, session, tokenizer = model
        vectors = []
        for text in texts:
            encoding = tokenizer.encode(text)
            output = self._as_list(session.run(None, self._feed(session, encoding))[0])
            tokens = output[0]
            if not tokens or not isinstance(tokens[0], (list, tuple)):
                return None
            active = [vector for vector, mask in zip(tokens, encoding.attention_mask) if mask]
            if not active:
                return None
            mean = [sum(float(vector[i]) for vector in active) / len(active) for i in range(len(active[0]))]
            norm = math.sqrt(sum(value * value for value in mean))
            vectors.append([value / norm for value in mean] if norm else [0.0] * len(mean))
        return vectors

    def predict_tokens(self, slot: str, text: str) -> list[dict[str, str | int | float]] | None:
        model = self._load(slot)
        if not model:
            return None
        manifest, session, tokenizer = model
        labels = _normalize_labels(manifest.get("labels"))
        if labels is None:
            return None
        encoding = tokenizer.encode(text)
        output = self._as_list(session.run(None, self._feed(session, encoding))[0])
        logits = output[0]
        spans: list[dict[str, str | int | float]] = []
        for scores, (start, end) in zip(logits, encoding.offsets):
            if start == end or not scores or len(scores) != len(labels):
                continue
            peak = max(scores)
            exp = [math.exp(float(value) - peak) for value in scores]
            index = max(range(len(exp)), key=exp.__getitem__)
            label = str(labels[index])
            if label == "O":
                continue
            prefix, _, entity = label.partition("-")
            entity = entity or prefix
            score = exp[index] / sum(exp)
            if prefix == "I" and spans and spans[-1]["label"] == entity and start <= spans[-1]["end"] + 1:
                spans[-1]["end"] = end
                spans[-1]["text"] = text[spans[-1]["start"]:end]
                spans[-1]["score"] = min(float(spans[-1]["score"]), score)
            else:
                spans.append({"label": entity, "text": text[start:end], "start": start, "end": end, "score": score})
        return spans


_registry: LocalModelRegistry | None = None


def get_local_registry() -> LocalModelRegistry:
    global _registry
    if _registry is None:
        _registry = LocalModelRegistry()
    return _registry


def record_distill_sample(
    slot: str, input_text: str, teacher_output: str | dict,
    local_confidence: float | None = None, state_dir: Path | None = None,
) -> bool:
    """Append a redacted JSONL sample, retaining at most 5000 recent lines."""
    if not DISTILL_CAPTURE:
        return False
    path = (state_dir or STATE_DIR) / "distill_buffer.jsonl"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        clean_input, _ = redact_text(input_text)
        clean_output, _ = redact_text(json.dumps(teacher_output, ensure_ascii=False) if isinstance(teacher_output, dict) else teacher_output)
        output = json.loads(clean_output) if isinstance(teacher_output, dict) else clean_output
        event = {"slot": slot, "input_text": clean_input, "teacher_output": output, "local_confidence": local_confidence}
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
        lines = path.read_text(encoding="utf-8").splitlines()
        if len(lines) > 5000:
            path.write_text("\n".join(lines[-5000:]) + "\n", encoding="utf-8")
        return True
    except (OSError, ValueError):
        return False
