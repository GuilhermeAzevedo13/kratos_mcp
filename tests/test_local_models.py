"""Local ONNX contract without installing ONNX Runtime or downloading models."""

import json
import math
import sys
import types

from kratos_mcp.core.local_models import (
    DEFAULT_FUSION_WEIGHTS, LocalModelRegistry, load_fusion_weights,
    record_distill_sample, _normalize_labels,
)
from kratos_mcp.core.telemetry import log_op, summarize_ops_stats


def test_fusion_weights(tmp_path):
    assert load_fusion_weights(tmp_path) == DEFAULT_FUSION_WEIGHTS
    path = tmp_path / "fusion_weights.json"
    path.write_text(json.dumps({"w_bm25": 0.7, "w_dense": "bad", "unknown": 10, "bm25_b": float("nan")}))
    weights = load_fusion_weights(tmp_path)
    assert weights["w_bm25"] == 0.7
    assert weights["w_dense"] == DEFAULT_FUSION_WEIGHTS["w_dense"]
    assert weights["bm25_b"] == DEFAULT_FUSION_WEIGHTS["bm25_b"]
    assert "unknown" not in weights
    path.write_text("{")
    assert load_fusion_weights(tmp_path) == DEFAULT_FUSION_WEIGHTS


def test_distill_redaction_and_cap(tmp_path):
    assert record_distill_sample("router", "Authorization: Bearer my.secret.token123", {"answer": "OPENAI_API_KEY=sk-1234567890abcdef1234567890"}, state_dir=tmp_path)
    path = tmp_path / "distill_buffer.jsonl"
    first = path.read_text()
    assert "my.secret.token123" not in first
    assert "sk-1234567890" not in first
    path.write_text("{}\n" * 5000)
    assert record_distill_sample("router", "last", "answer", state_dir=tmp_path)
    lines = path.read_text().splitlines()
    assert len(lines) == 5000
    assert json.loads(lines[-1])["input_text"] == "last"


def test_missing_slot(tmp_path):
    registry = LocalModelRegistry(tmp_path)
    assert not registry.is_available("absent")
    assert registry.get_manifest("absent") is None
    assert registry.predict_sequence("absent", "text") is None
    assert registry.encode_texts("absent", ["text"]) is None
    assert registry.predict_tokens("absent", "text") is None
    registry.reset()


def test_fake_onnx_sequence_embeddings_and_bio(tmp_path, monkeypatch):
    class Encoding:
        ids = [1, 2, 3, 4]
        attention_mask = [0, 1, 1, 0]
        offsets = [(0, 0), (0, 4), (5, 8), (0, 0)]

    class Tokenizer:
        @staticmethod
        def from_file(path):
            return Tokenizer()

        def encode(self, text):
            return Encoding()

    class Session:
        def __init__(self, path, sess_options):
            assert sess_options.intra_op_num_threads >= 1

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_ids"), types.SimpleNamespace(name="attention_mask")]

        def run(self, outputs, feed):
            assert feed["attention_mask"] == [[0, 1, 1, 0]]
            return [self.output]

    ort = types.SimpleNamespace(
        SessionOptions=lambda: types.SimpleNamespace(),
        GraphOptimizationLevel=types.SimpleNamespace(ORT_ENABLE_ALL=1),
        InferenceSession=Session,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=Tokenizer))
    directory = tmp_path / "slot"
    directory.mkdir()
    for name in ("tokenizer.json", "model.quant.onnx"):
        (directory / name).write_text("stub")
    (directory / "manifest.json").write_text(json.dumps({"labels": ["O", "B-ORG", "I-ORG"], "heads": {"router": ["no", "yes", "maybe"]}, "confidence_threshold": 0.8}))
    registry = LocalModelRegistry(tmp_path)
    assert registry.is_available("slot")
    assert registry.get_threshold("slot") == 0.8
    session = registry._load("slot")[1]
    session.output = [[0.0, 2.0, 1.0]]
    label, confidence = registry.predict_sequence("slot", "Acme Ltd", head="router")
    assert label == "yes"
    assert math.isclose(confidence, math.exp(2) / (1 + math.exp(2) + math.exp(1)))
    session.output = [[[0, 0], [3, 4], [3, 4], [0, 0]]]
    assert registry.encode_texts("slot", ["Acme Ltd"]) == [[0.6, 0.8]]
    session.output = [[[8, 0, 0], [0, 8, 0], [0, 0, 8], [8, 0, 0]]]
    spans = registry.predict_tokens("slot", "Acme Ltd")
    assert len(spans) == 1
    assert {k: spans[0][k] for k in ("label", "text", "start", "end")} == {"label": "ORG", "text": "Acme Ltd", "start": 0, "end": 8}
    assert spans[0]["score"] > 0.99


def test_dict_manifest_labels_for_sequence_and_tokens(tmp_path):
    assert _normalize_labels({1: "B-ORG", 0: "O"}) == ["O", "B-ORG"]
    assert _normalize_labels(("O", "B-ORG")) == ["O", "B-ORG"]

    encoding = types.SimpleNamespace(ids=[1], attention_mask=[1], offsets=[(0, 4)])
    tokenizer = types.SimpleNamespace(encode=lambda text: encoding)

    class Session:
        output = None

        def get_inputs(self):
            return [types.SimpleNamespace(name="input_ids")]

        def run(self, outputs, feed):
            return [self.output]

    session = Session()
    registry = LocalModelRegistry(tmp_path)
    registry._models["slot"] = ({"labels": {"1": "B-ORG", "0": "O"}}, session, tokenizer)

    session.output = [[0.0, 8.0]]
    label, confidence = registry.predict_sequence("slot", "Acme")
    assert label == "B-ORG"
    assert confidence > 0.99

    session.output = [[[0.0, 8.0]]]
    spans = registry.predict_tokens("slot", "Acme")
    assert len(spans) == 1
    assert {key: spans[0][key] for key in ("label", "text", "start", "end")} == {
        "label": "ORG", "text": "Acme", "start": 0, "end": 4,
    }


def test_onnx_telemetry(tmp_path):
    path = tmp_path / "ops.jsonl"
    log_op(repo="x", tool="router", status="ok", duration_ms=1, provider="local_onnx", confidence=0.777777, log_path=path)
    log_op(repo="x", tool="router", status="ok", duration_ms=1, confidence=0.9, log_path=path)
    assert json.loads(path.read_text().splitlines()[0])["confidence"] == 0.7778
    stats = summarize_ops_stats(log_path=path)
    assert stats["local_onnx_calls"] == 1
    assert stats["low_confidence_drifts"] == 1
