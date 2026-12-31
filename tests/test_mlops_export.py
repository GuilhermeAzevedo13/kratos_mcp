"""Coverage for the Transformers ONNX export fallback."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest

_MOD_PATH = Path(__file__).resolve().parents[1] / "mlops" / "export_and_benchmark.py"
_SPEC = importlib.util.spec_from_file_location("export_and_benchmark", _MOD_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)
_export = _MOD._export


@pytest.mark.parametrize(
    ("task", "optimum_import_fails", "supports_dynamo"),
    [
        ("sequence-classification", True, True),
        ("token-classification", False, False),
        ("feature-extraction", True, True),
    ],
)
def test_export_falls_back_to_torch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    task: str, optimum_import_fails: bool, supports_dynamo: bool,
) -> None:
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "tokenizer.json").write_text("source tokenizer", encoding="utf-8")
    out_dir = tmp_path / "export"
    out_dir.mkdir()

    config = MagicMock()
    config.to_dict.return_value = {"model_type": "test"}
    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": "ids", "attention_mask": "mask"}
    transformers = ModuleType("transformers")
    transformers.AutoConfig = SimpleNamespace(from_pretrained=MagicMock(return_value=config))
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=MagicMock(return_value=tokenizer))
    model_classes = {}
    for name in ("AutoModelForSequenceClassification", "AutoModel", "AutoModelForTokenClassification"):
        model_class = MagicMock()
        model_classes[name] = model_class
        setattr(transformers, name, model_class)
    model = MagicMock()
    model.eval.return_value = model
    selected = {"sequence-classification": "AutoModelForSequenceClassification",
                "feature-extraction": "AutoModel",
                "token-classification": "AutoModelForTokenClassification"}[task]
    model_classes[selected].from_pretrained.return_value = model
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    optimum = ModuleType("optimum")
    optimum.__path__ = []
    monkeypatch.setitem(sys.modules, "optimum", optimum)
    if optimum_import_fails:
        monkeypatch.setitem(sys.modules, "optimum.onnxruntime", None)
    else:
        onnxruntime = ModuleType("optimum.onnxruntime")
        failing_class = SimpleNamespace(from_pretrained=MagicMock(side_effect=RuntimeError("Optimum failed")))
        for name in ("ORTModelForSequenceClassification", "ORTModelForFeatureExtraction",
                     "ORTModelForTokenClassification"):
            setattr(onnxruntime, name, failing_class)
        monkeypatch.setitem(sys.modules, "optimum.onnxruntime", onnxruntime)

    calls = []

    def write_export(exported_model, inputs, path, **kwargs):
        calls.append((exported_model, inputs, path, kwargs))
        Path(path).write_bytes(b"onnx")

    if supports_dynamo:
        def torch_export(model, inputs, path, *, input_names, output_names, dynamic_axes,
                         opset_version, dynamo=False):
            write_export(model, inputs, path, input_names=input_names, output_names=output_names,
                         dynamic_axes=dynamic_axes, opset_version=opset_version, dynamo=dynamo)
    else:
        def torch_export(model, inputs, path, *, input_names, output_names, dynamic_axes,
                         opset_version):
            write_export(model, inputs, path, input_names=input_names, output_names=output_names,
                         dynamic_axes=dynamic_axes, opset_version=opset_version)

    torch = ModuleType("torch")
    torch.onnx = SimpleNamespace(export=torch_export)
    monkeypatch.setitem(sys.modules, "torch", torch)

    returned_tokenizer, returned_config = _export(checkpoint, out_dir, task)

    assert returned_tokenizer is tokenizer
    assert returned_config == {"model_type": "test"}
    model_classes[selected].from_pretrained.assert_called_once_with(str(checkpoint))
    model.eval.assert_called_once_with()
    model.cpu.assert_called_once_with()
    tokenizer.assert_called_once_with("kratos benchmark", return_tensors="pt")
    assert len(calls) == 1
    exported_model, inputs, path, kwargs = calls[0]
    assert exported_model is model
    assert inputs == ("ids", "mask")
    assert path == str(out_dir / "model.onnx")
    assert Path(path).read_bytes() == b"onnx"
    assert kwargs["input_names"] == ["input_ids", "attention_mask"]
    output_name = "last_hidden_state" if task == "feature-extraction" else "logits"
    assert kwargs["output_names"] == [output_name]
    expected_axes = {"input_ids": {0: "batch_size", 1: "sequence_length"},
                     "attention_mask": {0: "batch_size", 1: "sequence_length"},
                     output_name: {0: "batch_size"}}
    if task != "sequence-classification":
        expected_axes[output_name][1] = "sequence_length"
    assert kwargs["dynamic_axes"] == expected_axes
    assert kwargs["opset_version"] == 14
    assert ("dynamo" in kwargs) == supports_dynamo
    if supports_dynamo:
        assert kwargs["dynamo"] is False
    model.config.save_pretrained.assert_called_once_with(str(out_dir))
    tokenizer.save_pretrained.assert_called_once_with(str(out_dir))
    assert (out_dir / "tokenizer.json").read_text(encoding="utf-8") == "source tokenizer"
