#!/usr/bin/env python3
"""Export, dynamically quantize, and benchmark a Kratos ONNX model."""
from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

SLOTS = ("router", "retriever", "ner_guard", "log_salience", "issue_priority", "issue_kind", "injection_guard")
TASKS = ("sequence-classification", "feature-extraction", "token-classification")


def _size_mb(path: Path) -> float:
    files = [path] if path.is_file() else list(path.glob("*.onnx"))
    return sum(item.stat().st_size for item in files if item.exists()) / (1024 * 1024)


def _percentile(values: Sequence[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]


class OnnxPerformanceBenchmark:
    """Measure quality and CPU inference latency for an ONNX model."""

    def __init__(self, tokenizer: Any, max_length: int = 256, threads: int | None = None):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.threads = threads or max(1, int(os.environ.get("KRATOS_ONNX_THREADS", "2")))

    def session(self, model_path: Path) -> Any:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = self.threads
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        os.environ["OMP_NUM_THREADS"] = str(self.threads)
        return ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])

    def _inputs(self, text: str) -> dict[str, Any]:
        import numpy as np

        encoded = self.tokenizer(text, truncation=True, padding="max_length", max_length=self.max_length, return_tensors="np")
        return {key: np.asarray(value) for key, value in encoded.items()}

    def _run_one(self, session: Any, text: str) -> tuple[Any, float]:
        feeds = self._inputs(text)
        start = time.perf_counter()
        output = session.run(None, feeds)[0]
        return output, (time.perf_counter() - start) * 1000

    def evaluate(self, model_path: Path, rows: Sequence[dict[str, Any]], task: str) -> dict[str, float]:
        import numpy as np

        session = self.session(model_path)
        latencies: list[float] = []
        outputs: list[Any] = []
        for row in rows:
            output, latency = self._run_one(session, str(row.get("text", "")))
            outputs.append(np.asarray(output))
            latencies.append(latency)
        metric = self._metric(rows, outputs, task)
        return {"metric": metric, "latency_mean_ms": statistics.fmean(latencies) if latencies else 0.0,
                "latency_p95_ms": _percentile(latencies, 0.95), "size_mb": _size_mb(model_path)}

    @staticmethod
    def _metric(rows: Sequence[dict[str, Any]], outputs: Sequence[Any], task: str) -> float:
        import numpy as np

        if not rows:
            return 0.0
        if task == "feature-extraction":
            vectors = [np.asarray(item).reshape(-1) for item in outputs]
            similarities: list[float] = []
            separations: list[float] = []
            for i in range(len(vectors)):
                for j in range(i + 1, len(vectors)):
                    denom = float(np.linalg.norm(vectors[i]) * np.linalg.norm(vectors[j]))
                    cosine = float(np.dot(vectors[i], vectors[j]) / denom) if denom else 0.0
                    (similarities if rows[i].get("label") == rows[j].get("label") else separations).append(cosine)
            return (statistics.fmean(similarities) if similarities else 0.0) - (statistics.fmean(separations) if separations else 0.0)

        gold: list[int] = []
        predicted: list[int] = []
        for row, output in zip(rows, outputs):
            if "label" not in row:
                continue
            logits = np.asarray(output)
            if task == "token-classification" and logits.ndim >= 3:
                prediction = int(np.argmax(logits[0, 0]))
            else:
                prediction = int(np.argmax(logits.reshape(-1, logits.shape[-1])[0]))
            try:
                target = int(row["label"])
            except (TypeError, ValueError):
                continue
            gold.append(target)
            predicted.append(prediction)
        if not gold:
            return 0.0
        accuracy = sum(a == b for a, b in zip(gold, predicted)) / len(gold)
        labels = set(gold) | set(predicted)
        f1s = []
        for label in labels:
            tp = sum(a == label and b == label for a, b in zip(gold, predicted))
            fp = sum(a != label and b == label for a, b in zip(gold, predicted))
            fn = sum(a == label and b != label for a, b in zip(gold, predicted))
            f1s.append(2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0)
        return accuracy if len(labels) <= 2 else statistics.fmean(f1s)


def _read_eval(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                item = json.loads(line)
                if isinstance(item, dict):
                    rows.append(item)
    return rows


def _export(checkpoint: Path, out_dir: Path, task: str) -> tuple[Any, dict[str, Any]]:
    from transformers import AutoConfig, AutoTokenizer

    config = AutoConfig.from_pretrained(str(checkpoint))
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint))
    try:
        from optimum.onnxruntime import (ORTModelForFeatureExtraction, ORTModelForSequenceClassification,
                                        ORTModelForTokenClassification)

        model_class = {"sequence-classification": ORTModelForSequenceClassification,
                       "feature-extraction": ORTModelForFeatureExtraction,
                       "token-classification": ORTModelForTokenClassification}[task]
        model = model_class.from_pretrained(str(checkpoint), export=True, provider="CPUExecutionProvider")
        model.save_pretrained(str(out_dir))
        generated = out_dir / "model.onnx"
        if not generated.exists():
            candidates = sorted(out_dir.glob("*.onnx"))
            if not candidates:
                raise RuntimeError("Optimum export did not produce an ONNX model")
            generated = candidates[0]
            if generated.name != "model.onnx":
                shutil.copy2(generated, out_dir / "model.onnx")
        tokenizer.save_pretrained(str(out_dir))
    except Exception:
        import torch
        from transformers import AutoModel, AutoModelForSequenceClassification, AutoModelForTokenClassification

        auto_cls = {"sequence-classification": AutoModelForSequenceClassification,
                    "feature-extraction": AutoModel,
                    "token-classification": AutoModelForTokenClassification}[task]
        model = auto_cls.from_pretrained(str(checkpoint)).eval()
        model.cpu()
        encoded = tokenizer("kratos benchmark", return_tensors="pt")
        input_names = list(encoded.keys())
        output_names = ["last_hidden_state" if task == "feature-extraction" else "logits"]
        dynamic_axes = {name: {0: "batch_size", 1: "sequence_length"} for name in input_names}
        dynamic_axes[output_names[0]] = {0: "batch_size"}
        if task in ("token-classification", "feature-extraction"):
            dynamic_axes[output_names[0]][1] = "sequence_length"
        export_kwargs = {"input_names": input_names, "output_names": output_names,
                         "dynamic_axes": dynamic_axes, "opset_version": 14}
        if "dynamo" in inspect.signature(torch.onnx.export).parameters:
            export_kwargs["dynamo"] = False
        torch.onnx.export(model, tuple(encoded[name] for name in input_names),
                          str(out_dir / "model.onnx"), **export_kwargs)
        model.config.save_pretrained(str(out_dir))
        tokenizer.save_pretrained(str(out_dir))
    source_tokenizer = checkpoint / "tokenizer.json"
    if source_tokenizer.is_file():
        shutil.copy2(source_tokenizer, out_dir / "tokenizer.json")
    return tokenizer, config.to_dict()


def _quantize(source: Path, target: Path) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(source), str(target), weight_type=QuantType.QInt8)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path, help="Hugging Face model directory")
    parser.add_argument("--slot", required=True, choices=SLOTS)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--eval-dataset", type=Path)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--confidence-threshold", type=float, default=0.78)
    parser.add_argument("--min-metric", type=float, default=0.0)
    parser.add_argument("--max-p95-ms", type=float, default=35.0)
    parser.add_argument("--push-to-hub", metavar="USER/REPO")
    parser.add_argument("--version", default="v1")
    parser.add_argument("--ignore-gates", action="store_true")
    args = parser.parse_args(argv)
    out_dir = args.out_dir or Path("models") / args.slot
    out_dir.mkdir(parents=True, exist_ok=True)
    os.environ["OMP_NUM_THREADS"] = os.environ.get("OMP_NUM_THREADS", "2")
    tokenizer, config = _export(args.checkpoint, out_dir, args.task)
    fp32_path = out_dir / "model.onnx"
    quant_path = out_dir / "model.quant.onnx"
    _quantize(fp32_path, quant_path)
    benchmark = OnnxPerformanceBenchmark(tokenizer, args.max_length)
    rows = _read_eval(args.eval_dataset)
    before = benchmark.evaluate(fp32_path, rows, args.task)
    after = benchmark.evaluate(quant_path, rows, args.task)
    labels = config.get("id2label", {})
    manifest = {"slot": args.slot, "base_model": str(args.checkpoint), "task": args.task,
                "labels": [v for _, v in sorted(labels.items(), key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]))] if isinstance(labels, dict) else [],
                "max_length": args.max_length, "confidence_threshold": args.confidence_threshold,
                "metrics": {"accuracy_or_f1": after["metric"], "latency_mean_ms": after["latency_mean_ms"],
                            "latency_p95_ms": after["latency_p95_ms"], "size_mb": after["size_mb"],
                            "fp32_size_mb": before["size_mb"]}, "version": args.version}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"before_quantization": before, "after_quantization": after, "manifest": manifest}, indent=2))
    if args.push_to_hub:
        from huggingface_hub import HfApi

        HfApi().upload_folder(repo_id=args.push_to_hub, folder_path=str(out_dir), repo_type="model")
    passed = after["metric"] >= args.min_metric and after["latency_p95_ms"] <= args.max_p95_ms
    return 0 if passed or args.ignore_gates else 1


if __name__ == "__main__":
    sys.exit(main())
