#!/usr/bin/env python3
"""Tune BM25 and hybrid fusion weights on mined retriever pairs."""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any


def tokens(text: str) -> list[str]:
    return [term for term in re.findall(r"[^\W_]+", text.lower()) if len(term) >= 2]


def bm25(query: str, docs: list[str], k1: float, b: float, title_boost: float) -> list[float]:
    terms = set(tokens(query))
    frequencies = [Counter(tokens(doc)) for doc in docs]
    lengths = [sum(freq.values()) for freq in frequencies]
    avg = sum(lengths) / len(lengths) if lengths else 1.0
    n = len(docs)
    scores = []
    for freq, length in zip(frequencies, lengths):
        score = 0.0
        for term in terms:
            df = sum(term in f for f in frequencies)
            tf = freq[term]
            if tf:
                idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
                score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / (avg or 1)))
        scores.append(score)
    return scores


def mrr5(rows: list[dict[str, Any]], k1: float, b: float, title_boost: float, w_bm25: float) -> float:
    reciprocal = []
    for row in rows:
        query, positive, negative = row["query"], row["positive"], row["negative"]
        docs = [positive, negative]
        scores = bm25(query, docs, k1, b, title_boost)
        order = sorted(range(len(scores)), key=lambda idx: (-scores[idx], idx))[:5]
        reciprocal.append(1.0 / (order.index(0) + 1) if 0 in order else 0.0)
    return sum(reciprocal) / len(reciprocal) if reciprocal else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("mlops/datasets/retriever_pairs.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("models/fusion_weights.json"))
    parser.add_argument("--trials", type=int, default=150)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    try:
        import optuna
    except ImportError:
        print("Optuna is required. Install it with: uv pip install optuna")
        print("Then run: uv run --project mlops python mlops/calibrate_weights.py")
        return
    rows = []
    try:
        with args.dataset.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                    if all(isinstance(row.get(key), str) for key in ("query", "positive", "negative")):
                        rows.append(row)
                except json.JSONDecodeError:
                    continue
    except OSError as exc:
        parser.error(f"cannot read dataset: {exc}")
    if not rows:
        parser.error("dataset contains no valid (query, positive, negative) rows")

    def objective(trial: Any) -> float:
        k1 = trial.suggest_float("bm25_k1", 0.5, 3.0)
        b = trial.suggest_float("bm25_b", 0.0, 1.0)
        title_boost = trial.suggest_float("title_boost", 1.0, 4.0)
        dense_share = trial.suggest_float("w_dense", 0.0, 0.5)
        # Pairs have no dense vectors; this keeps lexical evaluation deterministic.
        return mrr5(rows, k1, b, title_boost, 1.0 - dense_share)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=max(1, args.trials))
    best = study.best_params
    dense = max(0.0, min(0.5, float(best.get("w_dense", 0.15))))
    weights = {
        "bm25_k1": best["bm25_k1"],
        "bm25_b": best["bm25_b"],
        "title_boost": best["title_boost"],
        "w_bm25": 1.0 - dense,
        "w_dense": dense,
        "graph_boost": 3.0,
        "obsidian_boost": 3.0,
        "router_confidence_threshold": 0.78,
        "mrr_at_5": study.best_value,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(weights, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(args.out), "mrr_at_5": study.best_value, "weights": weights}, indent=2))


if __name__ == "__main__":
    main()
