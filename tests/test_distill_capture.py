"""Tests for passive distill_buffer.jsonl capture on main."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from kratos_mcp import config
from kratos_mcp.core.telemetry import log_op, record_distill_sample, sample_log_salience


def test_record_distill_sample_redacts_and_respects_toggle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "STATE_DIR", tmp_path)
    monkeypatch.setattr(config, "DISTILL_CAPTURE", True)

    ok = record_distill_sample(
        slot="router_norm",
        input_text="Summarize with key sk-1234567890abcdefghijklmnop",
        teacher_output={"tool": "llm_summarize", "label": "FREE_AI"},
        label="FREE_AI",
    )
    assert ok is True
    buf = tmp_path / "distill_buffer.jsonl"
    row = json.loads(buf.read_text(encoding="utf-8").strip())
    assert row["slot"] == "router_norm"
    assert row["label"] == "FREE_AI"
    assert "sk-1234567890abcdefghijklmnop" not in row["input_text"]
    assert "[REDACTED_API_KEY]" in row["input_text"]

    monkeypatch.setattr(config, "DISTILL_CAPTURE", False)
    assert record_distill_sample("router_norm", "another prompt", "FREE_AI", label="FREE_AI") is False


def test_sample_log_salience_and_log_op_capture_multiclass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "STATE_DIR", tmp_path)
    monkeypatch.setattr(config, "DISTILL_CAPTURE", True)

    logs = "\n".join([
        "GET /health 200 ok",
        "Worker polling queue",
        "Routine cache hit",
        "WARNING: slow query timeout 1200ms",
        "CRITICAL: database panic traceback",
    ])
    captured = sample_log_salience(logs, source="railway_prod_logs", limit=5)
    assert captured == 4

    log_op(
        repo="demo",
        tool="audit_logs",
        status="error",
        duration_ms=12,
        error="CRITICAL: auth failure",
        log_path=tmp_path / "ops.jsonl",
    )

    rows = [json.loads(line) for line in (tmp_path / "distill_buffer.jsonl").read_text(encoding="utf-8").splitlines()]
    labels = [row["label"] for row in rows]
    assert "ERROR_CRITICAL" in labels
    assert "CONTEXT" in labels
    assert "NOISE" in labels
    assert labels.count("NOISE") <= 2
