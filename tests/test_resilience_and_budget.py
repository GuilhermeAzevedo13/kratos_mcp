"""Provider resilience, telemetry, and prompt budget regression tests."""

from __future__ import annotations

import json
from pathlib import Path

from kratos_mcp.cli import assemble_sectioned_prompt
from kratos_mcp.core.quota import QuotaGovernor
from kratos_mcp.core.telemetry import log_op, summarize_ops_stats


def test_mark_degraded_extends_cooldown_and_counts_hits(tmp_path: Path) -> None:
    state_path = tmp_path / "quota.json"
    governor = QuotaGovernor(state_path=state_path)
    governor.mark_degraded("test", cooldown_sec=180)
    first = json.loads(state_path.read_text())["providers"]["test"]
    assert first["degraded_hits"] == 1
    assert first["cooldown_until"] > 0

    governor.mark_degraded("test", cooldown_sec=1)
    second = json.loads(state_path.read_text())["providers"]["test"]
    assert second["degraded_hits"] == 2
    assert second["cooldown_until"] >= first["cooldown_until"]


def test_provider_p95_and_fallback_stats(tmp_path: Path) -> None:
    log_path = tmp_path / "ops.jsonl"
    for duration in range(1, 101):
        log_op(
            repo="test", tool="call_free_llm", status="error" if duration == 100 else "ok",
            duration_ms=duration, provider="alpha", log_path=log_path,
        )
    log_op(repo="test", tool="pack", status="ok", duration_ms=5, provider="alpha->local_fallback", log_path=log_path)
    stats = summarize_ops_stats(log_path=log_path)
    assert stats["by_provider"]["alpha"] == {"calls": 100, "errors": 1, "p95_ms": 95}
    assert stats["fallback_count"] == 1
    assert stats["fallback_rate_pct"] == 1.0


def test_section_budget_preserves_high_priority_out_of_order() -> None:
    output = assemble_sectioned_prompt([
        ("Context", "x" * 100, 3),
        ("Task", "keep this requirement", 0),
        ("Steps", "run tests", 1),
    ], max_chars=65)
    assert len(output) <= 65
    assert "keep this requirement" in output
    assert "run tests" in output
    assert output.index("[Task]") < output.index("[Steps]")
    assert "x" * 100 not in output
