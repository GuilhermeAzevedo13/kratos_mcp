"""Structured local observability logging (logs/ops.jsonl)."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

from kratos_mcp.config import LOG_DIR


def _ops_log_path(log_path: Path | None = None) -> Path:
    path = log_path or (LOG_DIR / "ops.jsonl")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def log_op(
    *,
    repo: str,
    tool: str,
    status: str,
    duration_ms: int,
    provider: str = "local",
    raw_chars: int = 0,
    returned_chars: int = 0,
    redactions: int = 0,
    error: str | None = None,
    confidence: float | None = None,
    log_path: Path | None = None,
) -> None:
    """Append a single lightweight observability event to ops.jsonl."""
    saved_chars = max(0, raw_chars - returned_chars)
    event = {
        "ts": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "repo": repo,
        "tool": tool,
        "status": status,
        "duration_ms": duration_ms,
        "provider": provider,
        "raw_chars": raw_chars,
        "returned_chars": returned_chars,
        "tokens_saved_est": saved_chars // 4,
        "redactions": redactions,
    }
    if error:
        event["error"] = error[:300]
    if confidence is not None:
        event["confidence"] = round(confidence, 4)

    path = _ops_log_path(log_path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")


def read_recent_ops(
    limit: int = 100,
    only_issues: bool = False,
    log_path: Path | None = None,
) -> list[dict]:
    """Read the last N events from ops.jsonl."""
    path = _ops_log_path(log_path)
    if not path.is_file():
        return []
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    events: list[dict] = []
    for line in lines[-max(limit * 3, limit):]:
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if only_issues and ev.get("status") == "ok":
            continue
        events.append(ev)
    return events[-limit:]


def summarize_ops_stats(limit: int = 200, log_path: Path | None = None) -> dict:
    """Compute compact summary stats and implicit friction loops over recent operations."""
    events = read_recent_ops(limit=limit, only_issues=False, log_path=log_path)
    if not events:
        return {"total_ops": 0, "ok": 0, "issues": 0, "tokens_saved_est": 0, "by_tool": {}, "by_provider": {}, "fallback_count": 0, "fallback_rate_pct": 0.0, "local_onnx_calls": 0, "low_confidence_drifts": 0, "friction_loops": []}
    ok = sum(1 for e in events if e.get("status") == "ok")
    tokens_saved = sum(int(e.get("tokens_saved_est", 0)) for e in events)
    by_tool: dict[str, dict[str, int]] = {}
    by_provider: dict[str, dict] = {}
    issue_pairs: dict[str, int] = {}
    fallback_count = 0
    local_onnx_calls = 0
    low_confidence_drifts = 0
    for e in events:
        provider = e.get("provider") or ""
        local_onnx_calls += provider == "local_onnx"
        confidence = e.get("confidence")
        low_confidence_drifts += isinstance(confidence, (int, float)) and confidence < 0.78
        if provider:
            provider_bucket = by_provider.setdefault(provider, {"calls": 0, "errors": 0, "durations": []})
            provider_bucket["calls"] += 1
            if e.get("status") != "ok":
                provider_bucket["errors"] += 1
            if isinstance(e.get("duration_ms"), (int, float)):
                provider_bucket["durations"].append(e["duration_ms"])
            if "local_fallback" in provider:
                fallback_count += 1
        t = e.get("tool", "unknown")
        bucket = by_tool.setdefault(t, {"calls": 0, "errors": 0, "tokens_saved_est": 0})
        bucket["calls"] += 1
        if e.get("status") != "ok":
            bucket["errors"] += 1
            pair_key = f"{e.get('repo', 'unknown')}:{t}"
            issue_pairs[pair_key] = issue_pairs.get(pair_key, 0) + 1
        bucket["tokens_saved_est"] += int(e.get("tokens_saved_est", 0))
    for bucket in by_provider.values():
        durations = sorted(bucket.pop("durations"))
        bucket["p95_ms"] = durations[max(0, (95 * len(durations) + 99) // 100 - 1)] if durations else 0
    friction_loops = [
        {"target": k, "count": v}
        for k, v in sorted(issue_pairs.items(), key=lambda kv: kv[1], reverse=True)
        if v >= 3
    ][:5]
    return {
        "total_ops": len(events),
        "ok": ok,
        "issues": len(events) - ok,
        "tokens_saved_est": tokens_saved,
        "by_tool": by_tool,
        "by_provider": by_provider,
        "fallback_count": fallback_count,
        "local_onnx_calls": local_onnx_calls,
        "low_confidence_drifts": low_confidence_drifts,
        "fallback_rate_pct": round(100 * fallback_count / len(events), 1),
        "friction_loops": friction_loops,
    }


class OpTimer:
    """Context helper to measure tool execution time in milliseconds."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)
