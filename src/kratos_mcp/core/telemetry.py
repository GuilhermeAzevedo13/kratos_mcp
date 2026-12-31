"""Structured local observability logging (logs/ops.jsonl)."""

from __future__ import annotations

import json
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

from kratos_mcp import config
from kratos_mcp.config import LOG_DIR
from kratos_mcp.core.privacy import redact_text


def record_distill_sample(
    slot: str,
    input_text: str,
    teacher_output: str | dict,
    label: str | None = None,
    local_confidence: float | None = None,
    state_dir: Path | None = None,
) -> bool:
    """Append a redacted training sample to the bounded local buffer."""
    if not config.DISTILL_CAPTURE or not input_text:
        return False

    def redact_value(value):
        if isinstance(value, str):
            return redact_text(value)[0]
        if isinstance(value, dict):
            return {redact_value(key): redact_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [redact_value(item) for item in value]
        return value

    try:
        clean_input = redact_text(input_text)[0]
        output = redact_value(teacher_output)
        sample = {
            "slot": slot,
            "input_text": clean_input[:1500],
            "teacher_output": output,
            "label": label,
            "local_confidence": local_confidence,
        }
        path = (state_dir if state_dir is not None else config.STATE_DIR) / "distill_buffer.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sample, ensure_ascii=False) + "\n")
        with path.open(encoding="utf-8") as fh:
            recent = deque(fh, maxlen=5001)
        if len(recent) > 5000:
            path.write_text("".join(list(recent)[-5000:]), encoding="utf-8")
        return True
    except (OSError, TypeError, ValueError):
        return False


def sample_log_salience(text: str, source: str = "logs", limit: int = 5) -> int:
    """Capture a few distinct log lines, prioritizing severe events."""
    buckets: dict[str, list[str]] = {"ERROR_CRITICAL": [], "CONTEXT": [], "NOISE": []}
    seen: set[str] = set()
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line in seen:
            continue
        seen.add(line)
        lower = line.lower()
        if any(word in lower for word in ("critical", "fatal", "panic", "security", "traceback", "status=500")):
            label = "ERROR_CRITICAL"
        elif any(word in lower for word in ("error", "exception", "failed", "timeout", "warning")):
            label = "CONTEXT"
        else:
            label = "NOISE"
        buckets[label].append(line)

    captured = 0
    for label in ("ERROR_CRITICAL", "CONTEXT", "NOISE"):
        candidates = buckets[label][:2] if label == "NOISE" else buckets[label]
        for line in candidates:
            if captured >= limit:
                return captured
            if record_distill_sample(
                slot="log_salience", input_text=line,
                teacher_output={"source": source, "label": label}, label=label,
            ):
                captured += 1
    return captured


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

    path = _ops_log_path(log_path)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(event, ensure_ascii=False) + "\n")
    if status == "error" and error:
        try:
            record_distill_sample(
                slot="log_salience", input_text=f"{tool}: {error}",
                teacher_output={"tool": tool, "status": status},
                label="ERROR_CRITICAL" if any(k in error.lower() for k in ("critical", "fatal", "security", "traceback")) else "CONTEXT",
            )
        except Exception:
            pass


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
        return {"total_ops": 0, "ok": 0, "issues": 0, "tokens_saved_est": 0, "by_tool": {}, "by_provider": {}, "fallback_count": 0, "fallback_rate_pct": 0.0, "friction_loops": []}
    ok = sum(1 for e in events if e.get("status") == "ok")
    tokens_saved = sum(int(e.get("tokens_saved_est", 0)) for e in events)
    by_tool: dict[str, dict[str, int]] = {}
    by_provider: dict[str, dict] = {}
    issue_pairs: dict[str, int] = {}
    fallback_count = 0
    for e in events:
        provider = e.get("provider") or ""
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
        "fallback_rate_pct": round(100 * fallback_count / len(events), 1),
        "friction_loops": friction_loops,
    }


class OpTimer:
    """Context helper to measure tool execution time in milliseconds."""

    def __init__(self) -> None:
        self._start = time.perf_counter()

    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self._start) * 1000)
