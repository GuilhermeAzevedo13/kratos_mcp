"""Portable, fail-safe reader for local Codex session token usage."""

from __future__ import annotations

import json
from pathlib import Path

from kratos_mcp.config import CODEX_SESSIONS_DIR


def read_codex_usage(
    sessions_dir: Path | None = None,
    max_files: int = 15,
) -> dict:
    """Read token usage from local Codex session JSONL files without ever raising."""
    root = (sessions_dir or CODEX_SESSIONS_DIR).expanduser()
    try:
        if not root.is_dir():
            return {"available": False, "reason": f"sessions dir not found ({root})"}

        files = sorted(
            root.rglob("*.jsonl"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )[:max_files]
    except OSError as exc:
        return {"available": False, "reason": f"cannot access sessions dir ({exc})"}

    if not files:
        return {"available": False, "reason": "no session files found"}

    total_input = 0
    total_cached = 0
    total_output = 0
    total_tokens = 0
    sessions_with_usage = 0
    by_model: dict[str, int] = {}

    for fpath in files:
        try:
            model = "unknown"
            last_usage: dict | None = None
            with fpath.open("r", encoding="utf-8", errors="ignore") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if obj.get("type") == "turn_context":
                        m = (obj.get("payload") or {}).get("model")
                        if isinstance(m, str) and m:
                            model = m
                    payload = obj.get("payload")
                    if isinstance(payload, dict) and payload.get("type") == "token_count":
                        info = payload.get("info")
                        if isinstance(info, dict) and isinstance(info.get("total_token_usage"), dict):
                            last_usage = info["total_token_usage"]

            if last_usage:
                sessions_with_usage += 1
                inp = int(last_usage.get("input_tokens", 0) or 0)
                cached = int(last_usage.get("cached_input_tokens", 0) or 0)
                out = int(last_usage.get("output_tokens", 0) or 0)
                tot = int(last_usage.get("total_tokens", inp + out) or 0)
                total_input += inp
                total_cached += cached
                total_output += out
                total_tokens += tot
                by_model[model] = by_model.get(model, 0) + tot
        except (OSError, ValueError, TypeError):
            continue

    return {
        "available": True,
        "sessions_scanned": len(files),
        "sessions_with_usage": sessions_with_usage,
        "input_tokens": total_input,
        "cached_input_tokens": total_cached,
        "output_tokens": total_output,
        "total_tokens": total_tokens,
        "by_model": by_model,
    }
