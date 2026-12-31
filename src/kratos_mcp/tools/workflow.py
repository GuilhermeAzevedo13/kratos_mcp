"""Durable, redacted task checkpoints shared across agents."""

from __future__ import annotations

import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from kratos_mcp import config
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op


def workflow_checkpoint(
    action: str,
    task_id: str | None = None,
    status: str = "in_progress",
    summary: str = "",
    completed_steps: list[str] | None = None,
    next_step: str = "",
    decisions: list[str] | None = None,
    touched_files: list[str] | None = None,
    agent: str = "unknown",
    repo: str | None = None,
    state_dir: str | None = None,
) -> str:
    """Save, load, list, or delete a redacted task checkpoint."""
    if action not in {"save", "load", "list", "delete"}:
        raise ValueError(f"Unknown checkpoint action: {action!r}")
    if action != "list" and not task_id:
        raise ValueError("task_id is required")

    timer = OpTimer()
    redactions = 0

    def clean(value: str) -> str:
        nonlocal redactions
        result, count = redact_text(value)
        redactions += count
        return result

    safe_task_id = None
    if task_id is not None:
        safe_task_id = re.sub(r"[^a-zA-Z0-9._-]+", "-", clean(task_id)).strip("-")
        if not safe_task_id or safe_task_id in {".", ".."}:
            raise ValueError("task_id must contain a usable identifier")

    checkpoint_dir = (Path(state_dir) if state_dir else config.STATE_DIR) / "checkpoints"
    path = checkpoint_dir / f"{safe_task_id}.json" if safe_task_id else None

    if action == "save":
        assert path is not None
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        previous = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
        now = datetime.now(timezone.utc).isoformat()

        def merged(field: str, incoming: list[str] | None) -> list[str]:
            old = previous.get(field, []) if previous else []
            return list(dict.fromkeys([*old, *(clean(item) for item in (incoming or []))]))

        checkpoint = {
            "task_id": safe_task_id,
            "created_at": previous["created_at"] if previous else now,
            "updated_at": now,
            "revision": previous["revision"] + 1 if previous else 1,
            "agent": clean(agent),
            "repo": clean(repo) if repo is not None else None,
            "status": clean(status),
            "summary": clean(summary),
            "completed_steps": merged("completed_steps", completed_steps),
            "next_step": clean(next_step),
            "decisions": merged("decisions", decisions),
            "touched_files": merged("touched_files", touched_files),
        }
        checkpoint["history"] = [*(previous.get("history", []) if previous else []), {
            key: value for key, value in checkpoint.items() if key != "history"
        }]
        # Replace atomically so readers never observe a partially written checkpoint.
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=checkpoint_dir, prefix=f".{safe_task_id}.",
            suffix=".tmp", delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            try:
                json.dump(checkpoint, handle, ensure_ascii=False, separators=(",", ":"))
                handle.flush()
                os.fsync(handle.fileno())
            except BaseException:
                temporary_path.unlink(missing_ok=True)
                raise
        os.replace(temporary_path, path)
        result = checkpoint
    elif action == "load":
        assert path is not None
        result = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {
            "found": False, "task_id": safe_task_id,
        }
    elif action == "list":
        fields = ("task_id", "status", "revision", "next_step", "agent", "repo", "updated_at")
        entries = (json.loads(item.read_text(encoding="utf-8")) for item in checkpoint_dir.glob("*.json"))
        result = sorted(
            ({field: entry.get(field) for field in fields} for entry in entries),
            key=lambda entry: entry["updated_at"] or "", reverse=True,
        )
    else:
        assert path is not None
        deleted = path.is_file()
        if deleted:
            path.unlink()
        result = {"deleted": deleted, "task_id": safe_task_id}

    log_op(
        repo=clean(repo) if repo else "workflow",
        tool="workflow_checkpoint",
        status="ok",
        duration_ms=timer.elapsed_ms(),
        redactions=redactions,
    )
    return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
