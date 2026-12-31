"""Checkpoint persistence and privacy tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kratos_mcp.tools import workflow


@pytest.fixture(autouse=True)
def capture_ops(monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    events: list[dict] = []
    monkeypatch.setattr(workflow, "log_op", lambda **kwargs: events.append(kwargs))
    return events


def call(tmp_path: Path, action: str, **kwargs: object) -> object:
    return json.loads(workflow.workflow_checkpoint(action, state_dir=str(tmp_path), **kwargs))


def test_save_load_and_revision_history(tmp_path: Path, capture_ops: list[dict]) -> None:
    first = call(
        tmp_path, "save", task_id="build-api", summary="started", completed_steps=["design"],
        next_step="implement", decisions=["use JSON"], touched_files=["app.py"],
        agent="agent-1", repo="demo",
    )
    assert first["revision"] == 1
    assert first["created_at"] == first["updated_at"]
    assert first["history"][0]["summary"] == "started"
    assert (tmp_path / "checkpoints" / "build-api.json").is_file()

    second = call(
        tmp_path, "save", task_id="build-api", status="done", summary="finished",
        completed_steps=["design", "implement"], decisions=["ship"],
        touched_files=["test_app.py"], next_step="review", agent="agent-2", repo="demo",
    )
    assert second["revision"] == 2
    assert second["created_at"] == first["created_at"]
    assert second["completed_steps"] == ["design", "implement"]
    assert second["decisions"] == ["use JSON", "ship"]
    assert second["touched_files"] == ["app.py", "test_app.py"]
    assert [entry["revision"] for entry in second["history"]] == [1, 2]
    assert call(tmp_path, "load", task_id="build-api") == second
    assert capture_ops[-1]["tool"] == "workflow_checkpoint"
    assert capture_ops[-1]["status"] == "ok"


def test_list_sorted_and_compact(tmp_path: Path) -> None:
    call(tmp_path, "save", task_id="older", next_step="one")
    call(tmp_path, "save", task_id="newer", next_step="two")
    listed = call(tmp_path, "list")
    assert [entry["task_id"] for entry in listed] == ["newer", "older"]
    assert set(listed[0]) == {
        "task_id", "status", "revision", "next_step", "agent", "repo", "updated_at",
    }


def test_delete_and_missing_load(tmp_path: Path) -> None:
    assert call(tmp_path, "load", task_id="absent") == {"found": False, "task_id": "absent"}
    assert call(tmp_path, "delete", task_id="absent") == {"deleted": False, "task_id": "absent"}
    call(tmp_path, "save", task_id="present")
    assert call(tmp_path, "delete", task_id="present") == {"deleted": True, "task_id": "present"}
    assert call(tmp_path, "list") == []


def test_all_text_fields_are_redacted(tmp_path: Path, capture_ops: list[dict]) -> None:
    secret = "sk-1234567890abcdefghijklmnop"
    result = call(
        tmp_path, "save", task_id="private", status=f"state {secret}",
        summary=f"summary {secret}", completed_steps=[f"step {secret}"],
        next_step=f"next {secret}", decisions=[f"decision {secret}"],
        touched_files=[f"file {secret}"], agent=f"agent {secret}", repo=f"repo {secret}",
    )
    persisted = (tmp_path / "checkpoints" / "private.json").read_text(encoding="utf-8")
    assert secret not in persisted
    assert secret not in json.dumps(result)
    assert "[REDACTED_API_KEY]" in persisted
    assert capture_ops[-1]["redactions"] >= 9
    assert secret not in capture_ops[-1]["repo"]


def test_task_id_cannot_escape_checkpoint_directory(tmp_path: Path) -> None:
    result = call(tmp_path, "save", task_id="../../outside", summary="safe")
    assert result["task_id"] == "..-..-outside"
    assert (tmp_path / "checkpoints" / "..-..-outside.json").is_file()
    assert not (tmp_path / "outside.json").exists()
    assert call(tmp_path, "load", task_id="../../outside") == result
    with pytest.raises(ValueError, match="usable identifier"):
        call(tmp_path, "save", task_id="..")
