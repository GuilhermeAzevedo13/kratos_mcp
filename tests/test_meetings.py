"""Meeting capture tests using an isolated Obsidian vault."""

import json

import pytest

from kratos_mcp.tools.meetings import meeting_capture


def test_meeting_capture_redacts_infers_actions_and_links(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr("kratos_mcp.tools.meetings.log_op", lambda **kwargs: calls.append(kwargs))
    transcript = """[00:24] Alice: Decidimos usar a arquitetura nova no sprint.
Guilherme: TODO: criar o protótipo até 2027-01-05. API key sk-abcdefghijklmnopqrstuvwxyz1234567890
Alice: Vou atualizar o plano amanhã.
"""
    result = json.loads(meeting_capture(
        title="Sprint Planning!", transcript=transcript, repo="kratos-mcp",
        tags=["architecture", "planning"], date="2026-12-31", vault_path=str(tmp_path),
    ))

    note_path = tmp_path / "Meetings" / "2026-12-31-sprint-planning.md"
    assert result["path"] == str(note_path)
    assert result["date"] == "2026-12-31"
    assert result["participants"] == ["Alice", "Guilherme"]
    assert result["summary_count"] >= 1
    assert result["redactions"] == 1
    assert len(result["action_items"]) == 2
    assert result["action_items"][0]["owner"] == "Guilherme"
    assert result["action_items"][0]["due_date"] == "2027-01-05"
    assert result["action_items"][1]["due_date"] == "amanhã"

    note = note_path.read_text(encoding="utf-8")
    for expected in (
        "type: meeting", "date: 2026-12-31", 'repo: "kratos-mcp"',
        '  - "Alice"', '  - "Guilherme"', "## Summary", "## Action Items",
        "| Task | Owner | Due Date |", "| criar o protótipo", "| Guilherme | 2027-01-05 |",
        "## Related", "[[kratos-mcp]]", "[[architecture]]", "[[planning]]",
        "[[Alice]]", "[[Guilherme]]", "## Transcript (Redacted)", "[REDACTED_API_KEY]",
    ):
        assert expected in note
    assert "sk-abcdefghijklmnopqrstuvwxyz1234567890" not in note
    assert calls == [{"repo": "kratos-mcp", "tool": "meeting_capture", "status": "ok",
                      "duration_ms": calls[0]["duration_ms"], "redactions": 1}]


def test_explicit_participants_and_summary_fallback(tmp_path, monkeypatch):
    monkeypatch.setattr("kratos_mcp.tools.meetings.log_op", lambda **kwargs: None)
    result = json.loads(meeting_capture(
        "Weekly", "Speaker 1: Status normal.\nSpeaker 2: No blockers.",
        participants=["Pat"], vault_path=str(tmp_path), date="2026-12-31",
    ))
    assert result["participants"] == ["Pat"]
    assert result["summary_count"] == 2
    assert result["action_items"] == []
    note = (tmp_path / "Meetings" / "2026-12-31-weekly.md").read_text(encoding="utf-8")
    assert "[[Pat]]" in note
    assert "[[Speaker 1]]" not in note


@pytest.mark.parametrize("title,transcript,date", [
    ("", "hello", "2026-12-31"),
    ("Meeting", "  ", "2026-12-31"),
    ("Meeting", "hello", "not-a-date"),
])
def test_invalid_input_creates_no_note(tmp_path, title, transcript, date):
    with pytest.raises(ValueError):
        meeting_capture(title, transcript, date=date, vault_path=str(tmp_path))
    assert not (tmp_path / "Meetings").exists()
