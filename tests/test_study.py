"""Study tool contracts, including local persistence and optional Notion sync."""

import json
from datetime import date, timedelta
from unittest.mock import MagicMock

import pytest

from kratos_mcp.core import study_engine
from kratos_mcp.tools import study


def _result(value: str) -> dict:
    return json.loads(value)


def _plan(tmp_path, text: str, **kwargs) -> dict:
    return _result(study.study_edital_plan(
        "Prova A", text, start_date="2026-01-01", sync_notion=False,
        state_dir=str(tmp_path), **kwargs,
    ))


def _session(tmp_path, topic: str, **kwargs) -> dict:
    return _result(study.study_log_session(
        "Prova A", "Português", topic, 60, date="2026-01-01",
        sync_notion=False, state_dir=str(tmp_path), **kwargs,
    ))


def test_atomic_subtopics_and_text_file(tmp_path):
    edital = tmp_path / "edital.md"
    edital.write_text("# Português\n1.1 Crase e Regência Verbal\n- Redes TCP/IP; DNS, HTTP\n", encoding="utf-8")
    result = _result(study.study_edital_plan(
        "Prova A", edital_file=str(edital), start_date="2026-01-01",
        sync_notion=False, state_dir=str(tmp_path),
    ))
    topics = study_engine.load_state("Prova A", tmp_path)["topics"]
    assert result["diff_summary"]["new"] == 5
    assert [item["topic"] for item in topics] == ["Crase", "Regência Verbal", "Redes TCP/IP", "DNS", "HTTP"]
    assert not result["notion_sync"]["synced"]


def test_sensitive_file_is_blocked(tmp_path):
    with pytest.raises(ValueError, match="Sensitive"):
        study.study_edital_plan("Prova A", edital_file=str(tmp_path / ".env"), sync_notion=False, state_dir=str(tmp_path))


def test_edital_diff_preserves_progress_and_removed_history(tmp_path):
    _plan(tmp_path, "# Português\n- Crase\n- Regência\n")
    _session(tmp_path, "Crase", mark_done=True)
    result = _result(study.study_edital_plan(
        "Prova A", "# Português\n- Crase\n- Pontuação\n", edital_kind="atual",
        start_date="2026-01-02", sync_notion=False, state_dir=str(tmp_path),
    ))
    topics = {item["topic"]: item for item in study_engine.load_state("Prova A", tmp_path)["topics"]}
    assert result["diff_summary"] == {"new": 1, "maintained": 1, "removed": 1, "total_active": 2}
    assert topics["Crase"]["edital"] == "Mantido" and topics["Crase"]["checked"]
    assert topics["Crase"]["next_review_date"] == "2026-01-02"
    assert topics["Pontuação"]["edital"] == "Novo"
    assert topics["Regência"]["edital"] == "Removido"
    assert len(study_engine.load_state("Prova A", tmp_path)["sessions"]) == 1


def test_errors_are_urgent_and_good_accuracy_stretches_review(tmp_path):
    _plan(tmp_path, "# Português\n- Crase\n- Regência\n")
    poor = _session(tmp_path, "Crase", questions_total=10, questions_correct=6)
    assert poor["next_review_date"] == "2026-01-02"
    assert "Erro recente" in poor["review_reason"]
    minor = _session(tmp_path, "Regência", questions_total=10, questions_correct=9)
    assert minor["next_review_date"] == "2026-01-03"
    assert "Erro recente" in minor["review_reason"]
    good = _session(tmp_path, "Crase", questions_total=10, questions_correct=10)
    assert good["next_review_date"] == "2026-01-08"
    assert "bom desempenho" in good["review_reason"]
    assert good["hours_logged"] == 1.0


def test_daily_brief_reschedules_smoothly_with_cap(tmp_path):
    names = [f"Tema {n}" for n in range(12)]
    _plan(tmp_path, "# Português\n" + "\n".join(f"- {name}" for name in names))
    result = _result(study.study_daily_brief(
        "Prova A", date="2026-01-10", auto_reschedule=True,
        sync_notion=False, state_dir=str(tmp_path),
    ))
    state = study_engine.load_state("Prova A", tmp_path)
    counts = {}
    for item in state["topics"]:
        counts[item["planned_date"]] = counts.get(item["planned_date"], 0) + 1
    assert result["rescheduled_count"] == 12
    assert max(counts.values()) <= 2
    assert sorted(counts) == [(date(2026, 1, 10) + timedelta(days=n)).isoformat() for n in range(6)]
    assert len(result["study_today"]) == 2
    assert result["progress"]["total_active"] == 12


def test_notion_workspace_rows_updates_and_brief(tmp_path, monkeypatch):
    client = MagicMock()
    client.is_configured.return_value = True
    client.ensure_exam_workspace.return_value = {
        "concursos_page_id": "parent", "exam_page_id": "hub", "exam_page_url": "https://notion.so/hub",
        "databases": {"edital": "db-topics", "diary": "db-diary", "questions": "db-questions"},
    }
    client.create_db_row.side_effect = lambda db, props: {"id": "row-crase" if db == "db-topics" else "entry"}
    monkeypatch.setattr(study, "NotionClient", lambda: client)
    plan = _result(study.study_edital_plan(
        "Prova A", "# Português\n- Crase\n", start_date="2026-01-01",
        concursos_page_id="parent", state_dir=str(tmp_path),
    ))
    assert plan["notion_sync"] == {"synced": True, "url": "https://notion.so/hub", "error": None}
    assert study_engine.load_state("Prova A", tmp_path)["topics"][0]["notion_row_id"] == "row-crase"
    assert client.create_db_row.call_args_list[0].args[0] == "db-topics"
    _result(study.study_edital_plan(
        "Prova A", "# Português\n- Crase\n", edital_kind="atual",
        start_date="2026-01-01", state_dir=str(tmp_path),
    ))
    assert sum(call.args[0] == "db-topics" for call in client.create_db_row.call_args_list) == 1
    assert client.update_page_properties.call_args.args[0] == "row-crase"
    logged = _result(study.study_log_session(
        "Prova A", "Português", "Crase", 45, questions_total=10,
        questions_correct=6, date="2026-01-01", state_dir=str(tmp_path),
    ))
    assert logged["notion_sync"]["synced"]
    assert [call.args[0] for call in client.create_db_row.call_args_list[-2:]] == ["db-diary", "db-questions"]
    brief = _result(study.study_daily_brief(
        "Prova A", date="2026-01-05", sync_notion=True, state_dir=str(tmp_path),
    ))
    assert brief["notion_sync"]["synced"]
    assert client.update_page_properties.call_args.args[1]["Próxima Revisão"]["date"]["start"] == "2026-01-05"
    assert client.append_blocks.call_count == 3


def test_notion_failure_keeps_local_plan(tmp_path, monkeypatch):
    client = MagicMock()
    client.is_configured.return_value = True
    client.ensure_exam_workspace.side_effect = RuntimeError("API unavailable")
    monkeypatch.setattr(study, "NotionClient", lambda: client)
    result = _result(study.study_edital_plan("Prova A", "- Crase", state_dir=str(tmp_path)))
    assert result["notion_sync"]["error"] == "API unavailable"
    assert study_engine.load_state("Prova A", tmp_path)["topics"][0]["topic"] == "Crase"
