"""Exam study tools backed by local state with optional Notion mirroring."""

from __future__ import annotations

import json
from pathlib import Path

from kratos_mcp.core import study_engine
from kratos_mcp.core.notion_client import NotionClient
from kratos_mcp.core.privacy import is_sensitive_path
from kratos_mcp.core.telemetry import OpTimer, log_op
from kratos_mcp.tools.documents import _pdf_text


def _json(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _text(value: object) -> list[dict]:
    return [{"type": "text", "text": {"content": str(value)[:2000]}}]


def _rich(value: object) -> dict:
    return {"rich_text": _text(value)}


def _title(value: object) -> dict:
    return {"title": _text(value)}


def _date(value: str | None) -> dict:
    return {"date": {"start": value} if value else None}


def _callout(message: str) -> dict:
    return {"object": "block", "type": "callout", "callout": {
        "rich_text": _text(message), "icon": {"type": "emoji", "emoji": "📚"},
    }}


def _notion_status(state: dict) -> dict:
    return {"synced": False, "url": state.get("notion", {}).get("exam_page_url"), "error": None}


def _notion_context(sync_notion: bool, state: dict) -> tuple[NotionClient | None, dict]:
    status = _notion_status(state)
    if not sync_notion:
        return None, status
    try:
        client = NotionClient()
        if not client.is_configured():
            status["error"] = "Notion is not configured"
            return None, status
        return client, status
    except Exception as exc:
        status["error"] = str(exc)
        return None, status


def _topic_properties(item: dict) -> dict:
    return {
        "Assunto": _title(item["topic"]),
        "Matéria": {"select": {"name": item["subject"][:100]}},
        "Subtópico": _rich(item.get("subtopic", item["topic"])),
        "Status": {"select": {"name": item.get("status", "A Estudar")}},
        "Edital": {"select": {"name": item["edital"]}},
        "Data Planejada": _date(item.get("planned_date")),
        "Próxima Revisão": _date(item.get("next_review_date")),
        "Motivo da Revisão": _rich(item.get("review_reason", "")),
        "Acerto (%)": {"number": item.get("accuracy_pct", 0) / 100},
        "Concluído": {"checkbox": bool(item.get("checked"))},
    }


def _read_edital_file(file_name: str) -> str:
    path = Path(file_name).expanduser()
    if is_sensitive_path(path) or is_sensitive_path(path.resolve()):
        raise ValueError("Sensitive file path is blocked")
    if path.suffix.lower() not in {".md", ".txt", ".pdf"}:
        raise ValueError("Edital file must be .md, .txt, or .pdf")
    if not path.is_file():
        raise FileNotFoundError(path)
    return _pdf_text(path) if path.suffix.lower() == ".pdf" else path.read_text(encoding="utf-8-sig")


def _state(exam_name: str, state_dir: str | None) -> dict:
    state = study_engine.load_state(exam_name, state_dir)
    if state is None:
        raise ValueError(f"No study plan found for {exam_name!r}; call study_edital_plan first")
    return state


def study_edital_plan(
    exam_name: str, edital_text: str = "", edital_file: str | None = None,
    edital_kind: str = "antigo", daily_hours_goal: float = 2.0,
    start_date: str | None = None, sync_notion: bool = True,
    concursos_page_id: str | None = None, state_dir: str | None = None,
) -> str:
    """Parse an edital, preserve study progress, and optionally sync its Notion workspace."""
    timer = OpTimer()
    if edital_file:
        file_text = _read_edital_file(edital_file)
        edital_text = "\n".join(part for part in (edital_text, file_text) if part)
    if not edital_text.strip():
        raise ValueError("Provide edital_text or edital_file")
    state, diff = study_engine.merge_edital(
        study_engine.load_state(exam_name, state_dir), exam_name, edital_text,
        edital_kind, daily_hours_goal, start_date,
    )
    study_engine.save_state(state, state_dir)
    client, notion_sync = _notion_context(sync_notion, state)
    if client:
        try:
            workspace = client.ensure_exam_workspace(exam_name, concursos_page_id)
            state["notion"] = workspace
            notion_sync["url"] = workspace.get("exam_page_url")
            study_engine.save_state(state, state_dir)
            database_id = workspace["databases"]["edital"]
            for item in state["topics"]:
                properties = _topic_properties(item)
                if item.get("notion_row_id"):
                    client.update_page_properties(item["notion_row_id"], properties)
                else:
                    row = client.create_db_row(database_id, properties)
                    item["notion_row_id"] = row["id"]
                    study_engine.save_state(state, state_dir)
            preview = [item for item in state["topics"] if item.get("edital") != "Removido" and not item.get("checked")]
            preview.sort(key=lambda item: item.get("planned_date") or "9999-12-31")
            next_steps = ", ".join(f"{item['topic']} ({item.get('planned_date') or 'a planejar'})" for item in preview[:3]) or "Revisar os tópicos concluídos"
            client.append_blocks(workspace["exam_page_id"], [_callout(
                f"Edital {edital_kind}: {diff['new']} novos, {diff['maintained']} mantidos, "
                f"{diff['removed']} removidos. Próximos estudos: {next_steps}."
            )])
            notion_sync["synced"] = True
        except Exception as exc:
            notion_sync["error"] = str(exc)
        finally:
            study_engine.save_state(state, state_dir)
    preview = sorted(
        (item for item in state["topics"] if item.get("edital") != "Removido" and not item.get("checked")),
        key=lambda item: item.get("planned_date") or "9999-12-31",
    )
    result = {
        "exam_name": exam_name, "edital_kind": edital_kind, "diff_summary": diff,
        "total_topics": len(state["topics"]), "daily_hours_goal": daily_hours_goal,
        "first_days_preview": [{"date": item.get("planned_date"), "subject": item["subject"], "topic": item["topic"]} for item in preview[:6]],
        "notion_sync": notion_sync,
    }
    log_op(repo="concursos", tool="study_edital_plan", status="ok", duration_ms=timer.elapsed_ms())
    return _json(result)


def study_log_session(
    exam_name: str, subject: str, topic: str, minutes: int,
    session_type: str = "teoria", questions_total: int = 0,
    questions_correct: int = 0, notes: str = "", date: str | None = None,
    mark_done: bool | None = None, banca: str = "", sync_notion: bool = True,
    state_dir: str | None = None,
) -> str:
    """Record study time and adapt the topic's next review date."""
    timer = OpTimer()
    state = _state(exam_name, state_dir)
    state, logged = study_engine.log_study_session(
        state, subject, topic, minutes, session_type, questions_total,
        questions_correct, notes, date, mark_done, banca,
    )
    study_engine.save_state(state, state_dir)
    item, session = logged["topic"], logged["session"]
    client, notion_sync = _notion_context(sync_notion, state)
    databases = state.get("notion", {}).get("databases", {})
    if client and databases:
        try:
            if item.get("notion_row_id"):
                client.update_page_properties(item["notion_row_id"], {
                    key: value for key, value in _topic_properties(item).items()
                    if key in {"Status", "Próxima Revisão", "Motivo da Revisão", "Acerto (%)", "Concluído"}
                })
            client.create_db_row(databases["diary"], {
                "Registro": _title(f"{session['date']} · {item['topic']}"),
                "Data": _date(session["date"]),
                "Matéria": {"select": {"name": item["subject"][:100]}},
                "Assunto": _rich(item["topic"]),
                "Tipo": {"select": {"name": session_type.capitalize()}},
                "Horas": {"number": round(minutes / 60, 2)},
                "Observações": _rich(notes),
            })
            if questions_total:
                client.create_db_row(databases["questions"], {
                    "Caderno": _title(f"{banca or 'Questões'} · {item['topic']}"),
                    "Data": _date(session["date"]),
                    "Matéria": {"select": {"name": item["subject"][:100]}},
                    "Assunto": _rich(item["topic"]),
                    "Total": {"number": questions_total}, "Acertos": {"number": questions_correct},
                    "Erros": {"number": questions_total - questions_correct},
                    "Acerto (%)": {"number": questions_correct / questions_total},
                    "Observações": _rich(notes),
                })
            notion_sync["synced"] = True
        except Exception as exc:
            notion_sync["error"] = str(exc)
    result = {
        "exam_name": exam_name, "subject": item["subject"], "topic": item["topic"],
        "status": item["status"], "next_review_date": item.get("next_review_date"),
        "review_reason": item.get("review_reason", ""), "accuracy_pct": item.get("accuracy_pct", 0.0),
        "hours_logged": round(minutes / 60, 2), "notion_sync": notion_sync,
    }
    log_op(repo="concursos", tool="study_log_session", status="ok", duration_ms=timer.elapsed_ms())
    return _json(result)


def study_daily_brief(
    exam_name: str, date: str | None = None, auto_reschedule: bool = True,
    sync_notion: bool = False, state_dir: str | None = None,
) -> str:
    """Summarize today's study and redistribute missed work within daily limits."""
    timer = OpTimer()
    state = _state(exam_name, state_dir)
    before = {id(item): (item.get("planned_date"), item.get("next_review_date")) for item in state["topics"]}
    brief = study_engine.build_daily_brief(state, date, auto_reschedule)
    changed = [item for item in state["topics"] if before[id(item)] != (item.get("planned_date"), item.get("next_review_date"))]
    if auto_reschedule:
        study_engine.save_state(state, state_dir)
    client, notion_sync = _notion_context(sync_notion, state)
    workspace = state.get("notion", {})
    if client and workspace.get("databases"):
        try:
            for item in changed:
                if item.get("notion_row_id"):
                    client.update_page_properties(item["notion_row_id"], {
                        "Data Planejada": _date(item.get("planned_date")),
                        "Próxima Revisão": _date(item.get("next_review_date")),
                    })
            if workspace.get("exam_page_id"):
                client.append_blocks(workspace["exam_page_id"], [_callout(
                    f"Resumo de {brief['today']}: {len(brief['study_today'])} estudos, "
                    f"{len(brief['reviews_today'])} revisões e {brief['rescheduled_count']} reagendamentos."
                )])
            notion_sync["synced"] = True
        except Exception as exc:
            notion_sync["error"] = str(exc)
    result = {key: brief[key] for key in (
        "today", "rescheduled_count", "reviews_today", "study_today", "reviews_tomorrow",
        "weak_spots", "hours_summary", "progress",
    )}
    result["notion_sync"] = notion_sync
    log_op(repo="concursos", tool="study_daily_brief", status="ok", duration_ms=timer.elapsed_ms())
    return _json(result)
