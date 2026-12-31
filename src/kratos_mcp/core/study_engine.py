"""Local edital planning, study logging, and adaptive review scheduling."""

from __future__ import annotations

from datetime import date, timedelta
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import unicodedata

from kratos_mcp import config


_INTERVALS = (1, 7, 15, 30, 45)
_NUMBERED = re.compile(r"^\s*\d+(?:\.\d+)*[.)]?\s+(.+)$")
_BULLET = re.compile(r"^\s*[-*•]\s+(.+)$")
_HEADING = re.compile(r"^\s*#{1,2}\s+(.+)$")
_FIXED_PHRASES = ("pesos e medidas", "leis e decretos")


def _normalize(value: str) -> str:
    plain = unicodedata.normalize("NFKD", value.casefold())
    return re.sub(r"\s+", " ", "".join(c for c in plain if not unicodedata.combining(c))).strip()


def _slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", _normalize(value)).strip("-")
    return slug or "concurso"


def state_path(exam_name: str, state_dir: str | Path | None = None) -> Path:
    return (Path(state_dir) if state_dir is not None else config.STATE_DIR) / "concursos" / f"{_slug(exam_name)}.json"


def load_state(exam_name: str, state_dir: str | Path | None = None) -> dict | None:
    path = state_path(exam_name, state_dir)
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def save_state(state: dict, state_dir: str | Path | None = None) -> Path:
    path = state_path(state["exam_name"], state_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def _atomic_items(subtopic: str) -> list[str]:
    protected = subtopic
    placeholders: dict[str, str] = {}
    for index, phrase in enumerate(_FIXED_PHRASES):
        placeholder = f"__fixed{index}__"
        protected = re.sub(re.escape(phrase), placeholder, protected, flags=re.IGNORECASE)
        placeholders[placeholder] = phrase
    parts = re.split(r"\s*[;,]\s*|\s+e\s+", protected, flags=re.IGNORECASE)
    if any(len(part.strip(" .")) < 3 for part in parts):
        parts = [protected]
    return [re.sub(r"__fixed\d+__", lambda match: placeholders[match.group()], part).strip(" .")
            for part in parts if part.strip(" .")]


def parse_edital_topics(edital_text: str) -> list[dict]:
    """Extract subject headings and atomic topics from common edital layouts."""
    subject = "Geral"
    topics: list[dict] = []
    for raw in edital_text.splitlines():
        line = raw.strip()
        if not line:
            continue
        heading = _HEADING.match(line)
        named = re.match(r"^MAT[ÉE]RIA\s*:\s*(.+)$", line, re.IGNORECASE)
        if heading or named:
            subject = (heading or named).group(1).strip()
            continue
        numbered = _NUMBERED.match(line)
        bullet = _BULLET.match(line)
        if numbered or bullet:
            subtopic = (numbered or bullet).group(1).strip().rstrip(".")
            for topic in _atomic_items(subtopic):
                topics.append({"subject": subject, "subtopic": subtopic, "topic": topic})
            continue
        if any(c.isalpha() for c in line) and line == line.upper() and len(line.split()) <= 8:
            subject = line.rstrip(":")
    return topics


def _topic_key(item: dict) -> tuple[str, str]:
    return _normalize(item["subject"]), _normalize(item["topic"])


def _new_topic(item: dict, edital: str) -> dict:
    return {
        **item, "edital": edital, "status": "A Estudar", "checked": False,
        "planned_date": None, "next_review_date": None, "review_reason": "",
        "review_count": 0, "review_interval_days": 0,
        "questions_total": 0, "questions_correct": 0, "accuracy_pct": 0.0,
    }


def merge_edital(
    existing_state: dict | None, exam_name: str, edital_text: str,
    edital_kind: str = "antigo", daily_hours_goal: float = 2.0,
    start_date: str | None = None,
) -> tuple[dict, dict]:
    if edital_kind not in {"antigo", "atual"}:
        raise ValueError("edital_kind must be 'antigo' or 'atual'")
    if daily_hours_goal <= 0:
        raise ValueError("daily_hours_goal must be positive")
    first_day = date.fromisoformat(start_date) if start_date else date.today()
    state = existing_state if existing_state is not None else {
        "exam_name": exam_name, "sessions": [], "question_logs": [], "topics": [],
    }
    state["exam_name"] = exam_name
    state["daily_hours_goal"] = daily_hours_goal
    state["edital_kind"] = edital_kind
    state.setdefault("sessions", [])
    state.setdefault("question_logs", [])
    old = {_topic_key(item): item for item in state.get("topics", []) if item.get("edital") != "Removido"}
    parsed = parse_edital_topics(edital_text)
    merged: list[dict] = []
    seen: set[tuple[str, str]] = set()
    counts = {"new": 0, "maintained": 0, "removed": 0}
    for item in parsed:
        key = _topic_key(item)
        if key in seen:
            continue
        seen.add(key)
        if key in old:
            topic = old[key]
            topic.update(item)
            topic["edital"] = "Mantido" if edital_kind == "atual" else topic.get("edital", "Antigo")
            counts["maintained"] += 1
        else:
            topic = _new_topic(item, "Novo" if edital_kind == "atual" else "Antigo")
            counts["new"] += 1
        merged.append(topic)
    for key, topic in old.items():
        if key not in seen:
            topic["edital"] = "Removido"
            merged.append(topic)
            counts["removed"] += 1
    state["topics"] = merged
    per_day = max(1, min(4, round(daily_hours_goal)))
    unplanned = [item for item in merged if item["edital"] != "Removido" and not item.get("checked") and not item.get("planned_date")]
    for index, item in enumerate(unplanned):
        item["planned_date"] = (first_day + timedelta(days=index // per_day)).isoformat()
    return state, {**counts, "total_active": len([item for item in merged if item["edital"] != "Removido"])}


def _find_topic(state: dict, subject: str, topic: str) -> dict:
    subject_key, topic_key = _normalize(subject), _normalize(topic)
    candidates = [item for item in state.setdefault("topics", [])
                  if _normalize(item["subject"]) == subject_key and item.get("edital") != "Removido"]
    exact = next((item for item in candidates if _normalize(item["topic"]) == topic_key), None)
    if exact:
        return exact
    fuzzy = sorted(candidates, key=lambda item: SequenceMatcher(None, topic_key, _normalize(item["topic"])).ratio(), reverse=True)
    if fuzzy and (topic_key in _normalize(fuzzy[0]["topic"]) or _normalize(fuzzy[0]["topic"]) in topic_key
                  or SequenceMatcher(None, topic_key, _normalize(fuzzy[0]["topic"])).ratio() >= 0.8):
        return fuzzy[0]
    created = _new_topic({"subject": subject, "subtopic": topic, "topic": topic}, "Novo")
    state["topics"].append(created)
    return created


def _next_interval(current: int) -> int:
    return next((interval for interval in _INTERVALS if interval > current), _INTERVALS[-1])


def log_study_session(
    state: dict, subject: str, topic: str, minutes: int, session_type: str = "teoria",
    questions_total: int = 0, questions_correct: int = 0, notes: str = "",
    date_str: str | None = None, mark_done: bool | None = None, banca: str = "",
) -> tuple[dict, dict]:
    if minutes < 0 or questions_total < 0 or not 0 <= questions_correct <= questions_total:
        raise ValueError("Invalid minutes or question counts")
    today = date.fromisoformat(date_str) if date_str else date.today()
    today_str = today.isoformat()
    item = _find_topic(state, subject, topic)
    session = {
        "date": today_str, "subject": item["subject"], "topic": item["topic"],
        "minutes": minutes, "session_type": session_type, "notes": notes,
        "questions_total": questions_total, "questions_correct": questions_correct,
        "banca": banca,
    }
    state.setdefault("sessions", []).append(session)
    if questions_total:
        errors = questions_total - questions_correct
        session_acc = 100 * questions_correct / questions_total
        state.setdefault("question_logs", []).append({**session, "errors": errors, "accuracy_pct": round(session_acc, 2)})
        item["questions_total"] = item.get("questions_total", 0) + questions_total
        item["questions_correct"] = item.get("questions_correct", 0) + questions_correct
        item["accuracy_pct"] = round(100 * item["questions_correct"] / item["questions_total"], 2)
        if errors > 0 or session_acc < 70:
            interval = 1 if session_acc < 70 or errors >= 2 else 2
            item["review_interval_days"] = interval
            item["status"] = "Em Revisão"
            item["review_reason"] = f"Erro recente: {errors}/{questions_total} erros ({session_acc:.0f}%) em {today_str} — revisão prioritária"
        elif session_acc >= 85:
            interval = _next_interval(item.get("review_interval_days", 0))
            item["review_interval_days"] = interval
            item["review_count"] = item.get("review_count", 0) + 1
            item["status"] = "Dominado" if item["review_count"] >= 2 and item["accuracy_pct"] >= 85 else "Em Revisão"
            item["review_reason"] = f"Revisão periódica (bom desempenho: {session_acc:.0f}%)"
        else:
            interval = _next_interval(item.get("review_interval_days", 0))
            item["review_interval_days"] = interval
            item["status"] = "Em Revisão"
            item["review_reason"] = "Revisão programada"
        item["next_review_date"] = (today + timedelta(days=interval)).isoformat()
    else:
        if mark_done is True or (mark_done is None and session_type == "teoria"):
            item["checked"] = True
        elif mark_done is False:
            item["checked"] = False
        item["status"] = "Em Revisão" if item.get("checked") else "Em Andamento"
        first = not item.get("review_interval_days")
        interval = 1 if first else _next_interval(item["review_interval_days"])
        item["review_interval_days"] = interval
        item["next_review_date"] = (today + timedelta(days=interval)).isoformat()
        item["review_reason"] = "Revisão inicial pós-teoria" if first else "Revisão programada"
    return state, {"session": session, "topic": item}


def _reschedule(state: dict, today: date) -> int:
    active = [item for item in state.get("topics", []) if item.get("edital") != "Removido"]
    new_limit = max(1, min(3, round(state.get("daily_hours_goal", 2.0))))
    review_limit = max(2, min(5, round(state.get("daily_hours_goal", 2.0) * 1.5)))
    today_str = today.isoformat()
    overdue_new = [item for item in active if not item.get("checked") and item.get("planned_date") and item["planned_date"] < today_str]
    overdue_reviews = [item for item in active if item.get("next_review_date") and item["next_review_date"] < today_str]
    overdue_new.sort(key=lambda item: item["planned_date"])
    overdue_reviews.sort(key=lambda item: (
        not item.get("review_reason", "").startswith("Erro recente"),
        item.get("accuracy_pct", 100) if item.get("questions_total") else 100,
        item["next_review_date"],
    ))
    for field, overdue, limit in (("planned_date", overdue_new, new_limit), ("next_review_date", overdue_reviews, review_limit)):
        counts: dict[str, int] = {}
        for item in active:
            if item not in overdue and item.get(field) and item[field] >= today_str:
                counts[item[field]] = counts.get(item[field], 0) + 1
        day = today
        for item in overdue:
            while counts.get(day.isoformat(), 0) >= limit:
                day += timedelta(days=1)
            item[field] = day.isoformat()
            counts[item[field]] = counts.get(item[field], 0) + 1
    return len(overdue_new) + len(overdue_reviews)


def reschedule_overdue(state: dict, today_str: str | None = None) -> dict:
    _reschedule(state, date.fromisoformat(today_str) if today_str else date.today())
    return state


def build_daily_brief(state: dict, today_str: str | None = None, auto_reschedule: bool = True) -> dict:
    today = date.fromisoformat(today_str) if today_str else date.today()
    tomorrow = today + timedelta(days=1)
    count = _reschedule(state, today) if auto_reschedule else 0
    active = [item for item in state.get("topics", []) if item.get("edital") != "Removido"]

    def reviews(day: date) -> list[dict]:
        return [{"subject": item["subject"], "topic": item["topic"],
                 "reason": item.get("review_reason", ""), "accuracy_pct": item.get("accuracy_pct", 0.0)}
                for item in active if item.get("next_review_date") == day.isoformat()]

    start_week = today - timedelta(days=6)
    sessions = state.get("sessions", [])
    total_minutes = sum(item.get("minutes", 0) for item in sessions)
    today_minutes = sum(item.get("minutes", 0) for item in sessions if item.get("date") == today.isoformat())
    week_minutes = sum(item.get("minutes", 0) for item in sessions
                       if start_week.isoformat() <= item.get("date", "") <= today.isoformat())
    checked = sum(bool(item.get("checked")) for item in active)
    dominated = sum(item.get("status") == "Dominado" for item in active)
    weak = sorted((item for item in active if item.get("questions_total", 0) > 0),
                  key=lambda item: (item.get("accuracy_pct", 0), -item.get("questions_total", 0)))
    return {
        "today": today.isoformat(), "tomorrow": tomorrow.isoformat(), "rescheduled_count": count,
        "reviews_today": reviews(today),
        "study_today": [{"subject": item["subject"], "topic": item["topic"], "status": item.get("status", "A Estudar")}
                        for item in active if not item.get("checked") and item.get("planned_date") == today.isoformat()],
        "reviews_tomorrow": reviews(tomorrow),
        "weak_spots": [{"subject": item["subject"], "topic": item["topic"], "accuracy_pct": item["accuracy_pct"]}
                       for item in weak[:5]],
        "hours_summary": {"today_hours": round(today_minutes / 60, 2),
                          "last_7d_hours": round(week_minutes / 60, 2),
                          "total_hours": round(total_minutes / 60, 2),
                          "daily_hours_goal": state.get("daily_hours_goal", 2.0)},
        "progress": {"total_active": len(active), "checked": checked, "dominated": dominated,
                     "pct": round(100 * checked / len(active), 2) if active else 0.0},
    }
