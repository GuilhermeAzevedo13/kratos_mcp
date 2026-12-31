"""Deterministic, offline meeting capture for the Obsidian vault."""

from __future__ import annotations

from datetime import date as calendar_date
import json
import re
from pathlib import Path

from kratos_mcp.config import OBSIDIAN_VAULT
from kratos_mcp.core.privacy import is_sensitive_path, redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op
from kratos_mcp.tools.obsidian import _slugify_topic


_TURN = re.compile(
    r"^\s*(?:\[\d{1,2}:\d{2}(?::\d{2})?\]\s*)?"
    r"(?P<speaker>[\wÀ-ÿ][\wÀ-ÿ .'-]{0,50}?)\s*:\s*(?P<speech>.+)$"
)
_SUMMARY = re.compile(r"decid|defin|vamos|agreed|decision|plan|sprint|arquitetura", re.I)
_ACTION = re.compile(
    r"\b(?:TODO|action\s*:|precisa|fazer|atualizar|criar|corrigir|update|fix|implement|review|will\s+|vai\s+)",
    re.I,
)
_DUE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}\b|\b(?:sexta(?:-feira)?|amanhã|Fri(?:day)?|Mon(?:day)?|próxima semana)\b",
    re.I,
)
_NON_SPEAKERS = {"todo", "action", "ação", "decision", "decisão", "summary", "resumo"}


def _one_line(value: str) -> str:
    return " ".join(value.split())


def _markdown(value: str) -> str:
    return value.replace("|", "\\|").replace("[", "\\[").replace("]", "\\]")


def _link(value: str) -> str:
    # Brackets and pipes would otherwise change the Obsidian link target.
    return re.sub(r"[\[\]|]", "", value).strip()


def meeting_capture(
    title: str,
    transcript: str,
    participants: list[str] | None = None,
    repo: str | None = None,
    tags: list[str] | None = None,
    date: str | None = None,
    vault_path: str | None = None,
) -> str:
    """Save a redacted meeting note and return compact capture metadata."""
    timer = OpTimer()
    if not title or not title.strip() or not transcript or not transcript.strip():
        raise ValueError("title and transcript must be non-empty")
    meeting_date = calendar_date.fromisoformat(date).isoformat() if date else calendar_date.today().isoformat()

    redactions = 0

    def clean(value: str) -> str:
        nonlocal redactions
        result, count = redact_text(value.strip())
        redactions += count
        return result

    clean_title = _one_line(clean(title))
    clean_transcript = clean(transcript)
    clean_repo = _one_line(clean(repo)) if repo else None
    clean_tags = list(dict.fromkeys(_one_line(clean(tag)) for tag in (tags or []) if tag.strip()))

    turns: list[tuple[str | None, str]] = []
    inferred: list[str] = []
    for raw in clean_transcript.splitlines():
        line = _one_line(raw)
        if not line:
            continue
        match = _TURN.match(line)
        if match and match.group("speaker").casefold() not in _NON_SPEAKERS:
            speaker = match.group("speaker").strip()
            speech = match.group("speech").strip()
            if speaker not in inferred:
                inferred.append(speaker)
            turns.append((speaker, speech))
        else:
            turns.append((None, line))

    clean_participants = (
        list(dict.fromkeys(_one_line(clean(name)) for name in participants if name.strip()))
        if participants is not None else inferred
    )
    meaningful = [speech for _, speech in turns]
    summary = list(dict.fromkeys(line for line in meaningful if _SUMMARY.search(line)))[:5]
    if not summary:
        summary = list(dict.fromkeys(meaningful))[:3]

    actions: list[dict[str, str]] = []
    for speaker, speech in turns:
        if not _ACTION.search(speech):
            continue
        due_match = _DUE.search(speech)
        due_date = due_match.group(0) if due_match else ""
        task = re.sub(r"^(?:TODO|action)\s*:\s*", "", speech, flags=re.I).strip()
        owner = speaker or ""
        owner_match = re.search(r"\b(?:owner|responsável)\s*:\s*([\wÀ-ÿ .'-]+?)(?=\s*(?:,|;|\||$))", task, re.I)
        if owner_match:
            owner = owner_match.group(1).strip()
            task = (task[:owner_match.start()] + task[owner_match.end():]).strip(" ,;")
        actions.append({"task": task, "owner": owner, "due_date": due_date})

    vault = Path(vault_path).expanduser().resolve() if vault_path else OBSIDIAN_VAULT.resolve()
    target = (vault / "Meetings" / f"{meeting_date}-{_slugify_topic(clean_title)}.md").resolve()
    if not target.is_relative_to(vault) or is_sensitive_path(target):
        raise ValueError("invalid or sensitive note path")

    frontmatter = [
        "---", "type: meeting", f"date: {meeting_date}",
        f"repo: {json.dumps(clean_repo, ensure_ascii=False)}",
        "participants:",
        *(f"  - {json.dumps(name, ensure_ascii=False)}" for name in clean_participants),
        "tags:",
        *(f"  - {json.dumps(tag, ensure_ascii=False)}" for tag in clean_tags),
        "---",
    ]
    related = list(dict.fromkeys(
        item for item in [clean_repo, *clean_tags, *clean_participants] if item and _link(item)
    ))
    sections = [
        "\n".join(frontmatter),
        f"# {_markdown(clean_title)}",
        "## Summary\n\n" + ("\n".join(f"- {_markdown(line)}" for line in summary) if summary else "- None recorded."),
        "## Action Items\n\n| Task | Owner | Due Date |\n| --- | --- | --- |\n"
        + "\n".join(
            f"| {_markdown(item['task'])} | {_markdown(item['owner'])} | {_markdown(item['due_date'])} |"
            for item in actions
        ),
        "## Related\n\n" + ("\n".join(f"- [[{_link(item)}]]" for item in related) if related else "- None."),
        "## Transcript (Redacted)\n\n" + clean_transcript,
    ]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n\n".join(sections) + "\n", encoding="utf-8")

    result = json.dumps({
        "path": str(target), "date": meeting_date, "participants": clean_participants,
        "summary_count": len(summary), "action_items": actions, "redactions": redactions,
    }, ensure_ascii=False, separators=(",", ":"))
    log_op(repo=repo or "meetings", tool="meeting_capture", status="ok",
           duration_ms=timer.elapsed_ms(), redactions=redactions)
    return result
