"""Read bounded production logs from Railway without exposing write operations."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import uuid
from pathlib import Path

from kratos_mcp.config import MAX_OUTPUT_CHARS
from kratos_mcp.core.budget import truncate_text
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op, sample_log_salience

_ALLOWED_SUBCOMMANDS = frozenset({"logs"})
_BLOCKED_SUBCOMMANDS = frozenset({
    "up", "deploy", "redeploy", "restart", "down", "delete", "remove",
    "unlink", "link", "init", "add", "variables", "set", "run", "ssh",
    "shell", "domain", "volume", "login", "logout", "open", "connect",
    "service", "environment", "star", "unstar",
})


def validate_railway_subcommand(subcommand: str) -> None:
    """Reject every user-facing Railway command except logs."""
    if subcommand in _BLOCKED_SUBCOMMANDS or subcommand not in _ALLOWED_SUBCOMMANDS:
        raise ValueError(f"[BLOCKED: read-only Railway logs only; subcommand '{subcommand}' is forbidden]")


def _find_railway_binary() -> str | None:
    configured = os.getenv("KRATOS_RAILWAY_BIN")
    if configured:
        return configured
    installed = shutil.which("railway")
    if installed:
        return installed
    return next((str(p) for p in sorted(Path.home().glob(".nvm/versions/node/*/bin/railway")) if p.is_file()), None)


def _safe_value(value: str | None, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or value.lstrip().startswith("-") or "\x00" in value:
        raise ValueError(f"[BLOCKED: invalid {label}]")
    return value.strip()


def _resolve_project(binary: str, project: str) -> str:
    try:
        return str(uuid.UUID(project))
    except ValueError:
        pass
    result = subprocess.run([binary, "list", "--json"], capture_output=True, text=True, timeout=30, check=False)
    if result.returncode != 0:
        raise ValueError("Railway project lookup failed; run railway login if authentication is needed.")
    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise ValueError("Railway project lookup returned invalid JSON.") from exc
    projects = payload.get("projects", payload) if isinstance(payload, dict) else payload
    if isinstance(projects, dict):
        projects = projects.get("edges", projects.get("nodes", []))
    if not isinstance(projects, list):
        raise ValueError("Railway project lookup returned an unexpected format.")
    for item in projects:
        if not isinstance(item, dict):
            continue
        candidate = item.get("node", item)
        if isinstance(candidate, dict) and str(candidate.get("name", "")).casefold() == project.casefold():
            project_id = candidate.get("id")
            try:
                return str(uuid.UUID(str(project_id)))
            except ValueError:
                break
    raise ValueError(f"Railway project '{project}' was not found.")


def railway_prod_logs(
    project: str,
    service: str | None = None,
    lines: int = 100,
    since: str | None = None,
    until: str | None = None,
    log_type: str = "deploy",
    filter_query: str | None = None,
    http_method: str | None = None,
    http_status: str | None = None,
    http_path: str | None = None,
) -> str:
    """Return redacted, bounded Railway production logs for one project."""
    timer = OpTimer()
    status = "error"
    raw_chars = redactions = 0
    try:
        project = _safe_value(project, "project") or ""
        allowed = {name.strip().casefold() for name in os.getenv("KRATOS_RAILWAY_ALLOWED_PROJECTS", "").split(",") if name.strip()}
        if allowed and project.casefold() not in allowed:
            raise ValueError(f"[BLOCKED: project '{project}' is not in KRATOS_RAILWAY_ALLOWED_PROJECTS]")
        validate_railway_subcommand("logs")
        if log_type not in {"deploy", "build", "http"}:
            raise ValueError("[BLOCKED: invalid Railway log_type; use deploy, build, or http]")
        binary = _find_railway_binary()
        if not binary:
            raise ValueError("Railway CLI not found; install railway or set KRATOS_RAILWAY_BIN.")
        project_id = _resolve_project(binary, project)
        try:
            bounded_lines = min(500, max(1, int(lines)))
        except (TypeError, ValueError) as exc:
            raise ValueError("[BLOCKED: invalid lines value]") from exc
        args = [binary, "logs", "--project", project_id, "-e", "production", "--lines", str(bounded_lines)]
        args.append({"deploy": "-d", "build": "-b", "http": "--http"}[log_type])
        for flag, value, label in (
            ("--service", service, "service"), ("--since", since, "since"),
            ("--until", until, "until"), ("--filter", filter_query, "filter"),
            ("--method", http_method, "http_method"), ("--status", http_status, "http_status"),
            ("--path", http_path, "http_path"),
        ):
            checked = _safe_value(value, label)
            if checked is not None:
                args.extend([flag, checked])
        result = subprocess.run(args, capture_output=True, text=True, timeout=30, check=False)
        raw = result.stdout if result.returncode == 0 else (result.stderr or result.stdout or "Railway logs request failed.")
        raw_chars = len(raw)
        clean, redactions = redact_text(raw)
        output, _ = truncate_text(clean, max_chars=MAX_OUTPUT_CHARS)
        status = "ok" if result.returncode == 0 else "error"
        if result.returncode != 0:
            output = f"Railway logs request failed (exit {result.returncode}): {output}"
        else:
            try:
                sample_log_salience(output, source="railway_prod_logs")
            except Exception:
                pass
        return output
    except subprocess.TimeoutExpired:
        return "Railway logs request timed out after 30 seconds."
    except (ValueError, OSError) as exc:
        return str(exc)
    finally:
        log_op(repo="railway", tool="railway_prod_logs", status=status, duration_ms=timer.elapsed_ms(),
               raw_chars=raw_chars, returned_chars=locals().get("output", "").__len__(), redactions=redactions)
