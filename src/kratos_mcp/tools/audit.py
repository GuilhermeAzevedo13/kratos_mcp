"""Read-only tools for a configured production audit API."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from kratos_mcp.config import MAX_OUTPUT_CHARS
from kratos_mcp.core.budget import truncate_text
from kratos_mcp.core.privacy import redact_text
from kratos_mcp.core.telemetry import OpTimer, log_op, sample_log_salience

_REQUIRED = (
    "KRATOS_AUDIT_API_BASE_URL",
    "KRATOS_AUDIT_LOGIN_PATH",
    "KRATOS_AUDIT_LOGS_PATH",
    "KRATOS_AUDIT_DATES_PATH",
    "KRATOS_AUDIT_EMAIL",
    "KRATOS_AUDIT_PASSWORD",
)
_PROFILE_HEADERS = {
    "KRATOS_AUDIT_PROFILE_ROLE": "x-profile-role",
    "KRATOS_AUDIT_PROFILE_ORIGEM": "x-profile-origem",
    "KRATOS_AUDIT_PROFILE_ORIGEM_ID": "x-profile-origem-id",
}
_TOKEN_CACHE: dict[str, Any] = {"id_token": None, "expires_at": 0.0}


def _config() -> tuple[dict[str, str], float]:
    values = {name: os.getenv(name, "").strip() for name in _REQUIRED}
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise ValueError("Missing environment variables: " + ", ".join(missing))
    values.update({name: os.getenv(name, "").strip() for name in _PROFILE_HEADERS})
    values["KRATOS_AUDIT_LOGIN_BASE_URL"] = (
        os.getenv("KRATOS_AUDIT_LOGIN_BASE_URL", "").strip() or values["KRATOS_AUDIT_API_BASE_URL"]
    )
    try:
        timeout = float(os.getenv("KRATOS_AUDIT_TIMEOUT_SEC", "30"))
        if not 0 < timeout < float("inf"):
            raise ValueError
    except ValueError:
        raise ValueError("Invalid KRATOS_AUDIT_TIMEOUT_SEC") from None
    return values, timeout


def _url(config: dict[str, str], path_key: str, base_url_key: str = "KRATOS_AUDIT_API_BASE_URL") -> str:
    return config[base_url_key].rstrip("/") + "/" + config[path_key].lstrip("/")


def _token(client: httpx.Client, config: dict[str, str]) -> str:
    identity = hash(tuple(config[name] for name in (*_REQUIRED, "KRATOS_AUDIT_LOGIN_BASE_URL")))
    if (
        _TOKEN_CACHE.get("id_token")
        and _TOKEN_CACHE.get("identity") == identity
        and time.monotonic() < _TOKEN_CACHE.get("expires_at", 0.0)
    ):
        return _TOKEN_CACHE["id_token"]
    response = client.post(
        _url(config, "KRATOS_AUDIT_LOGIN_PATH", "KRATOS_AUDIT_LOGIN_BASE_URL"),
        json={"email": config["KRATOS_AUDIT_EMAIL"], "password": config["KRATOS_AUDIT_PASSWORD"]},
    )
    response.raise_for_status()
    payload = response.json()
    token = payload.get("idToken") if isinstance(payload, dict) else None
    if not isinstance(token, str) or not token:
        raise ValueError("Login response has no idToken")
    try:
        lifetime = float(payload.get("expiresIn", 3600))
    except (TypeError, ValueError):
        lifetime = 3600
    _TOKEN_CACHE.update(id_token=token, expires_at=time.monotonic() + max(0.0, lifetime - 60), identity=identity)
    return token


def _get(client: httpx.Client, config: dict[str, str], path_key: str, params: dict[str, Any]) -> Any:
    url = _url(config, path_key)
    for attempt in range(2):
        headers = {"Authorization": f"Bearer {_token(client, config)}"}
        headers.update({header: config[name] for name, header in _PROFILE_HEADERS.items() if config[name]})
        response = client.get(url, params=params, headers=headers)
        if response.status_code == 401 and attempt == 0:
            _TOKEN_CACHE.update(id_token=None, expires_at=0.0)
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError("Audit request failed")


def _safe_data(value: Any) -> Any:
    """Remove auth fields from API data before constructing user-visible text."""
    if isinstance(value, dict):
        return {
            str(key): _safe_data(item)
            for key, item in value.items()
            if not any(part in str(key).replace("_", "").lower() for part in ("token", "password", "authorization"))
        }
    if isinstance(value, list):
        return [_safe_data(item) for item in value]
    return value


def _format(payload: Any, title: str, config: dict[str, str]) -> tuple[str, int, int]:
    safe = _safe_data(payload)
    lines = [title]
    if isinstance(safe, dict):
        metadata = {key: safe[key] for key in ("page", "limit", "total", "totalPages", "hasNext") if key in safe}
        if metadata:
            lines.append("Pagination: " + json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), default=str))
        items_key = next((key for key in ("items", "logs", "data", "results", "dates") if isinstance(safe.get(key), list)), None)
        if items_key:
            lines.extend("- " + json.dumps(item, ensure_ascii=False, separators=(",", ":"), default=str) for item in safe[items_key])
        else:
            lines.append(json.dumps(safe, ensure_ascii=False, separators=(",", ":"), default=str))
    elif isinstance(safe, list):
        lines.extend("- " + json.dumps(item, ensure_ascii=False, separators=(",", ":"), default=str) for item in safe)
    else:
        lines.append(json.dumps(safe, ensure_ascii=False, separators=(",", ":"), default=str))
    raw = "\n".join(lines)
    # The API may echo configured values in ordinary fields. Remove them before DLP.
    secrets = [*(config[name] for name in (*_REQUIRED, "KRATOS_AUDIT_LOGIN_BASE_URL")), _TOKEN_CACHE.get("id_token")]
    for secret in sorted((value for value in secrets if isinstance(value, str) and value), key=len, reverse=True):
        raw = raw.replace(secret, "[REDACTED]")
    redacted, count = redact_text(raw)
    output, _ = truncate_text(redacted, max_chars=MAX_OUTPUT_CHARS)
    return output, len(raw), count


def _run(tool: str, path_key: str, params: dict[str, Any]) -> str:
    timer = OpTimer()
    try:
        config, timeout = _config()
        with httpx.Client(timeout=timeout) as client:
            payload = _get(client, config, path_key, params)
        output, raw_chars, redactions = _format(payload, tool, config)
        log_op(repo="audit", tool=tool, status="ok", duration_ms=timer.elapsed_ms(),
               raw_chars=raw_chars, returned_chars=len(output), redactions=redactions)
        if tool == "audit_logs":
            try:
                sample_log_salience(output, source=tool)
            except Exception:
                pass
        return output
    except ValueError as exc:
        # Only our fixed configuration messages may reach the caller or telemetry.
        message = str(exc) if str(exc).startswith(("Missing environment variables:", "Invalid KRATOS_AUDIT_TIMEOUT_SEC")) else "Invalid audit response"
    except httpx.HTTPStatusError as exc:
        message = f"Audit request failed (HTTP {exc.response.status_code})"
    except Exception:
        message = "Audit request failed"
    log_op(repo="audit", tool=tool, status="error", duration_ms=timer.elapsed_ms(), error=message)
    return message


def audit_logs(
    data_inicio: str | None = None,
    data_fim: str | None = None,
    hora_inicio: str | None = None,
    hora_fim: str | None = None,
    user_or_session_id: str | None = None,
    email: str | None = None,
    acao: str | None = None,
    page: int = 1,
    limit: int = 50,
) -> str:
    """Read a filtered page of production audit logs."""
    if not isinstance(page, int) or isinstance(page, bool) or page < 1 or not isinstance(limit, int) or isinstance(limit, bool) or not 1 <= limit <= 1000:
        message = "Invalid pagination: page must be >= 1 and limit must be 1..1000"
        log_op(repo="audit", tool="audit_logs", status="error", duration_ms=0, error=message)
        return message
    params: dict[str, Any] = {"page": page, "limit": limit}
    for key, value in (
        ("dataInicio", data_inicio), ("dataFim", data_fim), ("horaInicio", hora_inicio),
        ("horaFim", hora_fim), ("id", user_or_session_id), ("email", email), ("acao", acao),
    ):
        if value and value.strip():
            params[key] = value.strip()
    return _run("audit_logs", "KRATOS_AUDIT_LOGS_PATH", params)


def audit_dates(data_inicio: str | None = None, data_fim: str | None = None) -> str:
    """Read available production audit dates."""
    params = {}
    if data_inicio and data_inicio.strip():
        params["dataInicio"] = data_inicio.strip()
    if data_fim and data_fim.strip():
        params["dataFim"] = data_fim.strip()
    return _run("audit_dates", "KRATOS_AUDIT_DATES_PATH", params)
